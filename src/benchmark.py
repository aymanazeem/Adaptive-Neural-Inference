"""Time each model answering requests, one at a time and in batches, on the CPU and Apple's GPU.

FLOPs count the arithmetic a request needs, but time also depends on the hardware, the software
and how busy the machine is, so the two can disagree. The benchmark times the real thing: each
request runs layer by layer and stops where its exit rule says, with the thresholds and limits the
evaluation chose on validation data, and is then answered or declined. Every model goes through
the same code, on the same requests, with the same threads and precision. Each system is warmed
up first, and the systems are timed in rounds whose order rotates, so that drift in the machine's
speed falls on all of them alike.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import torch

from src import config
from src.data import OOS_LABEL, Dataset, check_counts, load
from src.download import fetch, sha256_of
from src.evaluate import Fitted, declined_at, read, rule_exits
from src.exits import ConfidenceStop, Decline
from src.flops import request_flops
from src.model import MultiExitModel
from src.predict import gaussians_path, outputs_path
from src.tokens import load_tokenizer, pad, pieces
from src.train import checkpoint_path, load_model


def sample(labels, size: int, seed: int) -> list[int]:
    """A fixed sample of test requests, in an order set by hashing the seed and each position, with
    in-scope and out-of-scope requests in the test split's proportions. The same on every machine
    and Python version."""
    order = sorted(range(len(labels)), key=lambda i: hashlib.sha256(f"{seed}:{i}".encode()).hexdigest())
    outside = [i for i in order if labels[i] == OOS_LABEL]
    inside = [i for i in order if labels[i] != OOS_LABEL]
    take = round(size * len(outside) / len(labels))
    chosen = set(inside[: size - take] + outside[:take])
    return [i for i in order if i in chosen]


class NeverStop:
    """A rule that lets every exit compute its answer but never checks one, so nothing waits for the
    device: timed against the rule that checks every exit, it shows what the checks cost."""

    def __call__(self, position, logits, cls) -> bool:
        return False

    def batch(self, position, logits, cls) -> None:
        return None


@dataclass
class Responder:
    """One system: a model, the rule that stops it early, and how it declines. Without a rule only
    the last exit runs; with one, every exit up to the one that answers runs and is shown to it."""

    model: MultiExitModel
    rule: str  # "last", "confidence", "gated" or "none"
    stop: ConfidenceStop | NeverStop | None
    decline: Decline

    def declines_at(self, position: int) -> bool:
        # A gated request that stopped early passed the distance check there, so it is never declined.
        return not (self.rule == "gated" and position < len(self.model.exit_layers) - 1)

    def respond(self, ids: torch.Tensor) -> tuple[int, bool, int]:
        """Answer one request: its intent, whether it is declined, and the layers it ran. The
        answer comes back as plain numbers, so the device has finished by the time it returns."""
        logits, cls, layers = self.model.answer(ids, self.stop)
        position = self.model.exit_layers.index(layers)
        declined = bool(self.decline(position, logits, cls)[0]) if self.declines_at(position) else False
        return int(logits.argmax()), declined, layers

    def respond_batch(self, ids: torch.Tensor, mask: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Answer a padded batch, dropping requests as their exit rule accepts them, and declining
        each at the exit that answered it."""

        def decline(position, logits, cls):
            if self.declines_at(position):
                return self.decline(position, logits, cls)
            return torch.zeros(len(logits), dtype=torch.bool, device=logits.device)

        logits, _, layers, declined = self.model.run_batch_until(ids, mask, None if self.stop is None else self.stop.batch, decline)
        return logits.argmax(dim=-1).cpu().numpy(), declined.cpu().numpy(), layers.cpu().numpy()


# Two controls on the two-stage model, which both give the full model's answers. The first runs
# every exit but checks none; the second checks every exit's confidence but is never confident
# enough to stop. Against the full model, they show what running and checking the exits cost.
# The first's label says "none read"; the committed results are keyed by it.
NO_CHECK = "every exit run, none read, declining by distance"
CHECK_ONLY = "every exit checked, none taken, declining by distance"


def responder(name: str, seed: int, system: str, model: MultiExitModel, run: dict, device) -> Responder:
    """Build a system from the evaluation's results for this model and seed, and its saved Gaussians."""
    fitted = {key: torch.tensor(value, dtype=torch.float32, device=device) for key, value in run["fitted"].items()}  # Apple's GPU has no float64
    gaussians = torch.load(gaussians_path(name, seed), map_location=device, weights_only=True)
    if system in (NO_CHECK, CHECK_ONLY):
        decline = Decline("distance", fitted["temperatures"], fitted["lowest_confidence"], fitted["largest_distance"], gaussians["means"], gaussians["whiten"])
        if system == NO_CHECK:
            return Responder(model, "none", NeverStop(), decline)
        return Responder(model, "confidence", ConfidenceStop(fitted["temperatures"], 2.0), decline)  # no probability reaches 2
    rule, decline_by = system.split(" exit, declining by ")
    decline = Decline(decline_by, fitted["temperatures"], fitted["lowest_confidence"], fitted["largest_distance"], gaussians["means"], gaussians["whiten"])
    setting = run["systems"][system]["setting"]
    if rule == "last" or setting is None:
        return Responder(model, "last", None, decline)
    gated = rule == "gated"
    stop = ConfidenceStop(fitted["temperatures"], float(setting), gaussians["means"] if gated else None, gaussians["whiten"] if gated else None, fitted["largest_distance"] if gated else None)
    return Responder(model, rule, stop, decline)


def offline(name: str, seed: int, system: str, run: dict, rows: list[int]) -> tuple[list[tuple[int, bool, int]], float]:
    """What the evaluation decided for the same requests, from the saved outputs, and the GFLOPs
    those decisions cost on average, counted as the evaluation counts them."""
    exits, sets, _ = read(outputs_path(name, seed))
    test = sets["test"].rows(np.array(rows))
    fitted = Fitted(*(np.array(run["fitted"][key]) for key in ("temperatures", "lowest_confidence", "largest_distance")))
    runs_every_exit = system in (NO_CHECK, CHECK_ONLY)
    if runs_every_exit:
        system = "last exit, declining by distance"
    rule, decline_by = system.split(" exit, declining by ")
    setting = run["systems"][system]["setting"]
    if setting is None:
        rule = "last"
    probs = fitted.probabilities(test)
    index = rule_exits(rule, setting if rule != "last" else "last", probs, test.distances, fitted)
    declined = declined_at(decline_by, index, test, probs, fitted)
    if rule == "gated":
        declined &= index == len(exits) - 1
    intents = probs[np.arange(len(index)), index].argmax(axis=1)
    layers = exits[index]
    checked = np.full(len(index), len(exits)) if runs_every_exit else (np.ones(len(index)) if rule == "last" else np.searchsorted(exits, layers, side="right"))
    gates = checked if rule == "gated" else np.full(len(index), int(decline_by == "distance"))
    flops = request_flops(test.pieces, layers, checked, gates, probs.shape[2])
    return [(int(i), bool(d), int(exits[e])) for i, d, e in zip(intents, declined, index)], float(flops.mean() / 1e9)


def summary(seconds: list[float]) -> dict:
    """Per-request latency in milliseconds: mean, median and the 90th and 99th percentiles."""
    ms = 1000 * np.asarray(seconds)
    return {"mean_ms": float(ms.mean()), "median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)), "p99_ms": float(np.percentile(ms, 99))}


def rotated(items: list, round_number: int, rounds: int) -> list:
    """The items in an order shifted by an equal share of their number each round, so that over
    the rounds each item is timed early, in the middle and late."""
    shift = round_number * len(items) // rounds
    return items[shift:] + items[:shift]


def agreement(decisions: list, expected: list) -> float:
    """The share of decisions that match the evaluation's for the same requests."""
    return float(np.mean([a == b for a, b in zip(decisions, expected, strict=True)]))


def time_one_at_a_time(system: Responder, rows: list[list[int]], warmup: int, clock=time.perf_counter) -> tuple[list[float], list]:
    """Time each request separately, after `warmup` untimed ones."""
    requests = [torch.tensor([row]) for row in rows]
    for ids in requests[:warmup]:
        system.respond(ids)
    seconds, decisions = [], []
    for ids in requests:
        started = clock()
        decisions.append(system.respond(ids))
        seconds.append(clock() - started)
    return seconds, decisions


def time_in_batches(system: Responder, rows: list[list[int]], batch_size: int, clock=time.perf_counter) -> tuple[float, list]:
    """Requests answered per second, in batches of `batch_size` in the sample's order, after one
    untimed batch, and the decisions made."""
    batches = [rows[start : start + batch_size] for start in range(0, len(rows), batch_size)]
    system.respond_batch(*pad(batches[0]))
    decisions = []
    started = clock()
    for batch in batches:
        intents, declined, layers = system.respond_batch(*pad(batch))
        decisions += list(zip(intents.tolist(), declined.tolist(), layers.tolist()))
    return len(rows) / (clock() - started), decisions


def sysctl(key: str):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def power_source():
    """"AC Power" or "Battery Power" on a Mac, from `pmset`; None where it can't be read."""
    try:
        first = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None
    return first.split("'")[1] if first.count("'") >= 2 else None


def machine() -> dict:
    """The machine and software the timings hold for."""
    memory = sysctl("hw.memsize")
    return {
        "model": sysctl("hw.model"),
        "chip": sysctl("machdep.cpu.brand_string"),
        "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"),
        "memory_gb": round(int(memory) / 2**30) if memory else None,
        "os": f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
    }


def load_average():
    """The one-minute load average, the number of processes running or waiting to; None where the
    system won't say."""
    try:
        return round(os.getloadavg()[0], 2)
    except OSError:
        return None


def cpu_idle():
    """The share of processor time left idle over the last few seconds, in %, from macOS's `top`; None
    elsewhere. macOS counts many briefly runnable threads in its load average, so on a quiet Mac
    the load can stay well above the number of busy cores, and idle time is the better guide."""
    try:
        sampled = subprocess.run(["top", "-l", "2", "-s", str(config.BENCHMARK_IDLE_SECONDS), "-n", "0"], capture_output=True, text=True, check=True, timeout=config.BENCHMARK_IDLE_SECONDS + 30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    usage = [line for line in sampled.splitlines() if line.startswith("CPU usage:")]
    try:
        return float(usage[-1].split(",")[-1].split("%")[0])
    except (IndexError, ValueError):
        return None


def power_mode():
    """The energy mode macOS's `pmset` reports, or None: `powermode` (0 is automatic, 1 low power,
    2 high power) where it is given, otherwise the older `lowpowermode` (0 or 1)."""
    try:
        settings = subprocess.run(["pmset", "-g"], capture_output=True, text=True, check=True, timeout=30).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    found = {}
    for line in settings:
        name, *value = line.split() or [""]
        if name in ("powermode", "lowpowermode") and value and value[0].isdigit():
            found.setdefault(name, f"{name} {value[0]}")
    return found.get("powermode") or found.get("lowpowermode")


def conditions() -> dict:
    """How the machine is running at this moment: its power source and energy mode, its load, and
    the processor time left idle over the last few seconds."""
    return {"power": power_source(), "power_mode": power_mode(), "load_average_1_min": load_average(), "cpu_idle_percent": cpu_idle(), "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def suitable(now: dict) -> bool:
    """Whether the machine is fit to time on: on mains power, with enough processor time idle.
    Where the system won't say, it doesn't count against the machine."""
    busy = now["cpu_idle_percent"] is not None and now["cpu_idle_percent"] < config.BENCHMARK_MIN_IDLE
    return now["power"] in (None, "AC Power") and not busy


def settled(now: dict) -> dict:
    """The machine's conditions once it is fit to time on, waiting up to
    `config.BENCHMARK_SETTLE_SECONDS` for a passing burst of other work, such as a scheduled scan,
    to end. Returns the last reading, fit or not."""
    deadline = time.monotonic() + config.BENCHMARK_SETTLE_SECONDS
    while not suitable(now) and time.monotonic() < deadline:
        time.sleep(5)  # where idle time can't be sampled, a reading comes back at once
        now = conditions()
    return now


def described(now: dict) -> str:
    idle = "an unknown share" if now["cpu_idle_percent"] is None else f"{now['cpu_idle_percent']}%"
    return f"on {now['power'] or 'unknown power'} with {idle} of its processor time idle"


def ready(seed: int, device: str, anyway: bool, report) -> dict:
    """The machine's conditions just before a device's timings. Unless `anyway` is set, if it is on
    battery or busy, this waits for it to settle, keeping the reading that made it wait, and stops
    if it doesn't."""
    record = {"seed": seed, "device": device, "before": conditions()}
    if not anyway and not suitable(record["before"]):
        report(f"Waiting up to {config.BENCHMARK_SETTLE_SECONDS / 60:g} minutes before seed {seed} on {device}: the machine is {described(record['before'])}.")
        record["busy_before"], record["before"] = record["before"], settled(record["before"])
        if not suitable(record["before"]):
            raise SystemExit(f"Stopped before seed {seed} on {device}: the machine was still {described(record['before'])}. Run make benchmark again when it is on mains power and quiet.")
    return record


def benchmark(data: Dataset, tokenizer, seeds, devices, anyway: bool = False, report=print) -> dict:
    """Time every system in `config.BENCHMARK_SYSTEMS` for each seed and device. Unless `anyway`
    is set, it waits for the machine to settle before each device's timings, and times them again
    if it is on battery or busy just after them, since they may have been disturbed; it stops if
    the machine doesn't settle. The conditions of any timings discarded are kept."""
    evaluation = json.loads((config.RESULTS_DIR / "evaluation_seeds.json").read_text())["runs"]
    chosen = sample(data.test.labels, config.BENCHMARK_REQUESTS, config.BENCHMARK_SAMPLE_SEED)
    rows = pieces(tokenizer, [data.test.texts[i] for i in chosen])
    torch.set_num_threads(config.BENCHMARK_THREADS)
    results = {f"{name}, {system}": {} for name, system in config.BENCHMARK_SYSTEMS}
    records, discarded = [], []
    for seed in seeds:
        models = {name: load_model(checkpoint_path(name, seed))[0] for name in dict(config.BENCHMARK_SYSTEMS)}
        fingerprints = {name: sha256_of(checkpoint_path(name, seed)) for name in models}
        for device in devices:
            for attempt in range(1, config.BENCHMARK_ATTEMPTS + 1):
                record = ready(seed, device, anyway, report)
                systems = []
                for name, system in config.BENCHMARK_SYSTEMS:
                    run = evaluation[name][str(seed)]
                    if run["checkpoint_sha256"] != fingerprints[name]:
                        raise ValueError(f"{name}, seed {seed}: its checkpoint changed after it was evaluated; run make evaluate first")
                    models[name].to(device)
                    expected, gflops = offline(name, seed, system, run, chosen)
                    systems.append((f"{name}, {system}", responder(name, seed, system, models[name], run, torch.device(device)), expected, gflops))
                # Batches shrink to sizes not seen before. Apple's GPU is assumed to prepare its code
                # for each new shape the first time it meets it, so one untimed pass in batches comes first.
                for _, system, _, _ in systems:
                    time_in_batches(system, rows, config.BENCHMARK_BATCH)
                timings = {label: [] for label, *_ in systems}
                rates = {label: [] for label, *_ in systems}
                agreements = {label: [] for label, *_ in systems}
                for round_number in range(config.BENCHMARK_ROUNDS):
                    for label, system, expected, _ in rotated(systems, round_number, config.BENCHMARK_ROUNDS):
                        seconds, decisions = time_one_at_a_time(system, rows, config.BENCHMARK_WARMUP)
                        rate, batch_decisions = time_in_batches(system, rows, config.BENCHMARK_BATCH)
                        timings[label].append(seconds)
                        rates[label].append(rate)
                        agreements[label] += [agreement(decisions, expected), agreement(batch_decisions, expected)]
                for label, system, _, gflops in systems:
                    entry = results[label].setdefault(device, {"seeds": {}})["seeds"].setdefault(str(seed), {})
                    entry["agreement_with_evaluation"] = min(agreements[label])
                    entry["gflops"] = gflops
                    entry["one_at_a_time"] = summary([s for one_round in timings[label] for s in one_round])
                    entry["rounds"] = [summary(one_round) for one_round in timings[label]]
                    # Each batched pass is short, so a passing disturbance moves it a lot: take the middle round.
                    entry["batched_requests_per_second"] = float(np.median(rates[label]))
                    entry["batched_rounds"] = rates[label]
                    entry["weights_mb"] = sum(p.numel() * p.element_size() for p in system.model.parameters()) / 1e6
                    report(f"{label}, seed {seed}, {device}: median {entry['one_at_a_time']['median_ms']:.2f} ms one at a time, {entry['batched_requests_per_second']:.0f} requests a second in batches of {config.BENCHMARK_BATCH}")
                record["after"] = conditions()
                if anyway or suitable(record["after"]):
                    break
                discarded.append({**record, "lowest_agreement_with_evaluation": min(min(values) for values in agreements.values())})
                if attempt == config.BENCHMARK_ATTEMPTS:
                    raise SystemExit(f"Stopped after seed {seed} on {device}: the machine was {described(record['after'])} just after its timings, {attempt} times running. Run make benchmark again when it is on mains power and quiet.")
                report(f"Timing seed {seed} on {device} again: just after its timings, the machine was {described(record['after'])}.")
            records.append(record)
        del models, systems
        if "mps" in devices:
            torch.mps.empty_cache()
    for label, by_device in results.items():
        for device, entry in by_device.items():
            per_seed = list(entry["seeds"].values())
            entry["summary"] = {
                key: {"mean": float(np.mean([s["one_at_a_time"][key] for s in per_seed])), "std": float(np.std([s["one_at_a_time"][key] for s in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0}
                for key in ("mean_ms", "median_ms", "p90_ms", "p99_ms")
            }
            rates = [s["batched_requests_per_second"] for s in per_seed]
            entry["summary"]["batched_requests_per_second"] = {"mean": float(np.mean(rates)), "std": float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.0}
            entry["summary"]["lowest_agreement_with_evaluation"] = min(s["agreement_with_evaluation"] for s in per_seed)
            entry["summary"]["weights_mb"] = per_seed[0]["weights_mb"]
            flops = [s["gflops"] for s in per_seed]
            entry["summary"]["gflops"] = {"mean": float(np.mean(flops)), "std": float(np.std(flops, ddof=1)) if len(flops) > 1 else 0.0}
    return {
        "machine": machine(),
        "settings": {
            "requests": len(rows),
            "out_of_scope_requests": sum(data.test.labels[i] == OOS_LABEL for i in chosen),
            "warmup": config.BENCHMARK_WARMUP,
            "rounds": config.BENCHMARK_ROUNDS,
            "threads": config.BENCHMARK_THREADS,
            "batch_size": config.BENCHMARK_BATCH,
            "precision": "float32",
            "seeds": list(seeds),
            "devices": list(devices),
        },
        "conditions": records,
        **({"discarded_passes": discarded} if discarded else {}),
        "systems": results,
    }


def table(results: dict) -> list[str]:
    """The main timings as a Markdown table, as the mean ± standard deviation over the seeds."""
    lines = ["| System | Device | Median per request (ms) | Mean per request (ms) | 90th percentile (ms) | Requests a second in batches | Agrees with the evaluation |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, by_device in results["systems"].items():
        for device, entry in by_device.items():
            s = entry["summary"]
            lines.append(
                f"| {label} | {device} | {s['median_ms']['mean']:.2f} ± {s['median_ms']['std']:.2f} | {s['mean_ms']['mean']:.2f} ± {s['mean_ms']['std']:.2f} | "
                f"{s['p90_ms']['mean']:.2f} ± {s['p90_ms']['std']:.2f} | {s['batched_requests_per_second']['mean']:.0f} ± {s['batched_requests_per_second']['std']:.0f} | "
                f"{100 * s['lowest_agreement_with_evaluation']:.1f}% |"
            )
    return lines


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Time every model answering requests on this machine.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(config.SEEDS))
    parser.add_argument("--devices", nargs="+", default=list(config.BENCHMARK_DEVICES), choices=["cpu", "mps"])
    parser.add_argument("--anyway", action="store_true", help="time even on battery power or a busy machine")
    args = parser.parse_args(argv)
    now = conditions()
    if not args.anyway and not suitable(now):
        raise SystemExit(f"Not timing: the machine is {described(now)}. Plug it in and stop other heavy work, or pass --anyway.")
    data = load(fetch(config.CLINC_FULL))
    check_counts(data)
    tokenizer = load_tokenizer(fetch(config.BERT_FILES["tokenizer.json"]), config.MAX_PIECES)
    results = benchmark(data, tokenizer, args.seeds, args.devices, args.anyway)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    path = config.RESULTS_DIR / "benchmark.json"
    path.write_text(json.dumps(results, indent=1))
    print(f"\nWrote {path.name}. Timings hold for {results['machine']['chip']} with {results['machine']['os']}, Python {results['machine']['python']} and PyTorch {results['machine']['torch']}:\n")
    print("\n".join(table(results)))


if __name__ == "__main__":
    main()
