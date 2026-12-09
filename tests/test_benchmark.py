import itertools
import json

import numpy as np
import pytest
import torch

from src import benchmark, config, predict
from src.benchmark import CHECK_ONLY, NO_CHECK, NeverStop, Responder, agreement, machine, power_source, rotated, sample, summary, time_one_at_a_time
from src.calibration import softmax
from src.data import OOS_LABEL, load
from src.download import sha256_of
from src.evaluate import Fitted, Outputs, declined_at, rule_exits
from src.exits import ConfidenceStop, Decline
from src.model import MultiExitModel, batched_forward
from src.ood import fit_gaussians, mahalanobis
from src.tokens import load_tokenizer, pad
from src.train import checkpoint_path, save
from tests.helpers import TINY

CPU = torch.device("cpu")


def test_the_sample_keeps_the_test_splits_mix_and_is_the_same_every_time():
    labels = [OOS_LABEL] * 200 + list(range(5)) * 180  # 1,100 requests, 200 of them out of scope
    chosen = sample(labels, 110, seed=0)
    assert len(chosen) == len(set(chosen)) == 110
    assert sum(labels[i] == OOS_LABEL for i in chosen) == 20
    assert chosen == sample(labels, 110, seed=0) and chosen != sample(labels, 110, seed=1)


def test_over_the_rounds_no_system_is_always_timed_early_or_late():
    items = list(range(11))
    orders = [rotated(items, r, 3) for r in range(3)]
    assert all(sorted(order) == items for order in orders)
    places = [np.mean([order.index(item) for order in orders]) for item in items]
    assert len(items) / 4 < min(places) and max(places) < 3 * len(items) / 4


def test_the_latency_summary_is_in_milliseconds():
    stats = summary([ms / 1000 for ms in range(1, 101)])
    assert stats["mean_ms"] == pytest.approx(50.5) and stats["median_ms"] == pytest.approx(50.5)
    assert stats["p90_ms"] == pytest.approx(90.1) and stats["p99_ms"] == pytest.approx(99.01)


def test_agreement_counts_every_decision_and_needs_one_for_each_request():
    assert agreement([(1, False, 3), (2, True, 6)], [(1, False, 3), (2, False, 6)]) == 0.5
    with pytest.raises(ValueError):
        agreement([(1, False, 3)], [(1, False, 3), (2, False, 6)])


def test_requests_are_timed_one_by_one_after_an_untimed_warm_up():
    ticks = iter(range(100))
    answered = []

    class Echo:
        def respond(self, ids):
            answered.append(int(ids[0, 0]))
            return int(ids[0, 0]), False, 12

    seconds, decisions = time_one_at_a_time(Echo(), [[5], [6], [7]], warmup=2, clock=lambda: next(ticks))
    assert answered == [5, 6, 5, 6, 7] and seconds == [1, 1, 1] and [d[0] for d in decisions] == [5, 6, 7]


def test_machine_details_survive_missing_tools(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(benchmark.subprocess, "run", missing)
    details, now = machine(), benchmark.conditions()
    assert details["chip"] is None and details["python"] and details["torch"] == torch.__version__
    assert power_source() is None and now["cpu_idle_percent"] is None and now["power_mode"] is None


def test_idle_time_is_read_from_tops_last_sample(monkeypatch):
    sampled = "Load Avg: 7.0\nCPU usage: 50.0% user, 10.0% sys, 40.0% idle\nLoad Avg: 7.0\nCPU usage: 14.2% user, 6.7% sys, 79.1% idle\n"
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *args, **kwargs: type("Done", (), {"stdout": sampled})())
    assert benchmark.cpu_idle() == 79.1


@pytest.fixture
def tiny():
    """A small multi-exit model, its outputs on 40 requests as the evaluation would see them, and
    settings fitted to them, so that some requests stop at each exit and some are declined, at
    early exits and at the last."""
    torch.manual_seed(0)
    model = MultiExitModel(TINY, 5, (1, 2, 3)).eval()
    generator = torch.Generator().manual_seed(1)
    rows = [[2, *torch.randint(5, TINY.vocab_size, (n,), generator=generator).tolist(), 3] for n in (3, 5, 8, 4, 6, 7, 2, 9) * 5]
    logits, cls = batched_forward(model, rows, CPU)
    labels = torch.arange(len(rows)) % 5
    gaussians = [fit_gaussians(cls[:, e], labels) for e in range(3)]
    distances = torch.stack([mahalanobis(cls[:, e], g) for e, g in enumerate(gaussians)], dim=1)
    outputs = Outputs(logits.double().numpy(), distances.double().numpy(), labels.numpy(), np.array([len(r) for r in rows]))
    temperatures = np.array([0.02, 0.03, 0.05])  # a random network's scores are nearly flat, so sharpen them
    confidence = softmax(outputs.logits, temperatures[None, :, None]).max(axis=2)
    limits = np.r_[np.quantile(outputs.distances[:, :2], 0.8, axis=0), np.quantile(outputs.distances[:, 2], 0.3)]
    fitted = Fitted(temperatures, np.quantile(confidence, 0.2, axis=0), limits)
    threshold = float(np.quantile(confidence[:, 0], 0.5))
    means, whiten = torch.stack([g.means for g in gaussians]), torch.stack([g.whiten for g in gaussians])
    return model, rows, outputs, fitted, threshold, means, whiten


CASES = [("last", "distance"), ("last", "confidence"), ("confidence", "distance"), ("confidence", "confidence"), ("gated", "distance"), ("none", "distance"), ("checked", "distance")]


@pytest.mark.parametrize("rule, decline_by", CASES)
def test_the_timed_decisions_are_the_evaluations(tiny, rule, decline_by):
    model, rows, outputs, fitted, threshold, means, whiten = tiny
    as_tensor = {key: torch.tensor(value, dtype=torch.float32) for key, value in vars(fitted).items()}
    decline = Decline(decline_by, as_tensor["temperatures"], as_tensor["lowest_confidence"], as_tensor["largest_distance"], means, whiten)
    gated = rule == "gated"
    stops = {
        "last": None,
        "none": NeverStop(),
        "checked": ConfidenceStop(as_tensor["temperatures"], 2.0),
        "confidence": ConfidenceStop(as_tensor["temperatures"], threshold),
        "gated": ConfidenceStop(as_tensor["temperatures"], threshold, means, whiten, as_tensor["largest_distance"]),
    }
    system = Responder(model, {"checked": "confidence"}.get(rule, rule), stops[rule], decline)

    offline_rule = "last" if rule in ("none", "checked") else rule
    probs = fitted.probabilities(outputs)
    index = rule_exits(offline_rule, threshold, probs, outputs.distances, fitted)
    declined = declined_at(decline_by, index, outputs, probs, fitted)
    if gated:
        declined &= index == 2
    expected = [(int(probs[i, e].argmax()), bool(d), int(model.exit_layers[e])) for i, (e, d) in enumerate(zip(index, declined))]

    assert [system.respond(torch.tensor([row])) for row in rows] == expected
    intents, batch_declined, layers = system.respond_batch(*pad(rows))
    assert list(zip(intents.tolist(), batch_declined.tolist(), layers.tolist())) == expected
    if offline_rule != "last":
        assert len(set(index.tolist())) > 1  # some requests stop early and some run on
    assert 0 < declined.mean() < 1  # some requests are declined and some kept


@pytest.fixture
def evaluated(tmp_path, monkeypatch, sample_path, tokenizer_path):
    """A full model and a two-stage model, untrained, with their outputs and Gaussians saved, and
    an evaluation run for each with certified settings, as `make benchmark` finds them."""
    monkeypatch.setattr(config, "CHECKPOINTS_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    data, tokenizer = load(sample_path), load_tokenizer(tokenizer_path, 64)
    torch.manual_seed(0)
    models = {"full": MultiExitModel(TINY, len(data.intents), (3,)), "two_stage": MultiExitModel(TINY, len(data.intents), (1, 2, 3))}
    for name, model in models.items():
        save(model.eval(), config.VARIANTS[name], 0, data.intents, 1.0, checkpoint_path(name, 0))
    predict.run(list(models), [0], data, tokenizer, CPU, report=lambda _: None)
    runs = {}
    for name in models:
        saved = np.load(predict.outputs_path(name, 0))
        logits, distances = saved["test_logits"].astype(np.float64), saved["test_mahalanobis"].astype(np.float64)
        temperatures = np.full(logits.shape[1], 0.05)
        confidence = softmax(logits, temperatures[None, :, None]).max(axis=2)
        last = logits.shape[1] - 1
        # Quantiles that fall between requests, so that no request sits exactly on a limit.
        limits = [float(np.quantile(distances[:, e], 0.7 if e < last else 0.3)) for e in range(logits.shape[1])]
        fitted = {"temperatures": temperatures.tolist(), "lowest_confidence": np.quantile(confidence, 0.2, axis=0).tolist(), "largest_distance": limits}
        systems = {"last exit, declining by distance": {"setting": "last"}}
        if name == "two_stage":
            systems["confidence exit, declining by distance"] = {"setting": float(np.quantile(confidence[:, 0], 0.45))}
            systems["gated exit, declining by distance"] = {"setting": float(np.quantile(confidence[:, 0], 0.2))}
        runs[name] = {"0": {"checkpoint_sha256": sha256_of(checkpoint_path(name, 0)), "fitted": fitted, "systems": systems}}
    config.RESULTS_DIR.mkdir()
    (config.RESULTS_DIR / "evaluation_seeds.json").write_text(json.dumps({"runs": runs}))
    systems = [("full", "last exit, declining by distance"), ("two_stage", NO_CHECK), ("two_stage", CHECK_ONLY)]
    systems += [("two_stage", f"{rule} exit, declining by distance") for rule in ("confidence", "gated")]
    monkeypatch.setattr(config, "BENCHMARK_SYSTEMS", tuple(systems))
    monkeypatch.setattr(config, "BENCHMARK_REQUESTS", len(data.test.labels))
    monkeypatch.setattr(config, "BENCHMARK_ROUNDS", 2)
    monkeypatch.setattr(config, "BENCHMARK_WARMUP", 1)
    quiet = {"power": "AC Power", "power_mode": None, "load_average_1_min": 1.0, "cpu_idle_percent": 90.0, "at": "now"}
    monkeypatch.setattr(benchmark, "conditions", lambda: quiet)  # the tests don't depend on how busy this machine is
    return data, tokenizer, runs


def test_the_systems_built_from_the_evaluation_make_its_decisions_and_cost_its_flops(evaluated):
    data, tokenizer, runs = evaluated
    threads = torch.get_num_threads()
    results = benchmark.benchmark(data, tokenizer, [0], ["cpu"], report=lambda _: None)
    torch.set_num_threads(threads)
    entries = {label.split(", ", 1)[1] if label.startswith("two_stage") else "full": by_device["cpu"]["seeds"]["0"] for label, by_device in results["systems"].items()}
    assert all(entry["agreement_with_evaluation"] == 1.0 for entry in entries.values())
    flops = {name: entry["gflops"] for name, entry in entries.items()}
    assert flops[NO_CHECK] == flops[CHECK_ONLY] > flops["full"] > flops["confidence exit, declining by distance"]
    every = list(range(len(data.test.labels)))
    decisions, _ = benchmark.offline("two_stage", 0, "gated exit, declining by distance", runs["two_stage"]["0"], every)
    assert any(layers < 3 for _, _, layers in decisions) and any(declined and layers == 3 for _, declined, layers in decisions)
    confident, _ = benchmark.offline("two_stage", 0, "confidence exit, declining by distance", runs["two_stage"]["0"], every)
    assert confident != decisions  # the two rules' settings lead to different decisions


def test_a_timed_decision_that_differs_from_the_evaluations_is_reported(evaluated, monkeypatch):
    data, tokenizer, _ = evaluated
    real = benchmark.offline

    def last_one_wrong(*args):
        decisions, gflops = real(*args)
        intent, declined, layers = decisions[-1]
        return decisions[:-1] + [(intent + 1, declined, layers)], gflops

    monkeypatch.setattr(benchmark, "offline", last_one_wrong)
    threads = torch.get_num_threads()
    results = benchmark.benchmark(data, tokenizer, [0], ["cpu"], report=lambda _: None)
    torch.set_num_threads(threads)
    assert all(by_device["cpu"]["summary"]["lowest_agreement_with_evaluation"] < 1.0 for by_device in results["systems"].values())


QUIET = {"power": "AC Power", "power_mode": None, "load_average_1_min": 1.0, "cpu_idle_percent": 90.0, "at": "now"}
BUSY = {**QUIET, "cpu_idle_percent": 50.0}
BATTERY = {**QUIET, "power": "Battery Power"}


@pytest.mark.parametrize("readings, stopped", [(lambda: itertools.repeat(BUSY), "Stopped before seed 0 on cpu"), (lambda: itertools.chain([QUIET], itertools.repeat(BATTERY)), "Stopped after seed 0 on cpu")])
def test_timing_stops_if_the_machine_stays_busy_or_on_battery(evaluated, monkeypatch, readings, stopped):
    data, tokenizer, _ = evaluated
    sequence = readings()
    monkeypatch.setattr(benchmark, "conditions", lambda: next(sequence))
    monkeypatch.setattr(config, "BENCHMARK_SETTLE_SECONDS", 0)
    threads = torch.get_num_threads()
    with pytest.raises(SystemExit, match=stopped):
        benchmark.benchmark(data, tokenizer, [0], ["cpu"], report=lambda _: None)
    torch.set_num_threads(threads)


def test_timing_waits_for_a_passing_burst_of_other_work_and_keeps_its_readings(evaluated, monkeypatch):
    data, tokenizer, _ = evaluated
    sequence = iter([BUSY, BUSY, QUIET, BATTERY, QUIET])
    monkeypatch.setattr(benchmark, "conditions", lambda: next(sequence))
    monkeypatch.setattr(benchmark.time, "sleep", lambda seconds: None)
    waits = []
    threads = torch.get_num_threads()
    results = benchmark.benchmark(data, tokenizer, [0], ["cpu"], report=lambda line: waits.append(line) if line.startswith("Waiting") else None)
    torch.set_num_threads(threads)
    assert results["conditions"] == [{"seed": 0, "device": "cpu", "busy_before": BUSY, "before": QUIET, "after": BATTERY, "settled_after": QUIET}]
    assert len(waits) == 2 and "50.0% of its processor time idle" in waits[0] and "Battery Power" in waits[1]
