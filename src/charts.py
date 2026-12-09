"""Draw the README's charts from the evaluation's results, and from nothing else.

Every number comes from results/evaluation.json, which `make evaluate` writes: the mean over the
seeds, with error bars of one standard deviation. Each title states what its chart shows, and the
figures in it are computed from the same results, so a chart can't drift from them.
"""

import json

import matplotlib

matplotlib.use("Agg")  # draw to files, without a window
import matplotlib.pyplot as plt

from src import config

DECLINE = "declining by distance"
FULL = ("full", f"last exit, {DECLINE}")
RULES = {"confidence": "confidence rule", "gated": "gated rule", "patience": "patience rule"}
NAMES = {"joint": "Joint", "two_stage": "Two-stage"}
COLOURS = {"full": "#222222", "two_stage": "#1f77b4", "joint": "#d62728", "shallow": "#7f7f7f"}
MARKERS = {"confidence": "o", "gated": "s", "patience": "^"}
SHALLOW = [name for name in config.VARIANTS if name.startswith("first_")]


def mean(value) -> float:
    return value["mean"] if isinstance(value, dict) else float(value)


def spread(value) -> float:
    return value["std"] if isinstance(value, dict) else 0.0


def measured(summary: dict, model: str, system: str, split: str = "test") -> dict:
    return summary[model]["systems"][system][split]


def point(summary, model, system, split="test"):
    """GFLOPs per in-scope request and in-scope accuracy in %, each with its spread."""
    m = measured(summary, model, system, split)
    return mean(m["gflops_in_scope"]), spread(m["gflops_in_scope"]), 100 * mean(m["in_scope_accuracy"]), 100 * spread(m["in_scope_accuracy"])


def finish(figure, axes, title: str, path) -> None:
    axes.set_title(title, fontsize=10.5, loc="left", wrap=True)
    axes.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def trade_off(summary: dict, path) -> tuple[str, list]:
    """In-scope accuracy against computation, for every exit rule and the shallow models."""
    figure, axes = plt.subplots(figsize=(8, 5))
    x, dx, y, dy = point(summary, *FULL)
    axes.errorbar(x, y, xerr=dx, yerr=dy, fmt="*", markersize=14, color=COLOURS["full"], label="Full model, all 12 layers")
    shallow = [point(summary, name, f"last exit, {DECLINE}") for name in SHALLOW if name in summary]
    axes.errorbar([p[0] for p in shallow], [p[2] for p in shallow], xerr=[p[1] for p in shallow], yerr=[p[3] for p in shallow], fmt="-D", color=COLOURS["shallow"], label="Shallow models, the first 2 to 10 layers")
    for model in NAMES:
        for rule, label in RULES.items():
            x_, dx_, y_, dy_ = point(summary, model, f"{rule} exit, {DECLINE}")
            axes.errorbar(x_, y_, xerr=dx_, yerr=dy_, fmt=MARKERS[rule], markersize=8, color=COLOURS[model], label=f"{NAMES[model]} model, {label}")
    axes.set_xlabel("Computation per in-scope request (GFLOPs, billions of floating-point operations)")
    axes.set_ylabel("In-scope accuracy (%)")
    axes.legend(fontsize=8, loc="lower right")
    fixed = point(summary, "two_stage", f"confidence exit, {DECLINE}")
    gated = point(summary, "two_stage", f"gated exit, {DECLINE}")
    title = (
        f"Stopping at the first confident exit cuts the two-stage model's computation to {fixed[0] / x:.0%} of the full model's "
        f"but costs {y - fixed[2]:.1f} points of in-scope accuracy; gated, it keeps {gated[2]:.1f}% at {gated[0] / x:.0%} "
        f"(test requests, declining by distance)"
    )
    finish(figure, axes, title, path)
    return title, [(fixed[2] < y, "the confidence rule costs in-scope accuracy"), (round(gated[2], 1) >= round(y, 1), "the gated rule keeps the full model's in-scope accuracy")]


def exits(summary: dict, path) -> tuple[str, list]:
    """Each exit's accuracy, as if every request stopped there."""
    figure, axes = plt.subplots(figsize=(8, 5))
    accuracy = {}
    for model in NAMES:
        rows = summary[model]["per_exit"]
        layers = [mean(r["layer"]) for r in rows]
        accuracy[model] = [100 * mean(r["accuracy"]) for r in rows]
        axes.errorbar(layers, accuracy[model], yerr=[100 * spread(r["accuracy"]) for r in rows], fmt="-o", color=COLOURS[model], label=f"{NAMES[model]} model, each exit")
    shallow = [(mean(summary[n]["per_exit"][0]["layer"]), 100 * mean(summary[n]["per_exit"][0]["accuracy"])) for n in SHALLOW + ["full"] if n in summary]
    axes.plot([s[0] for s in shallow], [s[1] for s in shallow], "D", color=COLOURS["shallow"], markersize=8, label="Shallow models and the full model")
    axes.set_xlabel("Layer the exit reads")
    axes.set_ylabel("Share of in-scope test requests answered right (%)")
    axes.set_xticks(range(1, 13))
    axes.legend(fontsize=8, loc="lower right")
    joint, two = accuracy["joint"], accuracy["two_stage"]
    better = [layer for layer, (a, b) in enumerate(zip(joint, two), start=1) if a > b]
    run = [better[0]] if better else []
    while run and run[-1] + 1 in better:
        run.append(run[-1] + 1)
    title = (
        f"Training all exits together makes exits {run[0]} to {run[-1]} more accurate ({joint[2]:.0f}% against {two[2]:.0f}% right "
        f"at layer 3) but costs a little at the last ({joint[-1]:.1f}% against {two[-1]:.1f}%)"
    ) if run else "Training all exits together makes no exit more accurate"
    finish(figure, axes, title, path)
    return title, [(len(run) >= 2 and 3 in run, "the joint model's exits are more accurate over a run of layers that includes 3"), (joint[-1] < two[-1], "the joint model's last exit is less accurate")]


def calibration(summary: dict, path) -> tuple[str, list]:
    """Calibration error at each exit, before and after temperature scaling."""
    figure, axes = plt.subplots(figsize=(8, 5))
    before, after = [], []
    for model in NAMES:
        rows = summary[model]["per_exit"]
        layers = [mean(r["layer"]) for r in rows]
        b, a = [100 * mean(r["ece_before"]) for r in rows], [100 * mean(r["ece_after"]) for r in rows]
        before += b
        after += a
        axes.plot(layers, b, "--", marker="o", color=COLOURS[model], alpha=0.5, label=f"{NAMES[model]} model, before")
        axes.plot(layers, a, "-", marker="o", color=COLOURS[model], label=f"{NAMES[model]} model, after")
    axes.set_yscale("log")
    ticks = [0.5, 1, 2, 5, 10, 20, 50]
    axes.set_yticks(ticks, [f"{t:g}%" for t in ticks])
    axes.minorticks_off()
    axes.set_xlabel("Layer the exit reads")
    axes.set_ylabel("Expected calibration error (log scale)")
    axes.set_xticks(range(1, 13))
    axes.legend(fontsize=8)
    title = (
        f"On average over the seeds, temperature scaling reduces every exit's calibration error, from as much as "
        f"{max(before):.0f}% to at most {max(after):.1f}% (in-scope test requests, 15 equal-width bins)"
    )
    finish(figure, axes, title, path)
    return title, [(all(a < b for a, b in zip(after, before)), "temperature scaling lowers every exit's calibration error")]


def stopping(summary: dict, path) -> tuple[str, list]:
    """Where requests stop under the comparison fixed in advance."""
    figure, axes = plt.subplots(figsize=(8, 5))
    counts = measured(summary, "two_stage", f"confidence exit, {DECLINE}")["exit_layers"]
    layers = list(range(1, 13))
    groups = (("in_scope_right", "In scope, right before declining", "#2ca02c"), ("in_scope_wrong", "In scope, wrong before declining", "#ff7f0e"), ("out_of_scope", "Out of scope", "#9467bd"))
    shares = {}
    width = 0.27
    for i, (key, label, colour) in enumerate(groups):
        numbers = mean(counts[key]) if isinstance(counts[key], dict) else counts[key]
        total = sum(numbers)
        shares[key] = [100 * n / total for n in numbers]
        axes.bar([layer + (i - 1) * width for layer in layers], shares[key], width=width, color=colour, label=label)
    axes.set_xlabel("Layer where the request stopped")
    axes.set_ylabel("Share of the group's test requests (%)")
    axes.set_xticks(layers)
    axes.legend(fontsize=8)
    title = (
        f"Unfamiliar and hard requests run deepest: {shares['out_of_scope'][-1]:.0f}% of out-of-scope requests and "
        f"{shares['in_scope_wrong'][-1]:.0f}% of the in-scope requests answered wrong reach layer 12, against "
        f"{shares['in_scope_right'][-1]:.0f}% of those answered right (two-stage model, confidence rule, before declining)"
    )
    finish(figure, axes, title, path)
    right = shares["in_scope_right"][-1]
    return title, [(shares["out_of_scope"][-1] > right and shares["in_scope_wrong"][-1] > right, "out-of-scope and wrongly answered requests reach layer 12 more often than rightly answered ones")]


def typos(summary: dict, path) -> tuple[str, list]:
    """Layers used and in-scope accuracy as typing slips increase."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5))
    rates = [0.0, *config.TYPO_RATES]
    splits = ["test", *(f"typos_{rate}" for rate in config.TYPO_RATES)]
    lines = [("two_stage", f"confidence exit, {DECLINE}", "Two-stage, confidence rule", "-o"), ("two_stage", f"gated exit, {DECLINE}", "Two-stage, gated rule", "-s"), ("joint", f"confidence exit, {DECLINE}", "Joint, confidence rule", "--o")]
    accuracies = []
    for model, system, label, style in lines:
        values = [measured(summary, model, system, split) for split in splits]
        accuracies.append([mean(v["in_scope_accuracy"]) for v in values])
        left.plot([100 * r for r in rates], [mean(v["layers_in_scope"]) for v in values], style, color=COLOURS[model], label=label)
        right.plot([100 * r for r in rates], [100 * mean(v["in_scope_accuracy"]) for v in values], style, color=COLOURS[model], label=label)
    full = [measured(summary, *FULL, split) for split in splits]
    left.plot([100 * r for r in rates], [12] * len(rates), ":", color=COLOURS["full"], label="Full model")
    accuracies.append([mean(v["in_scope_accuracy"]) for v in full])
    right.plot([100 * r for r in rates], [100 * a for a in accuracies[-1]], ":*", color=COLOURS["full"], label="Full model")
    left.set_xlabel("Letters given a typing slip (%)")
    left.set_ylabel("Layers per in-scope request")
    right.set_xlabel("Letters given a typing slip (%)")
    right.set_ylabel("In-scope accuracy (%)")
    for axes in (left, right):
        axes.grid(alpha=0.3)
        axes.legend(fontsize=8)
    used = [mean(measured(summary, "two_stage", f"confidence exit, {DECLINE}", split)["layers_in_scope"]) for split in splits]
    title = (
        f"Harder requests get more computation: with more typing slips the two-stage model's confidence rule uses "
        f"{used[0]:.1f}, {used[1]:.1f}, {used[2]:.1f} and {used[3]:.1f} layers, while every model's accuracy falls"
    )
    figure.suptitle(title, fontsize=10.5, x=0.01, ha="left", wrap=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    falling = all(all(b < a for a, b in zip(values, values[1:])) for values in accuracies)
    return title, [(all(b > a for a, b in zip(used, used[1:])), "more slips mean more layers"), (falling, "every model's accuracy falls with more slips")]


def out_of_scope(summary: dict, path) -> tuple[str, list]:
    """How well confidence and distance tell in-scope from out-of-scope requests at each exit."""
    figure, axes = plt.subplots(figsize=(8, 5))
    for model in NAMES:
        rows = summary[model]["per_exit"]
        layers = [mean(r["layer"]) for r in rows]
        for score, style in (("confidence", "--o"), ("distance", "-s")):
            axes.plot(layers, [100 * mean(r["auroc"][score]) for r in rows], style, color=COLOURS[model], label=f"{NAMES[model]} model, {score}")
    axes.set_xlabel("Layer the exit reads")
    axes.set_ylabel("AUROC, in-scope against out-of-scope test requests (%)")
    axes.set_xticks(range(1, 13))
    axes.legend(fontsize=8, loc="lower right")
    last = summary["full"]["per_exit"][0]["auroc"]
    rows = summary["two_stage"]["per_exit"]
    confidence_wins = [int(mean(r["layer"])) for r in rows if mean(r["auroc"]["confidence"]) > mean(r["auroc"]["distance"])]
    title = (
        f"At the last exit the Mahalanobis distance spots out-of-scope requests better than confidence (AUROC "
        f"{100 * mean(last['distance']):.1f}% against {100 * mean(last['confidence']):.1f}%), but at the two-stage model's "
        f"exits {confidence_wins[0]} to {confidence_wins[-1]} confidence does better"
    ) if confidence_wins else "The Mahalanobis distance spots out-of-scope requests better than confidence at every exit"
    contiguous = confidence_wins == list(range(confidence_wins[0], confidence_wins[-1] + 1)) if confidence_wins else True
    claims = [(mean(last["distance"]) > mean(last["confidence"]), "the distance's AUROC is higher at the full model's last exit"), (contiguous, "the exits where confidence does better form one run")]
    finish(figure, axes, title, path)
    return title, claims


DEVICES = {"cpu": "CPU, 8 threads", "mps": "Apple's GPU"}


def latency(summary: dict, timings: dict, path) -> tuple[str, list]:
    """In-scope accuracy against the measured time per request, one request at a time, per device."""
    devices = [device for device in DEVICES if device in timings["settings"]["devices"]]
    figure, panels = plt.subplots(1, len(devices), figsize=(5.5 * len(devices), 4.8), squeeze=False)
    systems = timings["systems"]

    def time_of(label, device):
        s = systems[label][device]["summary"]["mean_ms"]
        return s["mean"], s["std"]

    def accuracy_of(label):
        model, system = label.split(", ", 1)
        if system.startswith("every exit checked"):
            system = f"last exit, {DECLINE}"
        m = measured(summary, model, system)["in_scope_accuracy"]
        return 100 * mean(m), 100 * spread(m)

    for axes, device in zip(panels[0], devices):
        x, dx = time_of(f"full, last exit, {DECLINE}", device)
        y, dy = accuracy_of(f"full, last exit, {DECLINE}")
        axes.errorbar(x, y, xerr=dx, yerr=dy, fmt="*", markersize=14, color=COLOURS["full"], label="Full model, all 12 layers")
        checked = f"two_stage, every exit checked, none taken, {DECLINE}"
        if checked in systems:
            cx, cdx = time_of(checked, device)
            axes.errorbar(cx, y, xerr=cdx, fmt="x", markersize=10, color=COLOURS["two_stage"], label="Two-stage model checking every exit, never stopping early")
        shallow = [(time_of(f"{name}, last exit, {DECLINE}", device), accuracy_of(f"{name}, last exit, {DECLINE}")) for name in SHALLOW if f"{name}, last exit, {DECLINE}" in systems]
        axes.errorbar([t[0] for t, _ in shallow], [a[0] for _, a in shallow], xerr=[t[1] for t, _ in shallow], yerr=[a[1] for _, a in shallow], fmt="-D", color=COLOURS["shallow"], label="Shallow models, the first 2 to 10 layers")
        for model in NAMES:
            for rule in ("confidence", "gated"):
                label = f"{model}, {rule} exit, {DECLINE}"
                if label in systems:
                    (tx, tdx), (ay, ady) = time_of(label, device), accuracy_of(label)
                    axes.errorbar(tx, ay, xerr=tdx, yerr=ady, fmt=MARKERS[rule], markersize=8, color=COLOURS[model], label=f"{NAMES[model]} model, {RULES[rule]}")
        axes.set_title(DEVICES[device], fontsize=10)
        axes.set_xlabel("Mean time per request, one at a time (ms)")
        axes.set_ylabel("In-scope accuracy (%)")
        axes.grid(alpha=0.3)
    panels[0][-1].legend(fontsize=7, loc="lower right")
    def flops_of(label):  # counted on the very requests timed, which include out-of-scope ones
        return systems[label][devices[0]]["summary"]["gflops"]["mean"]

    fixed, full = f"two_stage, confidence exit, {DECLINE}", f"full, last exit, {DECLINE}"
    shares = {device: time_of(fixed, device)[0] / time_of(full, device)[0] for device in devices}
    flops_share = flops_of(fixed) / flops_of(full)
    places = {"cpu": "the CPU", "mps": "Apple's GPU"}
    parts = [f"{shares[device]:.0%}" + (" of the full model's time" if i == 0 else "") + f" on {places[device]}" for i, device in enumerate(devices)]
    title = (
        f"One request at a time, stopping at the first confident exit, the two-stage model takes {' and '.join(parts)}, "
        f"though it needs only {flops_share:.0%} of its FLOPs on the same requests (mean time per request)"
    )
    figure.suptitle(title, fontsize=10.5, x=0.01, ha="left", wrap=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return title, [(all(share > flops_share for share in shares.values()), "time saves less than FLOPs on every device")]


CHARTS = {"trade_off": trade_off, "exits": exits, "calibration": calibration, "stopping": stopping, "typos": typos, "out_of_scope": out_of_scope}


def draw_all(summary: dict, folder, timings: dict | None = None, check: bool = True, report=print) -> dict[str, str]:
    """Draw every chart into `folder` and return each one's title; the latency chart needs the
    benchmark's `timings`. Each title's wording rests on claims about the results; with `check`,
    a claim that no longer holds stops the drawing, so that a title is rewritten rather than left wrong."""
    folder.mkdir(parents=True, exist_ok=True)
    drawers = dict(CHARTS)
    if timings is not None:
        drawers["latency"] = lambda s, path: latency(s, timings, path)
    titles = {}
    for name, draw in drawers.items():
        titles[name], claims = draw(summary, folder / f"{name}.png")
        broken = [claim for holds, claim in claims if not holds]
        if check and broken:
            raise ValueError(f"{name}.png's title no longer holds ({'; '.join(broken)}): rewrite it in src/charts.py")
        report(f"{name}.png: {titles[name]}")
    return titles


def main() -> None:
    summary = json.loads((config.RESULTS_DIR / "evaluation.json").read_text())["summary"]
    benchmark = config.RESULTS_DIR / "benchmark.json"
    draw_all(summary, config.CHARTS_DIR, json.loads(benchmark.read_text()) if benchmark.exists() else None)


if __name__ == "__main__":
    main()
