"""Judge every trained model from its saved outputs, choosing every setting on validation data first.

For each model and seed, every setting is fitted or certified on the validation halves before the
test requests are read. Then, on the test requests, it measures:
- each exit's accuracy and calibration, as if every request stopped there;
- how well each exit's scores tell in-scope requests from out-of-scope ones;
- each exit rule: where requests stop, how often an early answer differs from the last exit's,
  and the accuracy, out-of-scope recall and computation that result;
- the same rules on the copies of the test requests with typing slips.
It then summarises each measure across seeds and writes it all to results/evaluation.json.
"""

import json
from dataclasses import dataclass

import numpy as np

from src import config
from src.calibration import brier, ece, ece_equal_mass, fit_temperature, nll, reliability, softmax
from src.data import OOS_LABEL, Dataset, check_counts, halves, load
from src.download import fetch
from src.exits import choose, confidence_exits, gated_exits, patience_exits, pick
from src.flops import request_flops
from src.ood import accepted_at, aupr_out, auroc, energy, keep_threshold
from src.predict import outputs_path

SETS = ("val", "test", *(f"typos_{rate}" for rate in config.TYPO_RATES))


@dataclass
class Outputs:
    """One set of requests as a model saw them: every exit's logits and distances."""

    logits: np.ndarray  # (rows, exits, classes)
    distances: np.ndarray  # (rows, exits), squared Mahalanobis distances
    labels: np.ndarray
    pieces: np.ndarray

    def rows(self, keep) -> "Outputs":
        return Outputs(self.logits[keep], self.distances[keep], self.labels[keep], self.pieces[keep])

    @property
    def in_scope(self) -> "Outputs":
        return self.rows(self.labels != OOS_LABEL)

    @property
    def out_of_scope(self) -> "Outputs":
        return self.rows(self.labels == OOS_LABEL)


def read(path) -> tuple[np.ndarray, dict[str, Outputs], str]:
    """A model's saved outputs: its exits, each set of requests, and its checkpoint's fingerprint."""
    saved = np.load(path)
    sets = {
        name: Outputs(
            saved[f"{name}_logits"].astype(np.float64),
            saved[f"{name}_mahalanobis"].astype(np.float64),
            saved[f"{name}_labels"],
            saved[f"{name}_pieces"],
        )
        for name in SETS
    }
    return saved["exits"], sets, str(saved["checkpoint_sha256"])


@dataclass
class Fitted:
    """Settings fitted on the first validation half: per exit, a temperature, the lowest calibrated
    confidence it accepts, and the largest Mahalanobis distance it accepts."""

    temperatures: np.ndarray
    lowest_confidence: np.ndarray
    largest_distance: np.ndarray

    def probabilities(self, outputs: Outputs) -> np.ndarray:
        return softmax(outputs.logits, self.temperatures[None, :, None])


def fit(outputs: Outputs, keep: float) -> Fitted:
    exits = outputs.logits.shape[1]
    temperatures = np.array([fit_temperature(outputs.logits[:, e], outputs.labels) for e in range(exits)])
    confidence = softmax(outputs.logits, temperatures[None, :, None]).max(axis=2)
    return Fitted(
        temperatures=temperatures,
        lowest_confidence=np.array([keep_threshold(confidence[:, e], keep) for e in range(exits)]),
        largest_distance=np.array([-keep_threshold(-outputs.distances[:, e], keep) for e in range(exits)]),
    )


def rule_exits(rule: str, setting, probs: np.ndarray, distances: np.ndarray, fitted: Fitted) -> np.ndarray:
    """Where each request answers under an exit rule. A setting of None means no threshold could be
    certified, so every request runs to the last exit."""
    if setting is None or rule == "last":
        return np.full(len(probs), probs.shape[1] - 1)
    if rule == "confidence":
        return confidence_exits(probs, setting)
    if rule == "gated":
        return gated_exits(probs, distances, setting, fitted.largest_distance)
    if rule == "patience":
        return patience_exits(probs.argmax(axis=2), setting)
    raise ValueError(f"unknown exit rule {rule}")


def certify(rule: str, check: Outputs, fitted: Fitted):
    """The most aggressive setting of `rule` certified on the second validation half, or None."""
    probs = fitted.probabilities(check)
    last = probs[:, -1].argmax(axis=1)

    def disagreements(setting) -> int:
        answered = pick(probs, rule_exits(rule, setting, probs, check.distances, fitted))
        return int((answered.argmax(axis=1) != last).sum())

    candidates = range(probs.shape[1] - 1, 0, -1) if rule == "patience" else config.THRESHOLDS
    return choose(candidates, disagreements, len(check.labels), config.EPSILON, config.DELTA)


def declined_at(decline_by: str, exit_index: np.ndarray, outputs: Outputs, probs: np.ndarray, fitted: Fitted) -> np.ndarray:
    """Whether each request is declined at the given exit, by its confidence or its distance there."""
    rows = np.arange(len(exit_index))
    if decline_by == "confidence":
        return probs[rows, exit_index].max(axis=1) < fitted.lowest_confidence[exit_index]
    return outputs.distances[rows, exit_index] > fitted.largest_distance[exit_index]


def system(exit_index: np.ndarray, decline_by: str, rule: str, outputs: Outputs, probs: np.ndarray, fitted: Fitted, exits: np.ndarray) -> dict:
    """What a model with an exit rule and a way of declining does on a set of requests, given
    its calibrated probabilities `probs`. `rule` decides what the computation costs: "last" runs
    no earlier exit, and "gated" checks the distance at every exit it runs."""
    answer = pick(probs, exit_index)
    prediction = answer.argmax(axis=1)
    declined = declined_at(decline_by, exit_index, outputs, probs, fitted)
    final = np.full(len(exit_index), len(exits) - 1)
    early = exit_index < final
    layers = exits[exit_index]
    if rule == "last":
        checked = np.ones_like(layers)  # the earlier exits never run
    else:
        checked = np.searchsorted(exits, layers, side="right")  # exits run up to and including the one answering
    gates = checked if rule == "gated" else (np.ones_like(checked) if decline_by == "distance" else np.zeros_like(checked))
    flops = request_flops(outputs.pieces, layers, checked, gates, probs.shape[2])
    in_scope = outputs.labels != OOS_LABEL
    right = prediction == outputs.labels
    last = probs[:, -1].argmax(axis=1)
    kept_and_right_at_last = (last == outputs.labels) & ~declined_at(decline_by, final, outputs, probs, fitted)

    def counts(where) -> list[int]:
        return [int(n) for n in np.bincount(layers[where], minlength=13)[1:]]

    return {
        "in_scope_accuracy": float((right & ~declined)[in_scope].mean()),
        "answer_accuracy": float(right[in_scope].mean()),
        "differs_from_last_exit": float((prediction != last)[in_scope].mean()),
        "in_scope_declined": float(declined[in_scope].mean()),
        "in_scope_declined_early": float((declined & early)[in_scope].mean()),
        "in_scope_declined_at_last_exit": float((declined & ~early)[in_scope].mean()),
        "declined_early_but_kept_and_right_at_last_exit": float((declined & early & kept_and_right_at_last)[in_scope].mean()),
        "oos_recall": float(declined[~in_scope].mean()),
        "layers_in_scope": float(layers[in_scope].mean()),
        "layers_out_of_scope": float(layers[~in_scope].mean()),
        "gflops_in_scope": float(flops[in_scope].mean() / 1e9),
        "gflops_out_of_scope": float(flops[~in_scope].mean() / 1e9),
        "exit_layers": {
            "in_scope_right": counts(in_scope & right),
            "in_scope_wrong": counts(in_scope & ~right),
            "out_of_scope": counts(~in_scope),
        },
    }


def per_exit(test: Outputs, fitted: Fitted, exits: np.ndarray) -> list[dict]:
    """Each exit on the test requests, as if every request stopped there."""
    inside, outside = test.in_scope, test.out_of_scope
    raw = softmax(inside.logits)
    calibrated = fitted.probabilities(inside)
    calibrated_out = fitted.probabilities(outside)
    rows = []
    for e, layer in enumerate(exits):
        right = calibrated[:, e].argmax(axis=1) == inside.labels
        confidence = calibrated[:, e].max(axis=1)
        scores = {
            "confidence": (confidence, calibrated_out[:, e].max(axis=1)),
            "energy": (energy(inside.logits[:, e]), energy(outside.logits[:, e])),
            "distance": (-inside.distances[:, e], -outside.distances[:, e]),
        }
        rows.append(
            {
                "layer": int(layer),
                "accuracy": float(right.mean()),
                "temperature": float(fitted.temperatures[e]),
                "ece_before": ece(raw[:, e].max(axis=1), right, config.ECE_BINS),
                "ece_after": ece(confidence, right, config.ECE_BINS),
                "ece_equal_mass_before": ece_equal_mass(raw[:, e].max(axis=1), right, config.ECE_BINS),
                "ece_equal_mass_after": ece_equal_mass(confidence, right, config.ECE_BINS),
                "nll_before": nll(raw[:, e], inside.labels),
                "nll_after": nll(calibrated[:, e], inside.labels),
                "brier_after": brier(calibrated[:, e], inside.labels),
                "reliability_after": reliability(confidence, right, config.ECE_BINS),
                "auroc": {name: auroc(*pair) for name, pair in scores.items()},
                "aupr_out": {name: aupr_out(*pair) for name, pair in scores.items()},
                "oos_accepted_at_95": {name: accepted_at(*pair, keep=0.95) for name, pair in scores.items()},
                "oos_recall": {
                    "confidence": float((calibrated_out[:, e].max(axis=1) < fitted.lowest_confidence[e]).mean()),
                    "distance": float((outside.distances[:, e] > fitted.largest_distance[e]).mean()),
                },
            }
        )
    return rows


def oracle(test: Outputs, fitted: Fitted, exits: np.ndarray) -> dict:
    """An upper bound no real rule can reach: each in-scope request stops at its first right exit."""
    inside = test.in_scope
    right = fitted.probabilities(inside).argmax(axis=2) == inside.labels[:, None]
    index = np.where(right.any(axis=1), right.argmax(axis=1), right.shape[1] - 1)
    return {"answer_accuracy": float(right.any(axis=1).mean()), "layers": float(exits[index].mean())}


def evaluate_run(exits: np.ndarray, sets: dict[str, Outputs], fit_rows, certify_rows) -> dict:
    fitted = fit(sets["val"].rows(fit_rows).in_scope, config.KEEP)
    check = sets["val"].rows(certify_rows).in_scope
    rules = {"last": "last"}
    if len(exits) > 1:
        rules |= {rule: certify(rule, check, fitted) for rule in ("confidence", "gated", "patience")}
    probs = {name: fitted.probabilities(sets[name]) for name in SETS[1:]}
    systems = {}
    for rule, setting in rules.items():
        for decline_by in ("confidence", "distance"):
            if rule == "gated" and decline_by == "confidence":
                continue  # the gate already uses the distance
            cost = rule if setting is not None else "last"  # with no certified setting, only the last exit runs
            systems[f"{rule} exit, declining by {decline_by}"] = {
                "setting": setting,
                **{
                    name: system(rule_exits(rule, setting, probs[name], sets[name].distances, fitted), decline_by, cost, sets[name], probs[name], fitted, exits)
                    for name in SETS[1:]
                },
            }
    report = {
        "exits": [int(e) for e in exits],
        "fitted": {k: [float(x) for x in v] for k, v in vars(fitted).items()},
        "per_exit": per_exit(sets["test"], fitted, exits),
        "systems": systems,
    }
    if len(exits) > 1:
        report["oracle"] = oracle(sets["test"], fitted, exits)
    return report


def summarise(values: list) -> dict:
    """Mean, standard deviation, lowest and highest across seeds, for numbers or lists of numbers."""
    array = np.array(values, dtype=float)
    return {"mean": array.mean(axis=0).tolist(), "std": array.std(axis=0, ddof=1).tolist() if len(values) > 1 else 0.0, "min": array.min(axis=0).tolist(), "max": array.max(axis=0).tolist()}


def collect(tree: list):
    """Turn a list of identically shaped results, one per seed, into one tree of summaries. Where
    a value is missing in some seeds, such as a threshold none could be certified for, or is text,
    the seeds' values are kept as they are."""
    first = tree[0]
    if isinstance(first, dict):
        return {key: collect([branch[key] for branch in tree]) for key in first}
    if isinstance(first, list) and first and isinstance(first[0], dict):
        return [collect([branch[i] for branch in tree]) for i in range(len(first))]
    if any(branch is None for branch in tree) or isinstance(first, str) or (isinstance(first, list) and any(None in branch for branch in tree)):
        return first if all(branch == first for branch in tree) else list(tree)
    return summarise(tree)


def rounded(tree, digits: int = 6):
    """Round every number to `digits` significant figures, to keep the results file small."""
    if isinstance(tree, dict):
        return {key: rounded(value, digits) for key, value in tree.items()}
    if isinstance(tree, list):
        return [rounded(value, digits) for value in tree]
    if isinstance(tree, float):
        return float(f"{tree:.{digits}g}")
    return tree


def evaluate_all(data: Dataset, report=print) -> tuple[dict, dict, dict]:
    """Evaluate every model and seed with saved outputs. Returns the settings used, the summary
    across seeds and every seed's own results."""
    fit_rows, certify_rows = halves(data.val.labels, config.HALVES_SEED)
    runs, summary, evaluated = {}, {}, {}
    for name in config.VARIANTS:
        seeds = [seed for seed in config.SEEDS if outputs_path(name, seed).exists()]
        if not seeds:
            report(f"{name}: no saved outputs, skipped")
            continue
        runs[name] = {}
        for seed in seeds:
            exits, sets, fingerprint = read(outputs_path(name, seed))
            if not np.array_equal(sets["val"].labels, data.val.labels):
                raise ValueError(f"{name}, seed {seed}: its saved validation labels don't match the data, so the halves would be wrong; save its outputs again")
            runs[name][str(seed)] = {"checkpoint_sha256": fingerprint, **evaluate_run(exits, sets, fit_rows, certify_rows)}
        summary[name] = collect(list(runs[name].values()))
        evaluated[name] = seeds
        missing = [seed for seed in config.SEEDS if seed not in seeds]
        report(f"{name}: evaluated {len(seeds)} seed{'s' * (len(seeds) != 1)}" + (f"; no outputs yet for seeds {missing}" if missing else ""))
    settings = {
        "seeds": evaluated,
        "epsilon": config.EPSILON,
        "delta": config.DELTA,
        "keep": config.KEEP,
        "ece_bins": config.ECE_BINS,
        "thresholds": list(config.THRESHOLDS),
        "fitting_half": len(fit_rows),
        "certifying_half": len(certify_rows),
    }
    return settings, summary, runs


def write(settings: dict, summary: dict, runs: dict, report=print) -> None:
    """Write the summary to results/evaluation.json and every seed's results to evaluation_seeds.json."""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    for name, content in (("evaluation.json", {"settings": settings, "summary": summary}), ("evaluation_seeds.json", {"settings": settings, "runs": runs})):
        path = config.RESULTS_DIR / name
        path.write_text(json.dumps(rounded(content), separators=(",", ":")))
        report(f"Wrote {path.name}, {path.stat().st_size / 1e6:.1f} MB")


# The systems the printed table shows, each declining by distance except one baseline per model.
TABLE_SYSTEMS = (
    "last exit, declining by confidence",
    "last exit, declining by distance",
    "confidence exit, declining by distance",
    "gated exit, declining by distance",
    "patience exit, declining by distance",
)
TABLE_COLUMNS = (
    ("In-scope accuracy", "in_scope_accuracy", 100, 1),
    ("Out-of-scope recall", "oos_recall", 100, 1),
    ("Layers", "layers_in_scope", 1, 2),
    ("GFLOPs", "gflops_in_scope", 1, 3),
    ("Differs from last exit", "differs_from_last_exit", 100, 2),
)


def table(summary: dict, split: str = "test") -> list[str]:
    """The main results as a Markdown table: each model and exit rule on `split`, as the mean and
    standard deviation across seeds. Accuracy, recall and the differing share are percentages;
    layers and GFLOPs are per in-scope request."""
    lines = ["| Model | Exit rule and how it declines | " + " | ".join(name for name, *_ in TABLE_COLUMNS) + " |"]
    lines.append("| --- | --- | " + " | ".join("---:" for _ in TABLE_COLUMNS) + " |")
    for model, results in summary.items():
        for system in TABLE_SYSTEMS:
            if system not in results["systems"]:
                continue
            measured = results["systems"][system][split]
            cells = [f"{measured[key]['mean'] * scale:.{digits}f} ± {measured[key]['std'] * scale:.{digits}f}" for _, key, scale, digits in TABLE_COLUMNS]
            lines.append(f"| {model} | {system} | " + " | ".join(cells) + " |")
    return lines


SPLIT_NAMES = {"test": "Test requests", **{f"typos_{rate}": f"Slips in about {rate:.0%} of letters" for rate in config.TYPO_RATES}}


def promise_table(summary: dict) -> list[str]:
    """For each set of requests, the early-exit rule whose answers differ most often from the last
    exit's in its worst seed. The promise of at most EPSILON covers requests like the validation
    ones, so only the first row is held to it."""
    lines = ["| Requests | Rule whose answers differ most | Mean over seeds | Worst seed |", "| --- | --- | ---: | ---: |"]
    for split, label in SPLIT_NAMES.items():
        # Declining doesn't change which intent a rule picks, so each exit rule is counted once.
        candidates = [
            (results["systems"][system][split]["differs_from_last_exit"], f"{model}, {system.split(' exit')[0]} rule")
            for model, results in summary.items()
            for system in results["systems"]
            if not system.startswith("last exit") and system.endswith("declining by distance")
        ]
        if candidates:
            share, name = max(candidates, key=lambda item: item[0]["max"])
            lines.append(f"| {label} | {name} | {share['mean'] * 100:.2f}% | {share['max'] * 100:.2f}% |")
    return lines


def main() -> None:
    data = load(fetch(config.CLINC_FULL))
    check_counts(data)
    settings, summary, runs = evaluate_all(data)
    write(settings, summary, runs)
    print("\nOn the test requests, as the mean ± standard deviation over the seeds:\n")
    print("\n".join(table(summary)))
    print(f"\nThe promise: at most {config.EPSILON:.0%} of in-scope requests get a different answer from the last exit's, for requests like the validation ones.\n")
    print("\n".join(promise_table(summary)))


if __name__ == "__main__":
    main()
