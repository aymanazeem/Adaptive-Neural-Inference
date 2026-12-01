import numpy as np
import pytest

from src.data import OOS_LABEL
from src.evaluate import SETS, Fitted, Outputs, collect, evaluate_run, rounded, system, table
from src.flops import request_flops


def synthetic(seed=0, per_class=40, classes=3, exits=3, oos=20, spread=1.5):
    """Outputs whose deeper exits are surer of the right intent, and whose out-of-scope requests lie far away."""
    rng = np.random.default_rng(seed)
    labels = np.r_[np.repeat(np.arange(classes), per_class), np.full(oos, OOS_LABEL)]
    logits = rng.normal(0, 1, (len(labels), exits, classes))
    inside = labels != OOS_LABEL
    for e in range(exits):
        logits[np.where(inside)[0], e, labels[inside]] += spread * (e + 1)
    distances = rng.gamma(2.0, 1.0, (len(labels), exits)) + np.where(inside, 0.0, 6.0)[:, None]
    return Outputs(logits, distances, labels, rng.integers(4, 15, len(labels)))


def run(sets, exits=(1, 2, 3)):
    labels = sets["val"].labels
    rows = np.arange(len(labels))
    return evaluate_run(np.array(exits), sets, rows[::2], rows[1::2])


def sets_for(seed=0, **kwargs):
    return {name: synthetic(seed=seed + i, **kwargs) for i, name in enumerate(SETS)}


def test_no_setting_depends_on_the_test_requests():
    sets = sets_for()
    before = run(sets)
    sets["test"] = synthetic(seed=99, spread=0.1)
    after = run(sets)
    assert after["fitted"] == before["fitted"]
    assert {k: v["setting"] for k, v in after["systems"].items()} == {k: v["setting"] for k, v in before["systems"].items()}
    assert after["per_exit"] != before["per_exit"]


def test_a_multi_exit_model_gets_every_rule_and_a_single_exit_model_only_its_last():
    multi = run(sets_for())
    assert set(multi["systems"]) == {
        "last exit, declining by confidence",
        "last exit, declining by distance",
        "confidence exit, declining by confidence",
        "confidence exit, declining by distance",
        "gated exit, declining by distance",
        "patience exit, declining by confidence",
        "patience exit, declining by distance",
    }
    single_sets = {name: s.rows(slice(None)) for name, s in sets_for().items()}
    for s in single_sets.values():
        s.logits, s.distances = s.logits[:, -1:], s.distances[:, -1:]
    single = run(single_sets, exits=(12,))
    assert set(single["systems"]) == {"last exit, declining by confidence", "last exit, declining by distance"}
    assert "curve" not in single and single["systems"]["last exit, declining by confidence"]["test"]["layers_in_scope"] == 12


def test_declining_an_in_scope_request_counts_as_a_wrong_answer():
    # One exit, two intents. Every in-scope answer is right; two of them, and one out-of-scope
    # request, fall below the lowest confidence the exit accepts, 0.8.
    sure, unsure = np.log(0.95 / 0.05), np.log(0.6 / 0.4)
    logits = np.array([[[sure, 0.0]], [[sure, 0.0]], [[unsure, 0.0]], [[unsure, 0.0]], [[unsure, 0.0]], [[sure, 0.0]]])
    labels = np.array([0, 0, 0, 0, OOS_LABEL, OOS_LABEL])
    outputs = Outputs(logits, np.zeros((6, 1)), labels, np.full(6, 8))
    fitted = Fitted(np.ones(1), np.array([0.8]), np.array([1.0]))
    report = system(np.zeros(6, dtype=int), "confidence", "last", outputs, fitted.probabilities(outputs), fitted, np.array([12]))
    assert report["answer_accuracy"] == 1.0
    assert report["in_scope_declined"] == 0.5 and report["in_scope_accuracy"] == 0.5
    assert report["oos_recall"] == 0.5
    assert report["exit_layers"]["in_scope_right"][11] == 4


def test_each_rule_pays_for_the_exits_and_gates_it_runs():
    outputs = synthetic()
    fitted = Fitted(np.ones(3), np.zeros(3), np.full(3, np.inf))
    probs, exits, last = fitted.probabilities(outputs), np.array([1, 2, 3]), np.full(len(outputs.labels), 2)
    classes = probs.shape[2]

    def gflops(rule, decline_by, exit_index=last):
        return system(exit_index, decline_by, rule, outputs, probs, fitted, exits)["gflops_in_scope"]

    inside = outputs.in_scope.pieces
    expected = request_flops(inside, 3, 1, 0, classes).mean() / 1e9
    assert gflops("last", "confidence") == pytest.approx(expected)  # the earlier exits never run
    assert gflops("last", "distance") == pytest.approx(request_flops(inside, 3, 1, 1, classes).mean() / 1e9)
    assert gflops("confidence", "confidence") == pytest.approx(request_flops(inside, 3, 3, 0, classes).mean() / 1e9)
    assert gflops("gated", "distance") == pytest.approx(request_flops(inside, 3, 3, 3, classes).mean() / 1e9)
    first = np.zeros(len(outputs.labels), dtype=int)
    assert gflops("confidence", "distance", first) == pytest.approx(request_flops(inside, 1, 1, 1, classes).mean() / 1e9)


def test_a_rule_with_no_certified_threshold_runs_every_request_to_the_last_exit():
    sets = sets_for()
    for s in sets.values():
        s.logits[:, :-1] = np.roll(s.logits[:, -1:], 1, axis=2) * 3  # early exits confidently disagree
    report = run(sets)
    confidence = report["systems"]["confidence exit, declining by confidence"]
    assert confidence["setting"] is None
    assert confidence["test"]["layers_in_scope"] == 3 and confidence["test"]["differs_from_last_exit"] == 0.0


def test_far_away_out_of_scope_requests_are_declined_by_distance():
    report = run(sets_for())
    assert report["systems"]["last exit, declining by distance"]["test"]["oos_recall"] > 0.9


def test_results_across_seeds_are_summarised_and_missing_values_kept():
    summary = collect([{"a": 1.0, "b": [1, 2], "c": None}, {"a": 3.0, "b": [3, 4], "c": 0.5}])
    assert summary["a"] == {"mean": 2.0, "std": pytest.approx(np.sqrt(2)), "min": 1.0, "max": 3.0}
    assert summary["b"]["mean"] == [2.0, 3.0]
    assert summary["c"] == [None, 0.5]


def test_the_printed_table_shows_each_models_rules_as_mean_and_spread():
    seeds = [run(sets_for(seed=s)) for s in range(3)]
    summary = {"two_stage": collect(seeds)}
    lines = table(summary)
    assert lines[0].startswith("| Model | Exit rule") and len(lines) == 2 + 5  # header, rule line, five systems
    measured = summary["two_stage"]["systems"]["confidence exit, declining by distance"]["test"]["in_scope_accuracy"]
    row = next(line for line in lines if "| confidence exit, declining by distance |" in line)
    assert f"{measured['mean'] * 100:.1f} ± {measured['std'] * 100:.1f}" in row


def test_numbers_are_rounded_to_significant_figures():
    assert rounded({"x": [0.123456789, 12345.6789]}, 4) == {"x": [0.1235, 12350.0]}
