import numpy as np
import pytest

from src.data import OOS_LABEL
from src.evaluate import SETS, Fitted, Outputs, collect, evaluate_run, fit, oracle, promise_table, rounded, system, table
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


def settings_of(report) -> dict:
    return {name: system["setting"] for name, system in report["systems"].items()}


# Enough in-scope requests in each validation half (315) for a 1% promise at 95% confidence, which
# needs at least 299, so that real thresholds get certified and the checks below compare them.
LARGE = {"per_class": 210}


def test_no_setting_depends_on_the_test_requests():
    sets = sets_for(**LARGE)
    before = run(sets)
    assert all(setting is not None for setting in settings_of(before).values())
    for name in SETS[1:]:
        sets[name] = synthetic(seed=99, spread=0.1, **LARGE)
    after = run(sets)
    assert after["fitted"] == before["fitted"] and settings_of(after) == settings_of(before)
    assert after["per_exit"] != before["per_exit"]


def test_no_setting_depends_on_the_out_of_scope_validation_requests():
    sets = sets_for(**LARGE)
    before = run(sets)
    outside = sets["val"].labels == OOS_LABEL
    sets["val"].logits[outside] = np.random.default_rng(5).normal(0, 10, sets["val"].logits[outside].shape)
    sets["val"].distances[outside] = 0.0
    after = run(sets)
    assert after["fitted"] == before["fitted"] and settings_of(after) == settings_of(before)


def test_the_certifying_half_sets_thresholds_but_fits_nothing():
    sets = sets_for(**LARGE)
    before = run(sets)
    certifying = np.zeros(len(sets["val"].labels), dtype=bool)
    certifying[1::2] = True
    rows = np.where(certifying & (sets["val"].labels != OOS_LABEL))[0]
    sets["val"].logits[rows, :-1] = np.roll(sets["val"].logits[rows, -1:], 1, axis=2) * 3  # early exits confidently disagree
    after = run(sets)
    assert after["fitted"] == before["fitted"]
    assert settings_of(after)["confidence exit, declining by distance"] != settings_of(before)["confidence exit, declining by distance"]


def test_settings_are_tried_from_the_most_cautious(monkeypatch):
    import src.evaluate as evaluate

    tried = {}
    real = evaluate.choose

    def spy(candidates, disagreements, n, epsilon, delta):
        candidates = list(candidates)
        tried.setdefault("patience" if isinstance(candidates[0], int) else "thresholds", candidates)
        return real(candidates, disagreements, n, epsilon, delta)

    monkeypatch.setattr(evaluate, "choose", spy)
    run(sets_for(exits=4, **LARGE), exits=(1, 2, 3, 4))
    assert tried["patience"] == [3, 2, 1]
    assert tried["thresholds"] == sorted(tried["thresholds"], reverse=True) and tried["thresholds"][0] > 0.999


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
    assert "oracle" not in single and single["systems"]["last exit, declining by confidence"]["test"]["layers_in_scope"] == 12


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
    last = report["systems"]["last exit, declining by confidence"]["test"]
    assert confidence["test"]["gflops_in_scope"] == last["gflops_in_scope"]  # only the last exit runs, so it costs no more


def test_declining_by_confidence_uses_the_calibrated_probabilities():
    # Raw, the in-scope request's top probability is 0.73, below the limit of 0.8; divided by a
    # temperature of 0.5 it becomes 0.88, above it. The out-of-scope request stays below either way.
    outputs = Outputs(np.array([[[1.0, 0.0]], [[0.1, 0.0]]]), np.zeros((2, 1)), np.array([0, OOS_LABEL]), np.full(2, 8))
    fitted = Fitted(np.array([0.5]), np.array([0.8]), np.array([1.0]))
    report = system(np.zeros(2, dtype=int), "confidence", "last", outputs, fitted.probabilities(outputs), fitted, np.array([12]))
    assert report["in_scope_declined"] == 0.0 and report["in_scope_accuracy"] == 1.0 and report["oos_recall"] == 1.0


def test_each_exits_scores_point_the_right_way():
    report = run(sets_for())
    for row in report["per_exit"]:
        assert row["auroc"]["distance"] > 0.9 and row["oos_recall"]["distance"] > 0.9  # out-of-scope requests lie far away
        assert row["auroc"]["confidence"] > 0.5 and row["ece_after"] <= row["ece_before"] + 0.02
        assert row["ece_before"] != row["ece_after"] and row["ece_equal_mass_before"] != row["ece_equal_mass_after"]  # before means unscaled
    accuracy = [row["accuracy"] for row in report["per_exit"]]
    assert accuracy == sorted(accuracy) and accuracy[0] < 0.9 < accuracy[-1]  # each exit's own answers, surer with depth
    assert all(t != 1.0 for t in report["fitted"]["temperatures"])


def test_the_declining_limits_keep_the_asked_share_of_the_fitting_half():
    outputs = synthetic(per_class=200, spread=0.5).in_scope  # unsaturated, so no ties sit at a limit
    fitted = fit(outputs, 0.95)
    assert all(t != 1.0 for t in fitted.temperatures)
    kept = (fitted.probabilities(outputs).max(axis=2) >= fitted.lowest_confidence).mean(axis=0)
    within = (outputs.distances <= fitted.largest_distance).mean(axis=0)
    assert np.all((0.95 <= kept) & (kept < 0.96)) and np.all((0.95 <= within) & (within < 0.96))


def test_only_in_scope_requests_count_towards_the_promise():
    right, wrong = [2.0, 0.0], [0.0, 2.0]
    logits = np.array([[right, right], [wrong, right]])  # the out-of-scope request's early answer differs from its last
    outputs = Outputs(logits, np.zeros((2, 2)), np.array([0, OOS_LABEL]), np.full(2, 8))
    fitted = Fitted(np.ones(2), np.zeros(2), np.ones(2))
    report = system(np.zeros(2, dtype=int), "distance", "confidence", outputs, fitted.probabilities(outputs), fitted, np.array([6, 12]))
    assert report["differs_from_last_exit"] == 0.0


def test_declines_are_split_between_early_exits_and_the_last():
    # Two exits, four in-scope requests and one out-of-scope. A and B stop early and are declined
    # there; the last exit would have kept A and answered it right, but would have got B wrong.
    # C reaches the last exit and is declined there. D stops early and is kept.
    right, wrong = [2.0, 0.0], [0.0, 2.0]
    logits = np.array([[right, right], [right, wrong], [right, right], [right, right], [right, right]])
    distances = np.array([[5.0, 0.5], [5.0, 0.5], [0.0, 5.0], [0.5, 0.5], [0.5, 0.5]])
    outputs = Outputs(logits, distances, np.array([0, 0, 0, 0, OOS_LABEL]), np.full(5, 8))
    fitted = Fitted(np.ones(2), np.zeros(2), np.ones(2))
    report = system(np.array([0, 0, 1, 0, 0]), "distance", "confidence", outputs, fitted.probabilities(outputs), fitted, np.array([6, 12]))
    assert report["in_scope_declined"] == 0.75
    assert report["in_scope_declined_early"] == 0.5 and report["in_scope_declined_at_last_exit"] == 0.25
    assert report["declined_early_but_kept_and_right_at_last_exit"] == 0.25


def test_the_oracle_stops_each_request_at_its_first_right_exit_and_never_right_ones_at_the_last():
    right, wrong = [2.0, 0.0], [0.0, 2.0]
    logits = np.array([[wrong, right, right], [right, right, right], [wrong, wrong, wrong]])
    outputs = Outputs(logits, np.zeros((3, 3)), np.zeros(3, dtype=int), np.full(3, 8))
    result = oracle(outputs, Fitted(np.ones(3), np.zeros(3), np.ones(3)), np.array([4, 8, 12]))
    assert result["answer_accuracy"] == pytest.approx(2 / 3)
    assert result["layers"] == pytest.approx((8 + 4 + 12) / 3)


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


def test_the_promise_table_names_the_rule_that_comes_closest_to_breaking_it():
    summary = {"two_stage": collect([run(sets_for(seed=s, **LARGE)) for s in range(2)])}
    lines = promise_table(summary)
    assert len(lines) == 2 + len(SETS) - 1  # header, rule line, one row per set of test requests
    shares = {name.split(" exit")[0]: system["test"]["differs_from_last_exit"]["max"] for name, system in summary["two_stage"]["systems"].items() if not name.startswith("last exit")}
    worst = max(shares, key=shares.get)
    assert lines[2].startswith(f"| Test requests | two_stage, {worst} rule |") and f"{shares[worst] * 100:.2f}%" in lines[2]


def test_numbers_are_rounded_to_significant_figures():
    assert rounded({"x": [0.123456789, 12345.6789]}, 4) == {"x": [0.1235, 12350.0]}
