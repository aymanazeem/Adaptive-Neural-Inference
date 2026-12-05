import numpy as np
import pytest

from src.calibration import brier, ece, ece_equal_mass, fit_temperature, nll, reliability, softmax


def labelled_at_temperature(temperature, rows=20_000, classes=10, seed=0):
    """Logits, and labels drawn from softmax(logits / temperature): a model whose best temperature is known."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 3, (rows, classes))
    probs = softmax(logits, temperature)
    labels = np.array([rng.choice(classes, p=p) for p in probs])
    return logits, labels


def test_the_fitted_temperature_recovers_the_true_one():
    for true in (0.5, 2.0):
        logits, labels = labelled_at_temperature(true)
        assert fit_temperature(logits, labels) == pytest.approx(true, rel=0.05)


def test_the_fitted_temperature_minimises_the_negative_log_likelihood():
    logits, labels = labelled_at_temperature(1.7, rows=3_000)
    best = fit_temperature(logits, labels)
    for other in (best * 0.9, best * 1.1):
        assert nll(softmax(logits, best), labels) < nll(softmax(logits, other), labels)


def test_temperature_never_changes_the_winning_intent():
    logits = np.random.default_rng(2).normal(size=(50, 6))
    assert (softmax(logits, 3.0).argmax(1) == logits.argmax(1)).all()


def test_a_calibrated_model_has_almost_no_calibration_error():
    rng = np.random.default_rng(3)
    confidence = rng.uniform(0.3, 1.0, 50_000)
    right = rng.uniform(size=50_000) < confidence
    assert ece(confidence, right) < 0.01 and ece_equal_mass(confidence, right) < 0.01


def test_an_overconfident_model_shows_its_gap():
    confidence = np.full(1_000, 0.9)
    right = np.arange(1_000) < 600
    assert ece(confidence, right) == pytest.approx(0.3)
    assert ece_equal_mass(confidence, right) == pytest.approx(0.3, abs=0.05)


def test_reliability_bins_hold_every_answer_once():
    confidence = np.array([0.0, 0.05, 0.5, 0.95, 1.0])
    rows = reliability(confidence, np.ones(5, dtype=bool), bins=10)
    assert sum(row["count"] for row in rows) == 5
    assert rows[0]["count"] == 2 and rows[-1]["count"] == 2


def test_proper_scores_reward_putting_probability_on_the_right_intent():
    labels = np.array([0, 1])
    sure, unsure = np.array([[1.0, 0.0], [0.0, 1.0]]), np.full((2, 2), 0.5)
    assert brier(sure, labels) == 0.0 and brier(unsure, labels) == pytest.approx(0.5)
    assert nll(sure, labels) < nll(unsure, labels)
