import numpy as np
import pytest

from src.ood import accepted_at, aupr_out, auroc, energy, keep_threshold


def pairwise_auroc(inside, outside):
    wins = sum((a > b) + 0.5 * (a == b) for a in inside for b in outside)
    return wins / (len(inside) * len(outside))


def test_auroc_is_the_chance_an_in_scope_request_scores_higher():
    rng = np.random.default_rng(0)
    inside, outside = rng.normal(1, 1, 60).round(1), rng.normal(0, 1, 40).round(1)  # rounding forces ties
    assert auroc(inside, outside) == pytest.approx(pairwise_auroc(inside, outside))
    assert auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert auroc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 0.0
    assert auroc(np.ones(5), np.ones(7)) == 0.5


def test_average_precision_matches_its_definition():
    rng = np.random.default_rng(1)
    inside, outside = rng.normal(1, 1, 50), rng.normal(0, 1, 30)
    scores = -np.concatenate([inside, outside])
    positive = np.r_[np.zeros(50), np.ones(30)]
    order = np.argsort(-scores)
    hits = np.cumsum(positive[order])
    expected = np.mean([hits[k] / (k + 1) for k in range(len(order)) if positive[order][k]])
    assert aupr_out(inside, outside) == pytest.approx(expected)
    assert aupr_out(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0


def test_the_threshold_keeps_the_asked_share_of_in_scope_requests():
    inside = np.arange(100.0)
    assert keep_threshold(inside, 0.95) == 5.0
    assert (inside >= keep_threshold(inside, 0.95)).mean() == 0.95
    assert accepted_at(inside, np.array([4.0, 5.0, 6.0]), keep=0.95) == pytest.approx(2 / 3)


def test_energy_is_a_stable_log_sum_of_exponentials():
    logits = np.array([[1000.0, 1000.0], [0.0, np.log(3.0)]])
    np.testing.assert_allclose(energy(logits), [1000.0 + np.log(2.0), np.log(4.0)])
