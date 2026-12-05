import math

import numpy as np
import pytest
import torch

from src.calibration import softmax
from src.exits import ConfidenceStop, binomial_cdf, choose, confidence_exits, first_accepted, gated_exits, patience_exits
from src.model import MultiExitModel
from src.ood import fit_gaussians, mahalanobis
from tests.helpers import TINY


def test_each_row_answers_at_its_first_accepted_exit_or_the_last():
    accept = np.array([[False, True, True], [False, False, False], [True, False, False]])
    assert first_accepted(accept).tolist() == [1, 2, 0]


def test_the_confidence_rule_stops_once_the_top_probability_reaches_the_threshold():
    probs = np.array([[[0.6, 0.4], [0.9, 0.1], [0.99, 0.01]], [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]]])
    assert confidence_exits(probs, 0.9).tolist() == [1, 2]
    assert confidence_exits(probs, 0.95).tolist() == [2, 2]


def test_the_gate_holds_back_a_confident_answer_from_an_unusual_request():
    probs = np.array([[[0.99, 0.01], [0.99, 0.01], [0.99, 0.01]]] * 2)
    distances = np.array([[5.0, 50.0, 50.0], [50.0, 50.0, 1.0]])
    gates = np.array([10.0, 10.0, 10.0])
    assert gated_exits(probs, distances, 0.9, gates).tolist() == [0, 2]


def test_patience_waits_for_the_top_intent_to_stay_the_same():
    predictions = np.array([[1, 1, 1, 1], [1, 2, 2, 2], [1, 2, 3, 3], [1, 2, 1, 2]])
    assert patience_exits(predictions, 1).tolist() == [1, 2, 3, 3]
    assert patience_exits(predictions, 2).tolist() == [2, 3, 3, 3]


def test_the_binomial_tail_matches_a_direct_sum():
    for k, n, p in ((0, 10, 0.3), (3, 10, 0.3), (9, 10, 0.3), (5, 1500, 0.01)):
        direct = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
        assert binomial_cdf(k, n, p) == pytest.approx(direct, rel=1e-9)
    assert binomial_cdf(10, 10, 0.3) == 1.0


def test_the_search_stops_at_the_first_candidate_that_fails():
    counts = {"a": 0, "b": 5, "c": 40, "d": 0}
    assert choose("abcd", counts.get, 1500, 0.01, 0.05) == "b"
    assert choose("cd", counts.get, 1500, 0.01, 0.05) is None


def test_the_chosen_rate_rarely_exceeds_the_promise():
    """Fixed-sequence testing promises that the chosen candidate's true rate exceeds epsilon at most
    a delta share of the time over the draw of the certifying data. Simulate many draws to check."""
    rng = np.random.default_rng(0)
    # The third candidate's true rate sits just above the promise, where the test is hardest pressed.
    true_rates = [0.001, 0.002, 0.0101, 0.03]
    broken, draws = 0, 2_000
    for _ in range(draws):
        observed = {i: rng.binomial(1500, rate) for i, rate in enumerate(true_rates)}
        chosen = choose(range(len(true_rates)), observed.get, 1500, 0.01, 0.05)
        broken += chosen is not None and true_rates[chosen] > 0.01
    assert 0.01 < broken / draws <= 0.05  # close to the limit, so a weaker test would fail it


@pytest.mark.parametrize("gated", [False, True])
def test_the_online_rule_makes_the_same_decisions_as_the_offline_one(gated):
    torch.manual_seed(0)
    model = MultiExitModel(TINY, 5, (1, 2, 3)).eval()
    ids = torch.randint(5, TINY.vocab_size, (40, 6))
    with torch.no_grad():
        logits, cls = model(ids)
    temperatures = torch.tensor([0.5, 0.7, 1.0])
    probs = softmax(logits.double().numpy(), temperatures.double().numpy()[None, :, None])
    threshold = float(np.quantile(probs.max(axis=2)[:, 0], 0.5))
    fitted = [fit_gaussians(cls[:, e], torch.arange(40) % 5) for e in range(3)]
    distances = torch.stack([mahalanobis(cls[:, e], g) for e, g in enumerate(fitted)], dim=1)
    gates = distances.quantile(0.5, dim=0)
    if gated:
        expected = gated_exits(probs, distances.double().numpy(), threshold, gates.double().numpy())
        stop = ConfidenceStop(temperatures, threshold, torch.stack([g.means for g in fitted]), torch.stack([g.whiten for g in fitted]), gates)
    else:
        expected = confidence_exits(probs, threshold)
        stop = ConfidenceStop(temperatures, threshold)
    for row in range(40):
        answer, depth = model.run_until(ids[row : row + 1], stop)
        assert depth == model.exit_layers[expected[row]], row
        torch.testing.assert_close(answer[0], logits[row, expected[row]], atol=1e-5, rtol=1e-4)
    assert len(set(expected.tolist())) > 1  # the case exercises more than one exit
