import numpy as np
import pytest
import torch

from src import benchmark
from src.benchmark import Responder, machine, power_source, rotated, sample, summary, time_one_at_a_time
from src.calibration import softmax
from src.data import OOS_LABEL
from src.evaluate import Fitted, Outputs, declined_at, rule_exits
from src.exits import ConfidenceStop, Decline
from src.model import MultiExitModel, batched_forward
from src.ood import fit_gaussians, mahalanobis
from src.tokens import pad
from tests.helpers import TINY


def test_the_sample_keeps_the_test_splits_mix_and_is_the_same_every_time():
    labels = [OOS_LABEL] * 200 + list(range(5)) * 180  # 1,100 requests, 200 of them out of scope
    chosen = sample(labels, 110, seed=0)
    assert len(chosen) == len(set(chosen)) == 110
    assert sum(labels[i] == OOS_LABEL for i in chosen) == 20
    assert chosen == sample(labels, 110, seed=0) and chosen != sample(labels, 110, seed=1)


def test_each_system_takes_every_place_in_turn():
    orders = [rotated(["a", "b", "c"], r) for r in range(3)]
    assert all(sorted(order) == ["a", "b", "c"] for order in orders)
    assert [order.index("a") for order in orders] == [0, 2, 1]


def test_the_latency_summary_is_in_milliseconds():
    stats = summary([0.001, 0.002, 0.003, 0.004])
    assert stats["mean_ms"] == pytest.approx(2.5) and stats["median_ms"] == pytest.approx(2.5) and stats["p99_ms"] < 4.0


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
    details = machine()
    assert details["chip"] is None and details["python"] and details["torch"] == torch.__version__
    assert power_source() is None and benchmark.conditions()["cpu_idle_percent"] is None


def test_idle_time_is_read_from_tops_last_sample(monkeypatch):
    sampled = "Load Avg: 7.0\nCPU usage: 50.0% user, 10.0% sys, 40.0% idle\nLoad Avg: 7.0\nCPU usage: 14.2% user, 6.7% sys, 79.1% idle\n"
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *args, **kwargs: type("Done", (), {"stdout": sampled})())
    assert benchmark.cpu_idle() == 79.1


@pytest.fixture
def tiny():
    """A small multi-exit model, its outputs on 40 requests as the evaluation would see them, and
    settings fitted to them, so that some requests stop at each exit and some are declined."""
    torch.manual_seed(0)
    model = MultiExitModel(TINY, 5, (1, 2, 3)).eval()
    generator = torch.Generator().manual_seed(1)
    rows = [[2, *torch.randint(5, TINY.vocab_size, (n,), generator=generator).tolist(), 3] for n in (3, 5, 8, 4, 6, 7, 2, 9) * 5]
    logits, cls = batched_forward(model, rows, torch.device("cpu"))
    labels = torch.arange(len(rows)) % 5
    gaussians = [fit_gaussians(cls[:, e], labels) for e in range(3)]
    distances = torch.stack([mahalanobis(cls[:, e], g) for e, g in enumerate(gaussians)], dim=1)
    outputs = Outputs(logits.double().numpy(), distances.double().numpy(), labels.numpy(), np.array([len(r) for r in rows]))
    temperatures = np.array([0.02, 0.03, 0.05])  # a random network's scores are nearly flat, so sharpen them
    confidence = softmax(outputs.logits, temperatures[None, :, None]).max(axis=2)
    fitted = Fitted(temperatures, np.quantile(confidence, 0.2, axis=0), np.quantile(outputs.distances, 0.8, axis=0))
    threshold = float(np.quantile(confidence[:, 0], 0.5))
    means, whiten = torch.stack([g.means for g in gaussians]), torch.stack([g.whiten for g in gaussians])
    return model, rows, outputs, fitted, threshold, means, whiten


@pytest.mark.parametrize("rule, decline_by", [("last", "distance"), ("last", "confidence"), ("confidence", "distance"), ("confidence", "confidence"), ("gated", "distance")])
def test_the_timed_decisions_are_the_evaluations(tiny, rule, decline_by):
    model, rows, outputs, fitted, threshold, means, whiten = tiny
    as_tensor = {key: torch.tensor(value, dtype=torch.float32) for key, value in vars(fitted).items()}
    decline = Decline(decline_by, as_tensor["temperatures"], as_tensor["lowest_confidence"], as_tensor["largest_distance"], means, whiten)
    gated = rule == "gated"
    stop = None if rule == "last" else ConfidenceStop(as_tensor["temperatures"], threshold, means if gated else None, whiten if gated else None, as_tensor["largest_distance"] if gated else None)
    system = Responder(model, rule, stop, decline)

    probs = fitted.probabilities(outputs)
    index = rule_exits(rule, threshold, probs, outputs.distances, fitted)
    declined = declined_at(decline_by, index, outputs, probs, fitted)
    expected = [(int(probs[i, e].argmax()), bool(d), int(model.exit_layers[e])) for i, (e, d) in enumerate(zip(index, declined))]

    assert [system.respond(torch.tensor([row])) for row in rows] == expected
    intents, batch_declined, layers = system.respond_batch(*pad(rows))
    assert list(zip(intents.tolist(), batch_declined.tolist(), layers.tolist())) == expected
    if rule != "last":
        assert len(set(index.tolist())) > 1  # some requests stop early and some run on
    if rule != "gated":  # the gated rule never declines early, and here declines none at the last exit
        assert 0 < declined.mean() < 1
