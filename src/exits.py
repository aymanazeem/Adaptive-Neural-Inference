"""Exit rules: where each request stops, and how the threshold is chosen on validation data.

An exit rule looks at an exit's answer and decides whether to stop there or run more layers:

- confidence: stop once the calibrated probability of the top intent reaches a threshold;
- patience (Zhou and others, 2020): stop once the top intent has stayed the same for several exits;
- gated confidence: as confidence, but only where the request also looks like the training data,
  by the Mahalanobis distance, so that unfamiliar requests are not waved through by an early exit.

The rules work on saved outputs, with one row per request and one column per exit. The same
decisions drive the real early exit in the timing benchmark, through `ConfidenceStop`.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch


def first_accepted(accept: np.ndarray) -> np.ndarray:
    """The first exit, per row, whose answer is accepted. The last exit always accepts."""
    accept = accept.copy()
    accept[:, -1] = True
    return accept.argmax(axis=1)


def confidence_exits(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Exit indices for calibrated probabilities of shape (rows, exits, classes)."""
    return first_accepted(probs.max(axis=2) >= threshold)


def gated_exits(probs: np.ndarray, distances: np.ndarray, threshold: float, gates: np.ndarray) -> np.ndarray:
    """As `confidence_exits`, but an exit is allowed only where the distance is within that exit's gate."""
    return first_accepted((probs.max(axis=2) >= threshold) & (distances <= gates))


def patience_exits(predictions: np.ndarray, patience: int) -> np.ndarray:
    """Exit at the first exit whose top intent matches the previous `patience` exits' top intents."""
    rows, exits = predictions.shape
    streak = np.zeros((rows, exits), dtype=int)
    for e in range(1, exits):
        streak[:, e] = np.where(predictions[:, e] == predictions[:, e - 1], streak[:, e - 1] + 1, 0)
    return first_accepted(streak >= patience)


def pick(values: np.ndarray, exits: np.ndarray) -> np.ndarray:
    """Each row's value at its exit, from an array of shape (rows, exits, ...)."""
    return values[np.arange(len(exits)), exits]


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), summed in log space so large n stays exact."""
    if k >= n:
        return 1.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k + 1)]
    top = max(logs)
    return min(1.0, math.exp(top) * sum(math.exp(v - top) for v in logs))


def choose(candidates, disagreements, n: int, epsilon: float, delta: float):
    """The most aggressive candidate whose rate of answers that differ from the full model's is
    shown to be at most `epsilon`, with confidence 1 - `delta`.

    `candidates` run from the most cautious to the most aggressive, and `disagreements(c)` counts
    validation requests where candidate c's answer differs from the last exit's. Each candidate is
    tested in turn, and the search stops at the first one that fails: fixed-sequence testing, as in
    Learn then Test (Angelopoulos and others, 2021). Because the order is fixed in advance, the
    chance that the chosen candidate's true rate exceeds `epsilon` is at most `delta`, without any
    correction for the number of candidates tried. Returns None if even the first candidate fails."""
    chosen = None
    for candidate in candidates:
        if binomial_cdf(disagreements(candidate), n, epsilon) > delta:
            break
        chosen = candidate
    return chosen


def nearest_distance(centres: torch.Tensor, whiten: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
    """Each row's squared Mahalanobis distance to the nearest intent, given the whitened centres
    (classes, hidden) and whitening matrix of one exit, summed from differences as in `ood`."""
    return ((centres[None] - (cls @ whiten)[:, None]) ** 2).sum(dim=-1).min(dim=-1).values


@dataclass
class ConfidenceStop:
    """The confidence rule, optionally gated, for a model running one layer at a time.

    It sees one exit at a time, as `MultiExitModel.run_until` asks, and makes the same decision
    as `confidence_exits` or `gated_exits` would on that exit's saved outputs. `batch` makes it
    for every request of a batch at once."""

    temperatures: torch.Tensor  # (exits,)
    threshold: float
    means: torch.Tensor | None = None  # (exits, classes, hidden), for the gate
    whiten: torch.Tensor | None = None  # (exits, hidden, hidden)
    gates: torch.Tensor | None = None  # (exits,)

    def __post_init__(self):
        # Whitening the centres once keeps each gate check to one small matrix product.
        self.centres = None if self.gates is None else self.means @ self.whiten

    def __call__(self, position: int, logits: torch.Tensor, cls: torch.Tensor) -> bool:
        return bool(self.batch(position, logits, cls)[0])

    def batch(self, position: int, logits: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        confident = torch.softmax(logits / self.temperatures[position], dim=-1).max(dim=-1).values >= self.threshold
        if self.gates is None:
            return confident
        return confident & (nearest_distance(self.centres[position], self.whiten[position], cls) <= self.gates[position])


@dataclass
class Decline:
    """Whether the exit that answered declines requests as out of scope, by their calibrated
    confidence or their Mahalanobis distance there, with the limits fitted on validation data: the
    same decision the evaluation's `declined_at` makes on saved outputs, one exit at a time."""

    by: str  # "confidence" or "distance"
    temperatures: torch.Tensor  # (exits,)
    lowest_confidence: torch.Tensor  # (exits,)
    largest_distance: torch.Tensor  # (exits,)
    means: torch.Tensor  # (exits, classes, hidden)
    whiten: torch.Tensor  # (exits, hidden, hidden)

    def __post_init__(self):
        self.centres = self.means @ self.whiten

    def __call__(self, position: int, logits: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
        if self.by == "confidence":
            return torch.softmax(logits / self.temperatures[position], dim=-1).max(dim=-1).values < self.lowest_confidence[position]
        return nearest_distance(self.centres[position], self.whiten[position], cls) > self.largest_distance[position]
