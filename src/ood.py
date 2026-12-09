"""Scores for spotting requests the model was never trained on (out-of-scope requests).

The Mahalanobis distance (Lee and others, 2018) measures how far a request's vector lies from the
training requests of its nearest intent, allowing for how spread out and correlated the vectors'
dimensions are. Requests unlike anything in training tend to lie far from every intent.
"""

from dataclasses import dataclass

import numpy as np
import torch

from src import config


@dataclass(frozen=True)
class Gaussians:
    """One centre per intent and a shared spread for one exit's vectors. `whiten` turns the shared
    covariance into the identity, so the distance becomes a plain squared distance afterwards."""

    means: torch.Tensor  # (classes, hidden)
    whiten: torch.Tensor  # (hidden, hidden)


def fit_gaussians(vectors: torch.Tensor, labels: torch.Tensor, ridge: float = config.MAHALANOBIS_RIDGE) -> Gaussians:
    """Fit intent centres and a shared covariance to training vectors (rows, hidden).

    A tiny ridge keeps the covariance invertible, which layer-normalised vectors need: once
    rescaled, each vector's numbers sum to zero, so their covariance is singular. The ridge is scaled
    by each dimension's own variance, so that, like the distance itself, the result does not depend
    on any dimension's units."""
    x = vectors.double()
    classes = int(labels.max()) + 1
    means = torch.stack([x[labels == c].mean(dim=0) for c in range(classes)])
    centred = x - means[labels]
    covariance = centred.T @ centred / len(x)
    covariance += ridge * torch.diag(covariance.diagonal())
    whiten = torch.linalg.cholesky(torch.linalg.inv(covariance))  # precision = whiten @ whiten.T
    return Gaussians(means=means.float(), whiten=whiten.float())


def mahalanobis(vectors: torch.Tensor, gaussians: Gaussians) -> torch.Tensor:
    """The squared Mahalanobis distance from each vector (rows, hidden) to its nearest intent centre.

    Distances are computed from differences. Expanding them into norms and dot products would be
    faster, but loses enough precision to flip decisions near a threshold."""
    z = vectors.float() @ gaussians.whiten
    centres = gaussians.means @ gaussians.whiten
    return torch.cdist(z, centres, compute_mode="donot_use_mm_for_euclid_dist").square().min(dim=1).values


# The measures below compare scores for in-scope and out-of-scope requests. Every score is
# oriented so that a higher value means the request looks more in scope.


def energy(logits: np.ndarray) -> np.ndarray:
    """Minus the energy score of Weitang Liu and others (2020, https://arxiv.org/abs/2010.03759):
    the log of the summed exponentials of the logits."""
    top = logits.max(axis=-1)
    return top + np.log(np.exp(logits - top[..., None]).sum(axis=-1))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(1, len(values) + 1)
    _, groups, sizes = np.unique(values, return_inverse=True, return_counts=True)
    return (np.bincount(groups, weights=ranks) / sizes)[groups]


def auroc(in_scope: np.ndarray, out_of_scope: np.ndarray) -> float:
    """The area under the ROC curve: the chance that a random in-scope request scores higher than a
    random out-of-scope one, with ties counting half. 1 is perfect separation, 0.5 is guessing."""
    ranks = _average_ranks(np.concatenate([in_scope, out_of_scope]))
    n_in, n_out = len(in_scope), len(out_of_scope)
    return float((ranks[:n_in].sum() - n_in * (n_in + 1) / 2) / (n_in * n_out))


def aupr_out(in_scope: np.ndarray, out_of_scope: np.ndarray) -> float:
    """Average precision at finding out-of-scope requests, ranking them by how out of scope they look.
    It depends on the share of out-of-scope requests, here 1,000 in 5,500 on the test split."""
    scores = -np.concatenate([in_scope, out_of_scope])
    positive = np.concatenate([np.zeros(len(in_scope)), np.ones(len(out_of_scope))])
    order = np.argsort(-scores, kind="mergesort")
    scores, positive = scores[order], positive[order]
    last_of_tie = np.r_[np.diff(scores) != 0, True]
    true_positives = np.cumsum(positive)[last_of_tie]
    flagged = np.cumsum(np.ones_like(positive))[last_of_tie]
    precision = true_positives / flagged
    recall = true_positives / true_positives[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def keep_threshold(in_scope: np.ndarray, keep: float) -> float:
    """The highest score threshold that still accepts at least `keep` of the given in-scope requests."""
    ordered = np.sort(in_scope)
    return float(ordered[int(np.floor((1.0 - keep) * len(ordered)))])


def accepted_at(in_scope: np.ndarray, out_of_scope: np.ndarray, keep: float = 0.95) -> float:
    """The share of out-of-scope requests still accepted when the threshold keeps `keep` of in-scope
    ones: FPR95 for keep = 0.95, with in-scope requests as the positives."""
    return float((out_of_scope >= keep_threshold(in_scope, keep)).mean())
