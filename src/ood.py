"""Scores for spotting requests the model was never trained on (out-of-scope requests).

The Mahalanobis distance (Lee and others, 2018) measures how far a request's vector lies from the
training requests of its nearest intent, allowing for how spread out and correlated the vectors'
dimensions are. Requests unlike anything in training tend to lie far from every intent.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Gaussians:
    """One centre per intent and a shared spread for one exit's vectors. `whiten` turns the shared
    covariance into the identity, so the distance becomes a plain squared distance afterwards."""

    means: torch.Tensor  # (classes, hidden)
    whiten: torch.Tensor  # (hidden, hidden)


def fit_gaussians(vectors: torch.Tensor, labels: torch.Tensor, ridge: float = 1e-6) -> Gaussians:
    """Fit intent centres and a shared covariance to training vectors (rows, hidden).

    A tiny ridge keeps the covariance invertible. It is scaled by each dimension's own variance, so
    that, like the distance itself, the result does not depend on the units of any dimension."""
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

    Distances are summed from differences, not expanded into products of norms, which is faster
    but loses precision; the online exit rule computes them the same way, so both agree."""
    z = vectors.float() @ gaussians.whiten
    centres = gaussians.means @ gaussians.whiten
    return torch.cdist(z, centres, compute_mode="donot_use_mm_for_euclid_dist").square().min(dim=1).values
