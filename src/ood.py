"""Scores for spotting requests the model was never trained on (out-of-scope requests).

The Mahalanobis distance (Lee and others, 2018) measures how far a request's vector lies from the
training requests of its nearest intent, allowing for how spread out and correlated the vectors'
dimensions are. Requests unlike anything in training tend to lie far from every intent.
"""

from dataclasses import dataclass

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
