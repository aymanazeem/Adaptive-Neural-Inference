import torch

from src.ood import fit_gaussians, mahalanobis


def clusters(seed=0, per_class=200, hidden=6):
    generator = torch.Generator().manual_seed(seed)
    centres = torch.randn(3, hidden, generator=generator) * 4
    labels = torch.arange(3).repeat_interleave(per_class)
    mixing = torch.randn(hidden, hidden, generator=generator)  # correlated, unevenly spread dimensions
    vectors = centres[labels] + torch.randn(len(labels), hidden, generator=generator) @ mixing
    return vectors, labels


def test_the_distance_is_the_textbook_formula():
    vectors, labels = clusters()
    gaussians = fit_gaussians(vectors, labels, ridge=0.0)
    x = vectors.double()
    means = torch.stack([x[labels == c].mean(0) for c in range(3)])
    covariance = sum((x[labels == c] - means[c]).T @ (x[labels == c] - means[c]) for c in range(3)) / len(x)
    precision = torch.linalg.inv(covariance)
    queries = torch.randn(5, 6, dtype=torch.float64)
    expected = torch.stack([torch.einsum("nd,de,ne->n", queries - m, precision, queries - m) for m in means]).min(0).values
    torch.testing.assert_close(mahalanobis(queries.float(), gaussians).double(), expected, rtol=1e-4, atol=1e-4)


def test_rescaling_a_dimension_does_not_change_the_distance():
    vectors, labels = clusters()
    queries = torch.randn(10, 6)
    scale = torch.tensor([1.0, 100.0, 0.01, 1.0, 5.0, 1.0])
    plain = mahalanobis(queries, fit_gaussians(vectors, labels))
    scaled = mahalanobis(queries * scale, fit_gaussians(vectors * scale, labels))
    torch.testing.assert_close(plain, scaled, rtol=1e-3, atol=1e-3)


def test_layer_normalised_vectors_need_the_ridge_and_get_sensible_distances():
    vectors, labels = clusters(hidden=8)
    normalised = torch.nn.functional.layer_norm(vectors, (8,))  # every row now sums to zero
    covariance = torch.cov(normalised.double().T)
    assert torch.linalg.eigvalsh(covariance)[0] < 1e-10  # singular without a ridge
    gaussians = fit_gaussians(normalised, labels)
    typical = mahalanobis(normalised, gaussians)
    elsewhere = torch.randn(20, 8, generator=torch.Generator().manual_seed(1))
    far = mahalanobis(torch.nn.functional.layer_norm(elsewhere, (8,)), gaussians)
    assert mahalanobis(gaussians.means, gaussians).max() < 1e-3
    assert torch.isfinite(far).all() and far.median() > 3 * typical.median()


def test_requests_far_from_every_intent_score_higher():
    vectors, labels = clusters()
    gaussians = fit_gaussians(vectors, labels)
    near = mahalanobis(gaussians.means + 0.01, gaussians)
    far = mahalanobis(gaussians.means.mean(0, keepdim=True) + 50.0, gaussians)
    assert near.max() < far.min()
