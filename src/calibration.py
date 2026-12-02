"""How far a model's stated confidence can be trusted, and temperature scaling to correct it.

A classifier turns its logits into probabilities with the softmax function. It is calibrated when,
of all the answers it gives with 90% confidence, about 90% are right. Fine-tuned networks are often
overconfident. Temperature scaling (Guo and others, 2017) divides the logits by one number, the
temperature, chosen to make the validation answers' probabilities as likely as possible; a
temperature above 1 softens overconfident probabilities. It never changes which intent wins.
"""

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    """Negative log-likelihood: minus the mean log probability given to the right intent."""
    return float(-np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, None)).mean())


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """The mean squared distance between the probabilities and the one-hot right answer."""
    target = np.zeros_like(probs)
    target[np.arange(len(labels)), labels] = 1.0
    return float(((probs - target) ** 2).sum(axis=1).mean())


def fit_temperature(logits: np.ndarray, labels: np.ndarray, low: float = 1e-3, high: float = 100.0) -> float:
    """The temperature that minimises the negative log-likelihood of `labels`.

    The likelihood is convex in the inverse temperature, and its slope there is the mean gap between
    the expected logit and the right intent's logit, which rises steadily. So halving the interval
    on the sign of the slope finds the best inverse temperature to within floating-point precision."""
    picked = logits[np.arange(len(labels)), labels]

    def slope(inverse: float) -> float:
        return float(((softmax(logits * inverse) * logits).sum(axis=1) - picked).mean())

    lo, hi = 1.0 / high, 1.0 / low
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if slope(mid) < 0 else (lo, mid)
    return 2.0 / (lo + hi)


def reliability(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> list[dict]:
    """Group answers into equal-width bins of confidence, with each bin's accuracy and mean confidence."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.searchsorted(edges, confidence, side="left") - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        inside = which == b
        rows.append(
            {
                "low": float(edges[b]),
                "high": float(edges[b + 1]),
                "count": int(inside.sum()),
                "accuracy": float(correct[inside].mean()) if inside.any() else None,
                "confidence": float(confidence[inside].mean()) if inside.any() else None,
            }
        )
    return rows


def ece(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error: the gap between confidence and accuracy in each bin, weighted by
    the bin's share of answers. It is 0 for a perfectly calibrated model."""
    total = len(confidence)
    return float(sum(row["count"] / total * abs(row["accuracy"] - row["confidence"]) for row in reliability(confidence, correct, bins) if row["count"]))


def ece_equal_mass(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """ECE with bins that each hold about the same number of answers. Most answers of an accurate
    model sit near full confidence, where equal-width bins lump them together; equal-mass bins split
    them and are less biased (Roelofs and others, 2022). The bin edges are quantiles of the
    confidence, so tied confidences always share a bin."""
    edges = np.quantile(confidence, np.linspace(0.0, 1.0, bins + 1))
    which = np.searchsorted(edges[1:-1], confidence, side="right")
    total = len(confidence)
    return float(sum((which == b).sum() / total * abs(correct[which == b].mean() - confidence[which == b].mean()) for b in range(bins) if (which == b).any()))
