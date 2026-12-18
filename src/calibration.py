"""Is the model's confidence honest? Measuring and fixing calibration.

A model is well calibrated when its confidence matches its accuracy: of all
predictions made with about 80% confidence, about 80% should be right. The
app shows a confidence number, so it should mean what it says.

ece (expected calibration error)
    Sort predictions into confidence bins (e.g. 0.80-0.87), compare average
    confidence with actual accuracy in each bin, and average the gaps weighted
    by bin size. 0 = perfectly honest; 0.10 = off by 10 points on average.

temperature scaling
    Divide the logits (raw class scores) by one number T before the softmax.
    T > 1 flattens overconfident probabilities, T < 1 sharpens timid ones.
    The predicted class never changes, because dividing every score by the
    same T keeps their order. T is chosen on validation (lowest negative
    log-likelihood) and checked on test.
"""

from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=float) / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            total += in_bin.mean() * abs(conf[in_bin].mean() - correct[in_bin].mean())
    return float(total)


def nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = probs[np.arange(len(y)), np.asarray(y)]
    return float(-np.log(np.clip(p, 1e-12, 1)).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray, low: float = 0.5, high: float = 5.0,
                    points: int = 200) -> float:
    """Temperature with the lowest negative log-likelihood (log-spaced grid search)."""
    grid = np.exp(np.linspace(np.log(low), np.log(high), int(points)))
    losses = [nll(softmax(logits, t), y) for t in grid]
    return float(grid[int(np.argmin(losses))])


def reliability(probs: np.ndarray, y: np.ndarray, bins: int = 10):
    """Per confidence bin: (mean confidence, accuracy, count), for a reliability diagram."""
    conf = probs.max(axis=1)
    correct = probs.argmax(axis=1) == np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)
        if in_bin.any():
            rows.append((float(conf[in_bin].mean()), float(correct[in_bin].mean()), int(in_bin.sum())))
    return rows


def logits_from_probs(probs: np.ndarray) -> np.ndarray:
    """Log-probabilities work as logits for temperature scaling of saved probabilities."""
    return np.log(np.clip(np.asarray(probs, dtype=float), 1e-12, 1))


def low_confidence_threshold(probs: np.ndarray, y: np.ndarray, min_accuracy: float = 0.5,
                             grid=None, min_count: int = 30) -> float:
    """The app's "low confidence" cut-off, tuned on validation.

    Returns the largest t such that predictions with confidence below t were right
    less than min_accuracy of the time (and there are at least min_count of them).
    Read it as: "below t, this model was right less than half the time" (min_accuracy = 0.5).
    Keep min_accuracy well under the model's overall accuracy: at 0.6, a model that is ~62% accurate
    overall gets a threshold near 0.95 and flags almost every prediction.
    """
    grid = np.round(np.arange(0.40, 0.951, 0.05), 2) if grid is None else grid
    conf, correct = probs.max(1), probs.argmax(1) == y
    best = float(grid[0])
    for t in grid:
        below = conf < t
        if below.sum() >= min_count and correct[below].mean() < min_accuracy:
            best = float(t)
    return best
