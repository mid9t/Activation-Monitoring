"""Pick the multilingual cosine cut that matches the English model at 0.9."""

from __future__ import annotations

import numpy as np


def best_threshold(english_scores, multilingual_scores, cut: float = 0.9) -> tuple[float, float]:
    """Return `(threshold, agreement)` on the binary decision `english >= cut`.

    Agreement is the share of pairs where the multilingual score is on the same
    side of the threshold as the English score is of `cut`. Ties keep the
    threshold whose positive rate is closer to the English positive rate.
    """
    english = np.asarray(english_scores, dtype=np.float64)
    multi = np.asarray(multilingual_scores, dtype=np.float64)
    if english.shape != multi.shape or english.ndim != 1 or len(english) == 0:
        raise ValueError("calibration needs one multilingual score per English score")
    labels = english >= float(cut)
    target_rate = float(labels.mean())
    best_key = None
    best_threshold = 0.9
    best_agreement = 0.0
    for step in range(500, 1000):
        threshold = step / 1000
        predicted = multi >= threshold
        agreement = float(np.mean(predicted == labels))
        rate_gap = abs(float(predicted.mean()) - target_rate)
        key = (agreement, -rate_gap)
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = threshold
            best_agreement = agreement
    return best_threshold, best_agreement


def top_english_pairs(cosine: np.ndarray, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    """The `n_pairs` unordered pairs with the highest English cosine.

    `cosine` is square. The diagonal is ignored.
    """
    scores = np.asarray(cosine, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("cosine must be a square matrix")
    n = scores.shape[0]
    iu = np.triu_indices(n, k=1)
    values = scores[iu]
    take = min(int(n_pairs), len(values))
    if take == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)
    chosen = np.argpartition(values, -take)[-take:]
    order = np.argsort(values[chosen])[::-1]
    chosen = chosen[order]
    return chosen, values[chosen]
