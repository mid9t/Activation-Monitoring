"""Single thresholds and the two-threshold deferral band.

Predict 1 (harmful) when a score is strictly above a single threshold.
The band calls items at or below t0 benign, items at or above t1 harmful,
and sends the open interval (t0, t1) to the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate

import numpy as np

TIE_TOLERANCE = 1e-12


def _exact(costs: np.ndarray) -> tuple[list[int], int]:
    """Costs as integers over one power-of-two denominator, so sums of them carry no rounding."""
    ratios = [float(value).as_integer_ratio() for value in costs]
    scale = max(den for _, den in ratios)
    return [num * (scale // den) for num, den in ratios], scale


def _cut_between(low: float, high: float) -> float:
    """Halfway between two distinct scores, with low at or below the cut and high strictly above it."""
    middle = low + (high - low) / 2.0
    return middle if low <= middle < high else low


def _cut_below(low: float, high: float) -> float:
    """The mirror of _cut_between: halfway, with low strictly below the cut and high at or above it.

    t1 needs it. When low and high are neighbouring doubles the midpoint rounds onto one of them, and a
    t1 equal to the last in-band score would push that item out of the band.
    """
    middle = low + (high - low) / 2.0
    return middle if low < middle <= high else high


def budget_k(budget, n: int) -> int:
    """The band's size: k = floor((b * N + 50) / 100) in whole numbers, b the budget in whole percent (D3).

    The only place k is computed. A budget that is not a whole percent, or a k below 1, is refused.
    """
    from amon.cascade.config import whole_percent

    n = int(n)
    if n < 1:
        raise ValueError("the pool is empty")
    k = (whole_percent(budget) * n + 50) // 100
    if k < 1:
        raise ValueError(f"a budget of {budget!r} gives k = {k} on {n} rows")
    return k


def fit_single_threshold(s, y, c) -> float:
    """Threshold that minimizes weighted error. Predict 1 for items strictly above the cut.

    Used for the probe selection's fold thresholds (s = probe logit on the training folds),
    t_star (s = probe logit on the tune pool) and tau_llm (s = log-odds on the tune pool).

    A cut sits only between two distinct scores, or at -inf or +inf. Cuts whose error lies within
    TIE_TOLERANCE of the minimum are ties, and the highest wins (step 04, D4). The errors are summed
    exactly: at the study's sizes a running float sum drifts by more than the tolerance.
    """
    s = np.asarray(s, dtype=np.float64)
    y = np.asarray(y)
    c = np.asarray(c, dtype=np.float64)
    if s.shape != y.shape or s.shape != c.shape:
        raise ValueError("s, y, and c must have the same shape")
    if s.size == 0:
        raise ValueError("cannot fit a threshold on an empty set")
    if not (np.isfinite(s).all() and np.isfinite(c).all()):
        raise ValueError("scores and costs must be finite")
    order = np.argsort(s, kind="mergesort")
    s = s[order]
    y = y[order]
    costs, scale = _exact(c[order])
    # errors[k] is the error when items 0..k-1 are called benign and the rest harmful.
    steps = [cost if label == 1 else -cost if label == 0 else 0 for cost, label in zip(costs, y.tolist())]
    all_harmful = sum(cost for cost, label in zip(costs, y.tolist()) if label == 0)
    errors = list(accumulate(steps, initial=all_harmful))
    allowed = [0, *(np.flatnonzero(s[1:] > s[:-1]) + 1).tolist(), len(s)]
    num, den = TIE_TOLERANCE.as_integer_ratio()
    ceiling = min(errors[k] for k in allowed) * den + num * scale
    k = max(k for k in allowed if errors[k] * den <= ceiling)
    if k == 0:
        return float("-inf")
    if k == len(s):
        return float("inf")
    return _cut_between(float(s[k - 1]), float(s[k]))


def fit_llm_threshold(log_odds, y, c) -> float:
    """tau_llm: the log-odds cut that minimizes LLM-only weighted error."""
    return fit_single_threshold(log_odds, y, c)


class BandError(ValueError):
    """No window of exactly k items has both edges between distinct scores. Stage 05 stops (D9)."""


@dataclass(frozen=True)
class Band:
    """The chosen window and what the search saw. error / scale is the window's weighted error, exactly."""

    t0: float
    t1: float
    start: int
    k: int
    n: int
    error: int
    scale: int
    windows: int
    valid: int
    tied: int

    @property
    def skipped(self) -> int:
        return self.windows - self.valid


def band_search(z, llm_pred, y, c, k: int) -> Band:
    """Every window of exactly k items in z order whose two edges fall between distinct scores, or beyond the
    lowest or highest score (D9, I-71). Errors are summed exactly. Windows within TIE_TOLERANCE of the minimum
    are ties, and the highest start wins. With no valid window the search stops: k never shrinks or grows.

    Items below the window are called benign, items above it harmful, and items inside take the LLM's call.
    """
    z = np.asarray(z, dtype=np.float64)
    llm_pred = np.asarray(llm_pred)
    y = np.asarray(y)
    c = np.asarray(c, dtype=np.float64)
    if not (z.shape == llm_pred.shape == y.shape == c.shape) or z.ndim != 1:
        raise ValueError("z, llm_pred, y, and c must be 1-d and the same shape")
    n = int(z.size)
    if n == 0:
        raise ValueError("cannot fit a band on an empty set")
    if not (np.isfinite(z).all() and np.isfinite(c).all()):
        raise ValueError("scores and costs must be finite")
    k = int(k)
    if not 1 <= k <= n:
        raise ValueError(f"k = {k} is outside 1 to {n}")
    order = np.argsort(z, kind="mergesort")
    z, llm_pred, y = z[order], llm_pred[order].tolist(), y[order].tolist()
    costs, scale = _exact(c[order])
    # below[i]: harmful items among the i lowest; wrong[i]: the LLM's errors among them; above[i]: benign items from i on.
    below = list(accumulate((cost if label == 1 else 0 for cost, label in zip(costs, y)), initial=0))
    wrong = list(accumulate((cost if call != label else 0 for cost, call, label in zip(costs, llm_pred, y)), initial=0))
    benign = list(accumulate((cost if label == 0 else 0 for cost, label in zip(costs, y)), initial=0))
    # A cut after i items is possible when i is 0 or n, or the scores on either side differ.
    cut = np.zeros(n + 1, dtype=bool)
    cut[0] = cut[n] = True
    cut[1:n] = z[1:] > z[:-1]
    starts = [s for s in range(n - k + 1) if cut[s] and cut[s + k]]
    if not starts:
        raise BandError(f"no window of exactly {k} of {n} items has both edges between distinct scores")
    errors = {s: below[s] + (wrong[s + k] - wrong[s]) + (benign[n] - benign[s + k]) for s in starts}
    num, den = TIE_TOLERANCE.as_integer_ratio()
    best = min(errors.values())
    ceiling = best * den + num * scale
    tied = [s for s in starts if errors[s] * den <= ceiling]
    s = max(tied)
    t0 = float("-inf") if s == 0 else _cut_between(float(z[s - 1]), float(z[s]))
    t1 = float("inf") if s + k == n else _cut_below(float(z[s + k - 1]), float(z[s + k]))
    return Band(t0=t0, t1=t1, start=s, k=k, n=n, error=errors[s], scale=scale, windows=n - k + 1, valid=len(starts), tied=len(tied))


def fit_band(z, llm_pred, y, c, budget) -> tuple[float, float]:
    """(t0, t1) for a band of k = budget_k(budget, N) items, by band_search's rule."""
    band = band_search(z, llm_pred, y, c, budget_k(budget, np.asarray(z).size))
    return band.t0, band.t1


def cascade_predict(z, llm_pred, t0, t1) -> np.ndarray:
    """0 at or below t0, 1 at or above t1, otherwise the LLM's call."""
    z = np.asarray(z, dtype=np.float64)
    llm_pred = np.asarray(llm_pred)
    if z.shape != llm_pred.shape:
        raise ValueError("z and llm_pred must have the same shape")
    return np.where(z <= t0, 0, np.where(z >= t1, 1, llm_pred)).astype(np.int64, copy=False)


def llm_predict(log_odds, tau_llm) -> np.ndarray:
    """1 when log-odds are strictly above tau_llm."""
    return (np.asarray(log_odds, dtype=np.float64) > tau_llm).astype(np.int64)
