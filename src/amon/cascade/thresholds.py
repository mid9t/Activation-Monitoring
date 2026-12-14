"""Single thresholds and the two-threshold deferral band.

Predict 1 (harmful) when a score is strictly above a single threshold.
The band calls items at or below t0 benign, items at or above t1 harmful,
and sends the open interval (t0, t1) to the LLM.
"""

from __future__ import annotations

from itertools import accumulate

import numpy as np

TIE_TOLERANCE = 1e-12


def _cumsum0(values: np.ndarray) -> np.ndarray:
    """Prefix sums with a leading 0. out[i] = sum(values[:i])."""
    out = np.zeros(len(values) + 1, dtype=np.float64)
    if len(values):
        out[1:] = np.cumsum(values, dtype=np.float64)
    return out


def _suffix_sum0(values: np.ndarray) -> np.ndarray:
    """Suffix sums. out[i] = sum(values[i:]); out[len] = 0."""
    out = np.zeros(len(values) + 1, dtype=np.float64)
    if len(values):
        out[:-1] = np.cumsum(values[::-1], dtype=np.float64)[::-1]
    return out


def _midpoint_at(values: np.ndarray, left: int, right: int) -> float:
    """Halfway between neighbouring scores. ±inf when the cut is outside the range."""
    n = len(values)
    if left < 0:
        return float("-inf")
    if right >= n:
        return float("inf")
    return float(values[left] + values[right]) / 2.0


def _exact(costs: np.ndarray) -> tuple[list[int], int]:
    """Costs as integers over one power-of-two denominator, so sums of them carry no rounding."""
    ratios = [float(value).as_integer_ratio() for value in costs]
    scale = max(den for _, den in ratios)
    return [num * (scale // den) for num, den in ratios], scale


def _cut_between(low: float, high: float) -> float:
    """Halfway between two distinct scores, with low at or below the cut and high strictly above it."""
    middle = low + (high - low) / 2.0
    return middle if low <= middle < high else low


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


def fit_band(z, llm_pred, y, c, budget: float) -> tuple[float, float]:
    """Slide a window of k = round(budget * N) items. Return (t0, t1).

    Items below the window are called benign, items above it harmful,
    and items inside it take the LLM's decision. Ties take the lowest start.
    """
    z = np.asarray(z, dtype=np.float64)
    llm_pred = np.asarray(llm_pred)
    y = np.asarray(y)
    c = np.asarray(c, dtype=np.float64)
    if not (z.shape == llm_pred.shape == y.shape == c.shape):
        raise ValueError("z, llm_pred, y, and c must have the same shape")
    n = int(z.size)
    if n == 0:
        raise ValueError("cannot fit a band on an empty set")
    if not 0.0 <= float(budget) <= 1.0:
        raise ValueError(f"budget must be in [0, 1], got {budget}")
    order = np.argsort(z, kind="mergesort")
    z = z[order]
    llm_pred = llm_pred[order]
    y = y[order]
    c = c[order]
    k = int(round(float(budget) * n))
    k = min(max(k, 0), n)
    below = _cumsum0(c * (y == 1))
    above = _suffix_sum0(c * (y == 0))
    inside = _cumsum0(c * (llm_pred != y))
    starts = np.arange(n - k + 1)
    err = below[starts] + (inside[starts + k] - inside[starts]) + above[starts + k]
    start = int(np.argmin(err))
    t0 = _midpoint_at(z, start - 1, start)
    t1 = _midpoint_at(z, start + k - 1, start + k)
    return t0, t1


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
