"""The second search and the hull (design: The hull check). It shares no code with fit_band or fit_single_threshold.

Costs are whole numbers: each item costs w_g / N_g, and over the common denominator D of those fractions every
cost is an integer (on the tune pool D = 10,987,925,200), so every sum here is exact in 64-bit integers.

Appendix E's sums, from the policy that defers everything: L(i) is the error added by calling the i lowest items
benign, and R(r) the error added by calling the r highest harmful. A policy (i, r) with i + r <= N defers
N - i - r items and has error E(defer all) + L(i) + R(r). It is feasible when both of its cuts fall between
distinct scores, or beyond the lowest or highest score. A single threshold is the policy that defers nothing.
"""

from __future__ import annotations

from fractions import Fraction
from math import lcm

import numpy as np

SENTINEL = np.int64(2**62)


class FrontierError(RuntimeError):
    """The costs do not fit in 64-bit integers, or the search found nothing feasible."""


def integer_costs(groups, weights: dict) -> tuple[np.ndarray, int]:
    """Each item's cost w_g / N_g, with N_g counted on this pool, as an integer over the common denominator D."""
    groups = np.asarray(groups).astype(str)
    names, counts = np.unique(groups, return_counts=True)
    fractions = {name: Fraction(weights[name]) / int(count) for name, count in zip(names.tolist(), counts.tolist())}
    denominator = lcm(*(value.denominator for value in fractions.values()))
    numerators = {name: int(value * denominator) for name, value in fractions.items()}
    if sum(numerators[name] * int(count) for name, count in zip(names.tolist(), counts.tolist())) >= 2**61:
        raise FrontierError("the summed costs do not fit in 64-bit integers")
    lookup = np.array([numerators[name] for name in names.tolist()], dtype=np.int64)
    return lookup[np.searchsorted(names, groups)], denominator


def tolerance_units(tolerance: float, denominator: int) -> Fraction:
    """The tie tolerance in whole-number cost units."""
    return Fraction(tolerance) * denominator


class Frontier:
    """The pool sorted by score, and Appendix E's two curves in whole numbers."""

    def __init__(self, scores, llm_pred, y, costs, denominator: int):
        scores = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(scores).all():
            raise FrontierError("scores must be finite")
        order = np.argsort(scores, kind="stable")
        self.scores = scores[order]
        llm, y, c = np.asarray(llm_pred)[order], np.asarray(y)[order], np.asarray(costs, dtype=np.int64)[order]
        self.n, self.denominator = int(len(self.scores)), int(denominator)
        wrong = c * (llm != y)
        self.defer_all = int(wrong.sum())
        self.L = np.concatenate([[0], np.cumsum(c * (y == 1) - wrong)]).astype(np.int64)
        self.R = np.concatenate([[0], np.cumsum((c * (y == 0) - wrong)[::-1])]).astype(np.int64)
        cut = np.zeros(self.n + 1, dtype=bool)
        cut[0] = cut[self.n] = True
        cut[1:self.n] = self.scores[1:] > self.scores[:-1]
        self.cut = cut                          # cut[i]: the i lowest items can be split from the rest
        self.right_ok = cut[::-1].copy()        # right_ok[r]: the r highest can

    def error(self, i: int, r: int) -> int:
        """The error of calling the i lowest benign and the r highest harmful, deferring the rest."""
        if i < 0 or r < 0 or i + r > self.n:
            raise FrontierError(f"({i}, {r}) is not a policy on {self.n} items")
        return self.defer_all + int(self.L[i]) + int(self.R[r])

    def windows(self, k: int, tolerance: float = 1e-12) -> dict:
        """Every window of exactly k items whose edges are feasible: the minimum, how many windows tie with it,
        the highest tied start, and how many windows were skipped. k = 0 is the single-threshold search."""
        n, k = self.n, int(k)
        if not 0 <= k <= n:
            raise FrontierError(f"k = {k} is outside 0 to {n}")
        starts = np.arange(n - k + 1)
        ok = self.cut[starts] & self.cut[starts + k]
        if not ok.any():
            raise FrontierError(f"no feasible window of {k} of {n} items")
        errors = self.defer_all + self.L[starts] + self.R[n - k - starts]
        best = int(errors[ok].min())
        slack = tolerance_units(tolerance, self.denominator)
        tied = starts[ok & (errors <= best + int(slack))]
        return {"k": k, "n": n, "minimum": best, "denominator": self.denominator, "minimum_error": best / self.denominator,
                "windows": int(len(starts)), "feasible": int(ok.sum()), "skipped": int((~ok).sum()), "tied": int(len(tied)),
                "highest_tied_start": int(tied.max()), "tied_starts_first_20": [int(s) for s in tied[:20]]}

    def deferral_curve(self) -> np.ndarray:
        """best[d]: the lowest error over feasible policies that defer exactly d items, SENTINEL where none does.

        Every feasible i against every feasible r with i + r <= N, one i at a time: about N^2 / 2 integer steps.
        """
        n = self.n
        left = np.where(self.cut, self.L, SENTINEL)
        right = np.where(self.right_ok, self.R, SENTINEL)
        best = np.full(n + 1, SENTINEL, dtype=np.int64)       # indexed by m = i + r, the items not deferred
        for i in np.flatnonzero(self.cut).tolist():
            np.minimum(best[i:], right[: n - i + 1] + left[i], out=best[i:])
        best = np.where(best >= SENTINEL // 2, SENTINEL, best + self.defer_all)
        return best[::-1].copy()                               # indexed by d = n - m

    def hull(self, curve: np.ndarray | None = None) -> list[tuple[int, int]]:
        """The lower convex hull of (d, best[d]) over every deferral count some feasible policy reaches."""
        curve = self.deferral_curve() if curve is None else curve
        return lower_hull([(d, int(e)) for d, e in enumerate(curve.tolist()) if e != SENTINEL])

    def band_error(self, t0: float, t1: float) -> tuple[int, int, int]:
        """(error, deferred, i) of the band that calls z <= t0 benign, z >= t1 harmful and defers the rest."""
        i = int(np.searchsorted(self.scores, t0, side="right"))
        r = self.n - int(np.searchsorted(self.scores, t1, side="left"))
        if i + r > self.n:
            raise FrontierError(f"t0 {t0!r} is above t1 {t1!r}")
        return self.error(i, r), self.n - i - r, i


def lower_hull(points: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The lower convex hull of integer points sorted by x, in exact integer arithmetic (Andrew's monotone chain).
    Collinear middle points are dropped."""
    hull: list[tuple[int, int]] = []
    for x, y in points:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1) <= 0:
                hull.pop()
            else:
                break
        hull.append((x, y))
    return hull


def hull_at(hull: list[tuple[int, int]], x: int) -> tuple[Fraction, tuple[int, int], tuple[int, int]]:
    """The hull's value at x, exactly, and its vertices on either side (the same vertex twice when x is one)."""
    for vertex in hull:
        if vertex[0] == x:
            return Fraction(vertex[1]), vertex, vertex
    for (x1, y1), (x2, y2) in zip(hull, hull[1:]):
        if x1 < x < x2:
            return Fraction(y1) + Fraction((y2 - y1) * (x - x1), x2 - x1), (x1, y1), (x2, y2)
    raise FrontierError(f"deferral {x} is outside the hull")


def hull_check(frontier: Frontier, hull: list[tuple[int, int]], k: int, band_error: int, tolerance: float = 1e-12) -> dict:
    """Hull check 3: the band's error is not below the hull at k, within the tolerance. The gap has no bar."""
    value, left, right = hull_at(hull, k)
    gap = Fraction(band_error) - value
    slack = tolerance_units(tolerance, frontier.denominator)
    D = frontier.denominator
    return {"k": int(k), "pass": bool(gap >= -slack), "band_error": band_error / D, "hull_at_k": float(value / D),
            "gap": float(gap / D), "gap_share_of_band_error": float(gap / band_error) if band_error else 0.0,
            "on_a_vertex": left == right, "vertex_below": {"deferral": left[0], "error": left[1] / D},
            "vertex_above": {"deferral": right[0], "error": right[1] / D}, "hull_vertices": len(hull)}
