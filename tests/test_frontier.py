"""Step 05 T5: the second search and the hull (design: The hull check). Synthetic pools only."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from amon.cascade.frontier import Frontier, FrontierError, hull_at, hull_check, integer_costs, lower_hull
from amon.cascade.metric import item_costs
from amon.cascade.thresholds import band_search, cascade_predict, fit_single_threshold

WEIGHTS = {"misses": 5, "hard_negatives": 2, "ordinary": 50}


def _pool(seed: int, n: int, decimals: int | None = None):
    rng = np.random.default_rng(seed)
    groups = rng.choice(list(WEIGHTS), size=n, p=[0.45, 0.32, 0.23])
    y = (groups == "misses").astype(int)
    z = rng.normal(size=n) + 1.2 * y
    if decimals is not None:
        z = np.round(z, decimals)
    llm = np.where(rng.random(n) < 0.8, y, 1 - y)
    return z, llm, y, groups


def _frontier(z, llm, y, groups):
    costs, D = integer_costs(groups, WEIGHTS)
    return Frontier(z, llm, y, costs, D)


def _exact_error(pred, y, costs, D) -> Fraction:
    return Fraction(int(np.sum(costs * (pred != y))), D)


def test_integer_costs_on_the_study_pool():
    groups = np.array(["misses"] * 38_780 + ["hard_negatives"] * 28_334 + ["ordinary"] * 20_000)
    costs, D = integer_costs(groups, WEIGHTS)
    assert D == 10_987_925_200
    assert (int(costs[0]), int(costs[38_780]), int(costs[-1])) == (1_416_700, 775_600, 27_469_813)
    assert int(costs.sum()) == 57 * D


def test_integer_and_float_costs_agree():
    z, llm, y, groups = _pool(7, 3000)
    costs, D = integer_costs(groups, WEIGHTS)
    floats = item_costs(groups, WEIGHTS)
    assert np.all(np.abs(costs / D - floats) <= np.spacing(floats))
    f = Frontier(z, llm, y, costs, D)
    for k in (150, 300):
        band = band_search(z, llm, y, floats, k)
        found = f.windows(k)
        assert abs(Fraction(found["minimum"], D) - Fraction(band.error, band.scale)) < Fraction(1, 10**12)
        assert found["highest_tied_start"] == band.start


def test_second_search_matches_fit_band():
    for decimals in (None, 2):
        z, llm, y, groups = _pool(11, 4000, decimals)
        f = _frontier(z, llm, y, groups)
        band = band_search(z, llm, y, item_costs(groups, WEIGHTS), 200)
        found = f.windows(200)
        error, deferred, start = f.band_error(band.t0, band.t1)
        assert (error, deferred, start) == (found["minimum"], 200, found["highest_tied_start"])
        assert found["skipped"] == found["windows"] - found["feasible"]
        if decimals is not None:
            assert found["skipped"] > 0


def test_second_search_catches_a_planted_wrong_band():
    z, llm, y, groups = _pool(12, 2000)
    f = _frontier(z, llm, y, groups)
    found = f.windows(100)
    ordered = np.sort(z)
    wrong = (found["highest_tied_start"] + 500) % (len(z) - 100)
    t0, t1 = (ordered[wrong - 1] + ordered[wrong]) / 2, (ordered[wrong + 99] + ordered[wrong + 100]) / 2
    error, deferred, _ = f.band_error(t0, t1)
    assert deferred == 100 and error > found["minimum"]
    curve = f.deferral_curve()
    assert hull_check(f, f.hull(curve), 100, error)["gap"] > hull_check(f, f.hull(curve), 100, found["minimum"])["gap"]
    # A band below the hull is impossible for a real policy; a planted one is caught.
    assert hull_check(f, f.hull(curve), 100, found["minimum"] - D_units(f, 0.01))["pass"] is False


def D_units(f, error: float) -> int:
    return int(error * f.denominator)


def _brute(z, llm, y, groups):
    """Every pair of cuts t0 <= t1, scored through cascade_predict with exact costs: the best error per deferral."""
    costs, D = integer_costs(groups, WEIGHTS)
    distinct = np.unique(z)
    cuts = [-np.inf, *((distinct[1:] + distinct[:-1]) / 2), np.inf]
    best = {}
    for a, t0 in enumerate(cuts):
        for t1 in cuts[a:]:
            deferred = int(((z > t0) & (z < t1)).sum())
            error = int(np.sum(costs * (cascade_predict(z, llm, t0, t1) != y)))
            best[deferred] = min(best.get(deferred, error), error)
    return best, D


def _brute_hull_value(best: dict, d: int) -> Fraction:
    """The lower convex hull at d: the lowest line through two points that straddle d."""
    values = [Fraction(best[d])] if d in best else []
    for a in best:
        for b in best:
            if a < d < b:
                values.append(Fraction(best[a]) + Fraction((best[b] - best[a]) * (d - a), b - a))
    return min(values)


@pytest.mark.parametrize("seed,decimals", [(1, None), (2, 1), (3, 0), (4, 1)])
def test_hull_matches_bruteforce(seed, decimals):
    z, llm, y, groups = _pool(seed, 14, decimals)
    f = _frontier(z, llm, y, groups)
    best, _ = _brute(z, llm, y, groups)
    curve = f.deferral_curve()
    assert {d: int(e) for d, e in enumerate(curve.tolist()) if e < 2**61} == best
    hull = f.hull(curve)
    for d in range(f.n + 1):
        if min(best) <= d <= max(best):
            assert hull_at(hull, d)[0] == _brute_hull_value(best, d)


def _merged_then_cut(f: Frontier, d: int) -> Fraction | None:
    """Appendix E's order: the hulls of L and R merged first, the infeasible part (i + r > N) cut off after."""
    hl = lower_hull([(i, int(f.L[i])) for i in range(f.n + 1) if f.cut[i]])
    hr = lower_hull([(r, int(f.R[r])) for r in range(f.n + 1) if f.right_ok[r]])
    edges = sorted([(b[0] - a[0], b[1] - a[1]) for chain in (hl, hr) for a, b in zip(chain, chain[1:])], key=lambda e: Fraction(e[1], e[0]))
    points = [(hl[0][0] + hr[0][0], hl[0][1] + hr[0][1])]
    for dx, dy in edges:
        points.append((points[-1][0] + dx, points[-1][1] + dy))
    m = f.n - d
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        if x1 <= m <= x2:
            return f.defer_all + Fraction(y1) + Fraction((y2 - y1) * (m - x1), x2 - x1)
    return None


def test_hull_uses_feasible_policies_only():
    """Seed 15: merging the two curves' hulls first reaches a point no feasible policy reaches, and the hull built
    that way lies below the true one. The search builds it from feasible policies and matches brute force."""
    rng = np.random.default_rng(15)
    groups = rng.choice(list(WEIGHTS), size=10)
    y = (groups == "misses").astype(int)
    z = np.round(rng.normal(size=10), 1)
    llm = rng.integers(0, 2, size=10)
    f = _frontier(z, llm, y, groups)
    hull = f.hull()
    best, _ = _brute(z, llm, y, groups)
    lower = [d for d in range(1, f.n) if (m := _merged_then_cut(f, d)) is not None and m < hull_at(hull, d)[0]]
    assert lower, "the merged hull should fall below the feasible one on this pool"
    for d in lower:
        assert hull_at(hull, d)[0] == _brute_hull_value(best, d)


def test_single_threshold_search_matches_fit():
    for seed, decimals in ((21, None), (22, 1), (23, 0)):
        z, _, y, groups = _pool(seed, 3000, decimals)
        costs, D = integer_costs(groups, WEIGHTS)
        cut = fit_single_threshold(z, y, item_costs(groups, WEIGHTS))
        found = Frontier(z, np.zeros_like(y), y, costs, D).windows(0)
        assert _exact_error((z > cut).astype(int), y, costs, D) == Fraction(found["minimum"], D)
        assert int((z <= cut).sum()) == found["highest_tied_start"]


def test_refuses_a_pool_without_a_feasible_window():
    f = _frontier(np.ones(6), np.zeros(6, dtype=int), np.zeros(6, dtype=int), np.array(["ordinary"] * 6))
    with pytest.raises(FrontierError, match="no feasible window"):
        f.windows(3)
    assert f.windows(6)["feasible"] == 1 and f.windows(0)["feasible"] == 2   # all benign or all harmful
