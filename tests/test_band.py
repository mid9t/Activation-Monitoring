"""Step 05 T2: budget_k and the band rule (D3, D9, I-23, I-71)."""

from fractions import Fraction

import numpy as np
import pytest

from amon.cascade.metric import weighted_error
from amon.cascade.thresholds import BandError, band_search, budget_k, cascade_predict, fit_band


def _exact_error(pred, y, costs) -> Fraction:
    return sum((Fraction(float(c)) for p, t, c in zip(pred, y, costs) if p != t), Fraction(0))


def _cuts(z) -> np.ndarray:
    """Every possible cut: halfway between neighbouring distinct scores, and the two infinities."""
    distinct = np.unique(z)
    return np.array([-np.inf, *((distinct[1:] + distinct[:-1]) / 2), np.inf])


def _all_pairs(z, llm, y, costs, k):
    """Every (t0, t1) pair of cuts that defers exactly k items, scored through cascade_predict."""
    cuts = _cuts(z)
    ordered = np.sort(z)
    above_t0 = len(z) - np.searchsorted(ordered, cuts, side="right")   # items with z > cut
    at_or_above_t1 = len(z) - np.searchsorted(ordered, cuts, side="left")   # items with z >= cut
    found = []
    for a, t0 in enumerate(cuts):
        for b in range(a, len(cuts)):
            if above_t0[a] - at_or_above_t1[b] == k:
                found.append((t0, cuts[b], _exact_error(cascade_predict(z, llm, t0, cuts[b]), y, costs)))
    return found


def _check_against_all_pairs(z, llm, y, costs, budget):
    k = budget_k(budget, len(z))
    t0, t1 = fit_band(z, llm, y, costs, budget)
    pairs = _all_pairs(z, llm, y, costs, k)
    assert pairs, "the pool has no pair that defers exactly k"
    best = min(error for _, _, error in pairs)
    got = _exact_error(cascade_predict(z, llm, t0, t1), y, costs)
    assert got == best
    assert int(((z > t0) & (z < t1)).sum()) == k
    # Among tied pairs, the chosen band is the highest.
    assert t0 == max(a for a, _, error in pairs if error == best)
    return k, pairs


def test_budget_k_rounds_half_up():
    assert budget_k(5, 30) == 2      # 1.5 rounds up
    assert budget_k(5, 10) == 1      # 0.5 rounds up
    assert budget_k(10, 5) == 1
    assert budget_k(5, 29) == 1      # 1.45 rounds down
    assert budget_k(0.05, 30) == budget_k(5, 30)
    assert budget_k(100, 7) == 7
    with pytest.raises(ValueError, match="gives k = 0"):
        budget_k(5, 9)
    for bad in (0.055, 2.5, 0, 101):
        with pytest.raises(ValueError):
            budget_k(bad, 1000)


def test_budget_k_on_the_study_pools():
    assert (budget_k(0.05, 87_114), budget_k(0.10, 87_114)) == (4_356, 8_711)
    assert (budget_k(0.05, 98_822), budget_k(0.10, 98_822)) == (4_941, 9_882)
    assert budget_k(5, 87_114) == 4_356 and budget_k(10, 87_114) == 8_711


def test_fit_band_matches_all_pairs():
    rng = np.random.default_rng(2)
    n = 2000
    z = rng.normal(size=n)
    y = rng.integers(0, 2, size=n)
    llm = rng.integers(0, 2, size=n)
    costs = rng.random(n)
    k, pairs = _check_against_all_pairs(z, llm, y, costs, 0.05)
    assert k == 100 and len(pairs) == n - k + 1


def test_fit_band_matches_all_pairs_on_tied_scores():
    rng = np.random.default_rng(3)
    n = 2000
    z = np.round(rng.normal(size=n), 2)
    y = rng.integers(0, 2, size=n)
    llm = rng.integers(0, 2, size=n)
    costs = rng.random(n)
    assert len(np.unique(z)) < n / 3
    k, pairs = _check_against_all_pairs(z, llm, y, costs, 0.05)
    assert 0 < len(pairs) < n - k + 1


def test_fit_band_never_splits_tied_scores():
    z = np.array([0.0, 1.0, 1.0, 2.0, 3.0])
    y = np.array([0, 0, 1, 1, 1])
    llm = np.array([0, 1, 1, 1, 1])
    costs = np.array([1.0, 8.0, 1.0, 4.0, 2.0])
    # By rank, the window of 2 starting after item 1 (the 1.0 rows split) costs 0: item 1 benign, items 2 and 3 by the LLM.
    by_rank = {s: (np.sum(costs[:s] * (y[:s] == 1)) + np.sum(costs[s:s + 2] * (llm[s:s + 2] != y[s:s + 2]))
                   + np.sum(costs[s + 2:] * (y[s + 2:] == 0))) for s in range(4)}
    assert min(by_rank, key=by_rank.get) == 2 and by_rank[2] == 0
    band = band_search(z, llm, y, costs, 2)
    assert band.start != 2 and band.valid == 2 and band.skipped == 2
    inside = (z > band.t0) & (z < band.t1)
    assert int(inside.sum()) == 2
    assert not (inside[1] ^ inside[2])


def test_fit_band_ties_go_to_the_highest_window():
    # Dyadic costs and an LLM that is always right: every window of one item costs exactly 0.5.
    z = np.arange(4, dtype=float)
    y = np.array([0, 1, 0, 1])
    costs = np.full(4, 0.5)
    errors = [weighted_error(cascade_predict(z, y, *_window(z, s, 1)), y, costs) for s in range(4)]
    assert errors == [0.5] * 4
    band = band_search(z, y, y, costs, 1)
    assert (band.start, band.tied, band.t1) == (3, 4, np.inf)
    # Within 1e-12 of the minimum is a tie; further away is not.
    assert band_search(z, y, y, np.array([0.5, 0.5 + 5e-13, 0.5, 0.5]), 1).start == 3
    assert band_search(z, y, y, np.array([0.5, 0.5 + 1e-11, 0.5, 0.5]), 1).start == 1


def _window(z, s, k):
    ordered = np.sort(z)
    t0 = -np.inf if s == 0 else (ordered[s - 1] + ordered[s]) / 2
    t1 = np.inf if s + k == len(z) else (ordered[s + k - 1] + ordered[s + k]) / 2
    return t0, t1


def test_fit_band_ties_hold_at_study_size():
    """Two windows' errors are exactly equal on a pool the size of the tune pool, but a running float sum
    differs by more than 1e-12 between them. The highest must still win."""
    n_h, n_b = 20_000, 10_000
    y = np.concatenate([[0], np.ones(n_h), np.zeros(n_b), [1]]).astype(int)
    z = np.arange(len(y), dtype=float)
    llm = y.copy()
    cost = 50 / 22_499
    costs = np.where(y == 1, cost, 2 * cost)
    # k = 1. The window on row 0 calls every harmful row above it harmful and the n_b benign rows harmful too;
    # the window on the last row calls the n_h harmful rows below it benign. Both cost n_b * 2c = n_h * c.
    # The running sums of the old fit_band: prefix sums from below, suffix sums from above.
    below = np.concatenate([[0.0], np.cumsum(costs * (y == 1))])
    above = np.concatenate([np.cumsum((costs * (y == 0))[::-1])[::-1], [0.0]])
    assert abs((below[0] + above[1]) - (below[-2] + above[-1])) > 1e-12
    band = band_search(z, llm, y, costs, 1)
    assert band.start == len(y) - 1 and band.t1 == np.inf


def test_fit_band_stops_without_a_valid_window():
    z = np.ones(10)
    with pytest.raises(BandError, match="no window of exactly 3"):
        band_search(z, np.zeros(10), np.zeros(10), np.ones(10), 3)
    # A window of all the items always qualifies.
    band = band_search(z, np.zeros(10), np.zeros(10), np.ones(10), 10)
    assert (band.t0, band.t1) == (-np.inf, np.inf)


def test_t1_is_above_the_last_inside_score():
    low = 1.0
    high = np.nextafter(low, 2.0)
    assert low + (high - low) / 2.0 == low          # the plain midpoint rounds onto the last inside score
    z = np.array([-1.0, 0.0, low, high, 3.0])
    y = np.array([0, 1, 1, 1, 1])
    llm = np.array([0, 1, 1, 0, 1])
    costs = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    band = band_search(z, llm, y, costs, 2)
    assert band.start == 1
    assert band.t1 > low and band.t1 <= high
    assert int(((z > band.t0) & (z < band.t1)).sum()) == 2
    # The mirror for t0: low edge at or above the last item below, strictly below the first inside.
    z2 = np.array([0.0, low, high, 3.0])
    y2 = np.array([0, 0, 1, 1])
    band = band_search(z2, y2, y2, np.ones(4), 2)
    assert band.start == 2 and low <= band.t0 < high
    assert int(((z2 > band.t0) & (z2 < band.t1)).sum()) == 2


def test_band_edges_beyond_the_pool_are_infinite():
    z = np.arange(6, dtype=float)
    ones = np.ones(6)
    # Everything harmful and the LLM right on the lowest rows: the window sits at the bottom.
    low = band_search(z, np.array([1, 1, 0, 0, 0, 0]), np.ones(6, dtype=int), ones, 2)
    assert low.start == 0 and low.t0 == -np.inf and low.t1 == 1.5
    high = band_search(z, np.array([1, 1, 1, 1, 0, 0]), np.zeros(6, dtype=int), ones, 2)
    assert high.start == 4 and high.t1 == np.inf and high.t0 == 3.5
    assert cascade_predict(z, np.zeros(6), low.t0, low.t1)[:2].tolist() == [0, 0]
