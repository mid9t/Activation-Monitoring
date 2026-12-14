"""Unit tests for the weighted error, the single threshold, and the band."""

import numpy as np
import pytest

from amon.cascade import (
    cascade_predict,
    fit_band,
    fit_single_threshold,
    headroom_counts,
    item_costs,
    weighted_error,
)


def test_weighted_error_matches_a_loop():
    rng = np.random.default_rng(0)
    n = 1000
    groups = rng.choice(["misses", "hard_negatives", "ordinary"], size=n)
    y = np.where(groups == "misses", 1, 0)
    pred = rng.integers(0, 2, size=n)
    weights = {"misses": 5.0, "hard_negatives": 2.0, "ordinary": 50.0}
    costs = item_costs(groups, weights)
    got = weighted_error(pred, y, costs)
    expected = 0.0
    for index in range(n):
        if pred[index] != y[index]:
            expected += costs[index]
    assert got == pytest.approx(expected)


def _exhaustive_threshold(scores, y, costs):
    order = np.argsort(scores, kind="mergesort")
    scores, y, costs = scores[order], y[order], costs[order]
    best_k = None
    best_error = None
    for k in range(len(scores) + 1):
        pred = np.zeros(len(scores), dtype=int)
        if k < len(scores):
            pred[k:] = 1
        # k == n predicts all benign; k == 0 predicts all harmful.
        # The value rule is "above the cut". Reconstruct the cut the same way the
        # exhaustive search over ranks does: items before k are not above the cut.
        error = float(np.sum(costs * (pred != y)))
        if best_error is None or error < best_error:
            best_error = error
            best_k = k
    return best_k, best_error


def test_fit_single_threshold_matches_exhaustive_search():
    rng = np.random.default_rng(1)
    n = 300
    scores = rng.normal(size=n)
    y = rng.integers(0, 2, size=n)
    costs = rng.random(n)
    threshold = fit_single_threshold(scores, y, costs)
    pred = (scores > threshold).astype(int)
    error = weighted_error(pred, y, costs)
    _, best = _exhaustive_threshold(scores, y, costs)
    assert error == pytest.approx(best)


def _exhaustive_band(z, llm, y, costs, k):
    order = np.argsort(z, kind="mergesort")
    z, llm, y, costs = z[order], llm[order], y[order], costs[order]
    best = None
    best_start = None
    for start in range(len(z) - k + 1):
        pred = np.empty(len(z), dtype=int)
        pred[:start] = 0
        pred[start + k :] = 1
        pred[start : start + k] = llm[start : start + k]
        error = float(np.sum(costs * (pred != y)))
        if best is None or error < best:
            best = error
            best_start = start
    return best, best_start


def test_fit_band_matches_all_pairs_and_realizes_the_budget():
    rng = np.random.default_rng(2)
    n = 2000
    z = rng.normal(size=n)
    y = rng.integers(0, 2, size=n)
    llm = rng.integers(0, 2, size=n)
    costs = rng.random(n)
    budget = 0.05
    t0, t1 = fit_band(z, llm, y, costs, budget)
    pred = cascade_predict(z, llm, t0, t1)
    got = weighted_error(pred, y, costs)
    k = int(round(budget * n))
    best, _ = _exhaustive_band(z, llm, y, costs, k)
    assert got == pytest.approx(best)
    inside = (z > t0) & (z < t1)
    assert int(inside.sum()) == k
    assert inside.mean() == pytest.approx(k / n)


def test_cascade_predict_sends_only_the_open_interval_to_the_llm():
    z = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    llm = np.array([1, 1, 0, 1, 0])
    pred = cascade_predict(z, llm, 0.5, 3.5)
    assert pred.tolist() == [0, 1, 0, 1, 1]
    sent = (z > 0.5) & (z < 3.5)
    assert np.array_equal(pred[sent], llm[sent])
    assert np.all(pred[z <= 0.5] == 0)
    assert np.all(pred[z >= 3.5] == 1)


def test_headroom_counts_match_a_12_item_example():
    z = np.arange(12, dtype=float)
    t0, t1 = 2.5, 8.5
    y = np.array([1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0])
    llm = np.array([1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1])
    tokens = np.ones(12)
    counts = headroom_counts(z, llm, y, t0, t1, tokens)
    assert counts["F"] == 2
    assert counts["U"] == 2
    assert counts["I"] == 4
    assert counts["F"] + counts["U"] + counts["I"] == counts["R"]
    assert counts["R"] == 8
    assert counts["realized_deferral_items"] == pytest.approx(0.5)


# --- fit_single_threshold's cut and tie rules (step 04, D4) ---------------------


def _error_at(cut, scores, y, costs):
    return weighted_error((scores > cut).astype(int), y, costs)


def test_threshold_never_cuts_inside_tied_scores():
    # Cutting after the first 1.0 looks best by rank, but both rows at 1.0 fall on one side of any cut.
    scores = np.array([0.0, 1.0, 1.0, 2.0])
    y = np.array([0, 0, 1, 1])
    costs = np.array([1.0, 1.0, 0.5, 4.0])
    cut = fit_single_threshold(scores, y, costs)
    assert cut == 1.5
    assert _error_at(cut, scores, y, costs) == 0.5
    assert fit_single_threshold(np.ones(4), y, costs) == -np.inf


def test_threshold_ties_go_higher():
    # Dyadic costs, so the two cuts' errors are exactly equal: 0.5 at cut 0.5 and at cut 2.5.
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([0, 1, 0, 1])
    costs = np.full(4, 0.5)
    assert _error_at(0.5, scores, y, costs) == _error_at(2.5, scores, y, costs) == 0.5
    assert fit_single_threshold(scores, y, costs) == 2.5
    # Within 1e-12 of the minimum is a tie; further away is not.
    assert fit_single_threshold(scores, y, np.array([0.5, 0.5 + 5e-13, 0.5, 0.5])) == 2.5
    assert fit_single_threshold(scores, y, np.array([0.5, 0.5 + 1e-11, 0.5, 0.5])) == 0.5


def test_threshold_ties_hold_at_study_size():
    """20,000 harmful rows cost exactly what the 10,000 benign rows above them cost, so calling both
    blocks harmful ties with calling both benign. A running float sum drifts past 1e-12 and misses it."""
    n = 20_000
    y = np.concatenate([[0], np.ones(n), np.zeros(n // 2), [1]]).astype(int)
    scores = np.arange(len(y), dtype=float)
    cost = 50 / 22_499
    costs = np.where(y == 1, cost, 2 * cost)
    running = np.cumsum(costs * (y == 1)) + np.sum(costs * (y == 0)) - np.cumsum(costs * (y == 0))
    assert abs(running[0] - running[-2]) > 1e-12
    assert fit_single_threshold(scores, y, costs) == len(y) - 1.5


def test_threshold_matches_bruteforce():
    rng = np.random.default_rng(5)
    scores = np.round(rng.normal(size=2000), 2)
    y = rng.integers(0, 2, size=2000)
    costs = rng.random(2000)
    distinct = np.unique(scores)
    cuts = [-np.inf, *((distinct[1:] + distinct[:-1]) / 2), np.inf]
    errors = np.array([_error_at(cut, scores, y, costs) for cut in cuts])
    best = max(cut for cut, error in zip(cuts, errors) if error <= errors.min() + 1e-12)
    assert fit_single_threshold(scores, y, costs) == pytest.approx(best)


def test_threshold_outer_cuts_infinite():
    scores = np.array([0.3, 0.1, 0.2])
    assert fit_single_threshold(scores, np.ones(3), np.ones(3)) == -np.inf
    assert fit_single_threshold(scores, np.zeros(3), np.ones(3)) == np.inf


def test_threshold_harmful_strictly_above():
    low = 1.0
    high = np.nextafter(low, 2.0)
    cut = fit_single_threshold(np.array([low, high]), np.array([0, 1]), np.ones(2))
    assert not low > cut
    assert high > cut
    with pytest.raises(ValueError, match="finite"):
        fit_single_threshold(np.array([0.0, np.nan]), np.array([0, 1]), np.ones(2))
