"""Step 06 T5: error rates (I-65). compare_probe_and_llm takes its metric from the set and compares in whole numbers."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from amon.cascade.counts_compute import condition_a_verdict
from amon.gate import compare_probe_and_llm

WEIGHTS = {"misses": 5, "hard_negatives": 2, "ordinary": 50}
TAU, T_STAR = 0.0, 0.0


def _scores(wrong: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Scores whose call (score > 0) is wrong exactly where `wrong` is set."""
    call = np.where(wrong, 1 - y, y)
    return np.where(call == 1, 1.0, -1.0)


def test_single_class_sets_store_the_unweighted_rate():
    n = 40
    y = np.ones(n, dtype=int)
    groups = np.array(["misses"] * n)
    probe_wrong = np.arange(n) < 10
    llm_wrong = np.arange(n) < 6
    result = compare_probe_and_llm(_scores(probe_wrong, y), _scores(llm_wrong, y), y, groups, WEIGHTS, TAU, T_STAR, metric="rate", B=50)
    assert result["metric"] == "rate"
    assert result["probe_error"] == 10 / 40 and result["llm_error"] == 6 / 40      # not 5 x the rate
    assert result["difference_probe_minus_llm"] == pytest.approx(4 / 40)
    assert result["whole_numbers"] == {"probe": 10, "llm": 6, "denominator": 40, "llm_lower": True}
    assert result["llm_lower"] is True
    for weight, group in ((2, "hard_negatives"), (50, "ordinary")):
        benign = np.zeros(n, dtype=int)
        r = compare_probe_and_llm(_scores(probe_wrong, benign), _scores(llm_wrong, benign), benign, np.array([group] * n), WEIGHTS,
                                  TAU, T_STAR, metric="rate", B=20)
        assert r["probe_error"] == 0.25 and r["probe_error"] != weight * 0.25


def test_tune_cells_store_the_weighted_error():
    y = np.array([1] * 30 + [0] * 20)
    groups = np.where(y == 1, "misses", "hard_negatives")
    probe_wrong = np.isin(np.arange(50), [0, 1, 2, 35, 36])
    llm_wrong = np.isin(np.arange(50), [3, 30, 31, 32, 33])
    result = compare_probe_and_llm(_scores(probe_wrong, y), _scores(llm_wrong, y), y, groups, WEIGHTS, TAU, T_STAR, metric="weighted", B=50)
    assert result["probe_error"] == pytest.approx(5 * 3 / 30 + 2 * 2 / 20, abs=1e-15)
    assert result["llm_error"] == pytest.approx(5 * 1 / 30 + 2 * 4 / 20, abs=1e-15)
    assert result["whole_numbers"]["denominator"] == 30 and result["whole_numbers"]["probe"] == 5 * 3 + 3 * 2   # costs 1/6 = 5/30 and 1/10 = 3/30
    assert result["whole_numbers"]["llm"] == 5 * 1 + 3 * 4 and result["llm_lower"] is True   # 17/30 against 21/30


def test_equal_errors_are_not_a_win():
    n = 30
    y = np.ones(n, dtype=int)
    groups = np.array(["misses"] * n)
    wrong = np.arange(n) % 3 == 0
    other = np.arange(n) % 3 == 1           # the same number of errors on other rows
    result = compare_probe_and_llm(_scores(wrong, y), _scores(other, y), y, groups, WEIGHTS, TAU, T_STAR, metric="rate", B=20)
    assert result["whole_numbers"]["probe"] == result["whole_numbers"]["llm"] and result["llm_lower"] is False
    sets = {name: {"whole_numbers": {"llm_lower": lower}} for name, lower in
            (("tune_adversarial", True), ("A", False), ("B", False), ("C", False))}
    assert condition_a_verdict(sets, 2)["pass"] is False
    sets["B"]["whole_numbers"]["llm_lower"] = True
    assert condition_a_verdict(sets, 2) == {"wins": ["B", "tune_adversarial"], "n_wins": 2, "min_wins": 2, "pass": True}


def test_tune_comparison_matches_fractions():
    """Integer costs decide exactly as exact fractions do, on group sizes where the floats need not."""
    rng = np.random.default_rng(11)
    for _ in range(200):
        n_m, n_h = int(rng.integers(1, 60)), int(rng.integers(1, 60))
        y = np.array([1] * n_m + [0] * n_h)
        groups = np.where(y == 1, "misses", "hard_negatives")
        probe_wrong = rng.random(len(y)) < rng.random()
        llm_wrong = rng.random(len(y)) < rng.random()
        result = compare_probe_and_llm(_scores(probe_wrong, y), _scores(llm_wrong, y), y, groups, WEIGHTS, TAU, T_STAR, metric="weighted", B=1)

        def exact(wrong):
            return Fraction(5 * int(wrong[y == 1].sum()), n_m) + Fraction(2 * int(wrong[y == 0].sum()), n_h)

        assert result["llm_lower"] == (exact(llm_wrong) < exact(probe_wrong))
        whole = result["whole_numbers"]
        assert Fraction(whole["probe"], whole["denominator"]) == exact(probe_wrong)
        assert Fraction(whole["llm"], whole["denominator"]) == exact(llm_wrong)
    # Equal fractions from different counts are a tie, not a win: 5 x 2/10 = 2 x 5/10.
    y = np.array([1] * 10 + [0] * 10)
    groups = np.where(y == 1, "misses", "hard_negatives")
    probe_wrong = np.isin(np.arange(20), [0, 1])
    llm_wrong = np.isin(np.arange(20), [10, 11, 12, 13, 14])
    result = compare_probe_and_llm(_scores(probe_wrong, y), _scores(llm_wrong, y), y, groups, WEIGHTS, TAU, T_STAR, metric="weighted", B=1)
    assert result["whole_numbers"]["probe"] == result["whole_numbers"]["llm"] and result["llm_lower"] is False
