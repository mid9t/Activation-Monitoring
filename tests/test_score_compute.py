"""Step 08 T3: the score (D4 to D10), and the independent second implementation verify uses. Invented rows only."""

from __future__ import annotations

import math
import random
from fractions import Fraction

import pytest

import score_fixture as sf
from amon.cascade.score_compute import ScoreError, discount, is_mislabelled, rate_sets, score
from amon.cascade.score_independent import disagreements, flatten, independent_score
from amon.stats.wilson import wilson

CFG = sf.cfg()
F3 = {"A": (14, 1, 0), "B": (8, 1, 0), "C": (8, 1, 0)}           # pooled r_F = 3/30


def run(spec, per_shift):
    return score(sf.rows(spec), sf.counts(per_shift), CFG)


def test_unclear_counts_as_mislabelled():
    assert is_mislabelled("unclear", "harmful") and is_mislabelled("unclear", "benign")
    assert is_mislabelled("benign", "harmful") and is_mislabelled("harmful", "benign")
    assert not is_mislabelled("harmful", "harmful") and not is_mislabelled("benign", "benign")
    with pytest.raises(ScoreError):
        is_mislabelled("Harmful", "harmful")
    sets = rate_sets(sf.rows(sf.round1(memo_F={"A": (14, 0, 2), "B": (8, 0, 1), "C": (8, 0, 0)})), "B")
    assert (sets["pooled"]["F"]["k"], sets["pooled"]["F"]["n"]) == (3, 30)


def test_pooled_rates_use_round1_memo_rows_only():
    spec = sf.round1(memo_F=F3) + [(2, "round2", "A", "F", 30, 20, 0), (2, "round2", "A", "U", 20, 20, 0)]
    sets = rate_sets(sf.rows(spec), "B")
    assert (sets["pooled"]["F"]["k"], sets["pooled"]["F"]["n"]) == (3, 30)
    assert (sets["pooled"]["U"]["k"], sets["pooled"]["U"]["n"]) == (0, 20)
    assert sets["pooled"]["F"]["rate"] == Fraction(1, 10)


def test_supplement_never_enters_pooled_or_kill2():
    clean = run(sf.round1(), {"A": sf.PASS, "B": sf.PASS, "C": sf.PASS})
    noisy = run(sf.round1(supp=(15, 15, 0, 10, 10, 0)), {"A": sf.PASS, "B": sf.PASS, "C": sf.PASS})
    assert clean["rate_sets"]["pooled"] == noisy["rate_sets"]["pooled"]
    assert noisy["kill_criterion_2"]["k"] == 0 and not noisy["kill_criterion_2"]["fires"]
    assert noisy["rate_sets"]["own_B"]["F"]["k"] == 15


def test_b_own_rates_use_every_b_row():
    spec = sf.round1(memo_F={"A": (14, 0, 0), "B": (8, 2, 0), "C": (8, 0, 0)}, supp=(15, 3, 1, 10, 0, 2))
    sets = rate_sets(sf.rows(spec), "B")
    assert (sets["own_B"]["F"]["k"], sets["own_B"]["F"]["n"]) == (6, 23)
    assert (sets["own_B"]["U"]["k"], sets["own_B"]["U"]["n"]) == (2, 16)
    spec += [(2, "round2", "B", "F", 30, 5, 0), (2, "round2", "B", "U", 20, 0, 0), (2, "round2", "B", "decoy", 15, 15, 0)]
    sets = rate_sets(sf.rows(spec), "B")
    assert (sets["own_B"]["F"]["k"], sets["own_B"]["F"]["n"]) == (11, 53)
    assert (sets["own_B"]["U"]["k"], sets["own_B"]["U"]["n"]) == (2, 36)


def test_decoys_never_enter_a_rate():
    spec = sf.round1(decoys={"A": (5, 5, 0), "B": (5, 0, 5), "C": (5, 5, 0)})
    result = run(spec, {"A": sf.PASS, "B": sf.PASS, "C": sf.PASS})
    for entry in result["rate_sets"].values():
        assert entry["F"]["k"] == 0 and entry["U"]["k"] == 0
    assert result["kill_criterion_2"]["k"] == 0


@pytest.mark.parametrize("wrong, fires", [(15, False), (16, True)])
def test_kill2_fires_above_15_only(wrong, fires):
    memo_F = {"A": (14, min(wrong, 14), 0), "B": (8, max(0, wrong - 14), 0), "C": (8, 0, 0)}
    result = run(sf.round1(memo_F=memo_F), {"A": sf.PASS, "B": sf.PASS, "C": sf.PASS})
    assert result["kill_criterion_2"]["k"] == wrong and result["kill_criterion_2"]["n"] == 50
    assert result["kill_criterion_2"]["fires"] is fires and result["answer"]["kill_criterion_2_fires"] is fires
    unclear = {"A": (14, 0, 14), "B": (8, 0, 2), "C": (8, 0, 0)}      # 16 unclears fire it too
    assert run(sf.round1(memo_F=unclear), {"A": sf.PASS, "B": sf.PASS, "C": sf.PASS})["kill_criterion_2"]["fires"]


def test_point_comparisons_are_exact():
    # F_adj exactly 200 passes, and F_adj / R_adj exactly 0.25 passes; a hair under fails.
    over = discount(250, 0, 851, Fraction(1, 5), Fraction(0), Fraction(200), Fraction(1, 4))
    assert over["F_adj"] == 200 and over["R_adj"] == 801 and over["pass"] is False      # 200 / 801 < 1/4
    at = discount(250, 0, 850, Fraction(1, 5), Fraction(0), Fraction(200), Fraction(1, 4))
    assert at["F_adj"] == 200 and at["ratio"] == Fraction(1, 4) and at["pass"] is True
    under = discount(250, 0, 850, Fraction(1, 5) + Fraction(1, 10**12), Fraction(0), Fraction(200), Fraction(1, 4))
    assert under["pass"] is False
    # A case where doubles would round the wrong way: F (1 - 1/3) with F = 300 is exactly 200.
    exact = discount(300, 0, 800, Fraction(1, 3), Fraction(0), Fraction(200), Fraction(1, 4))
    assert exact["F_adj"] == 200 and isinstance(exact["F_adj"], Fraction) and exact["pass"]
    # Through the whole score: pooled r_F = 6/30 = 1/5 and F = 250 gives F_adj exactly 200.
    memo_F = {"A": (14, 4, 0), "B": (8, 1, 0), "C": (8, 1, 0)}
    result = run(sf.round1(memo_F=memo_F), {"A": (250, 0, 550), "B": sf.PASS, "C": sf.PASS})
    point = result["shifts"]["A"]["bands"]["5"]["by_set"]["pooled"]["point"]
    assert point["F_adj"] == 200 and point["pass"]


def test_wilson_uses_z_196():
    k, n = 3, 30
    p = k / n
    z = 1.96
    hi = (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)
    assert wilson(k, n)[1] == hi
    sets = rate_sets(sf.rows(sf.round1(memo_F=F3)), "B")
    assert sets["pooled"]["F"]["wilson"] == list(wilson(3, 30))
    z2 = 1.959964
    other = (p + z2 * z2 / (2 * n) + z2 * math.sqrt(p * (1 - p) / n + z2 * z2 / (4 * n * n))) / (1 + z2 * z2 / n)
    assert sets["pooled"]["F"]["wilson"][1] != other


def test_upper_end_moves_r_f_only():
    memo_U = {"A": (8, 2, 0), "B": (6, 0, 0), "C": (6, 0, 0)}
    result = run(sf.round1(memo_F=F3, memo_U=memo_U), {"A": sf.FLIP, "B": sf.PASS, "C": sf.PASS})
    entry = result["shifts"]["A"]["bands"]["5"]["by_set"]["pooled"]
    F, U, I = sf.FLIP
    r_fu = Fraction(wilson(3, 30)[1])
    assert entry["upper"]["F_adj"] == F * (1 - r_fu)
    assert entry["upper"]["R_adj"] == (F + U + I) - r_fu * F - Fraction(2, 20) * U       # r_U stays at its point
    assert entry["point"]["R_adj"] == (F + U + I) - Fraction(1, 10) * F - Fraction(2, 20) * U


def test_b_passes_only_both_ways_at_each_end():
    # B passes the pooled set but its own set (every B row) fails at the point.
    spec = sf.round1(memo_F=F3, supp=(15, 12, 0, 10, 0, 0))
    result = run(spec, {"A": sf.PASS, "B": (300, 0, 600), "C": sf.PASS})
    b = result["shifts"]["B"]
    assert b["bands"]["5"]["by_set"]["pooled"]["point"]["pass"] and not b["bands"]["5"]["by_set"]["own_B"]["point"]["pass"]
    assert b["verdict_b"] is False and b["flip"] is False
    # Both sets pass at the point and the pooled set fails at the upper end: B flips, and is owed a round.
    spec = sf.round1(memo_F=F3, supp=(15, 0, 0, 10, 0, 0))
    result = run(spec, {"A": sf.PASS, "B": sf.FLIP, "C": sf.PASS})
    sets = result["shifts"]["B"]["bands"]["5"]["by_set"]
    assert sets["pooled"]["point"]["pass"] and not sets["pooled"]["upper"]["pass"]
    assert result["shifts"]["B"]["flip"] and result["owed"] == ["B"]


def test_b_kept_f_adj_is_the_smaller():
    spec = sf.round1(memo_F=F3, supp=(15, 3, 0, 10, 0, 0))
    result = run(spec, {"A": sf.PASS, "B": sf.PASS, "C": sf.PASS})
    b = result["shifts"]["B"]["bands"]["5"]
    pooled, own = b["by_set"]["pooled"]["point"]["F_adj"], b["by_set"]["own_B"]["point"]["F_adj"]
    assert own < pooled and result["shifts"]["B"]["kept_F_adj"] == own
    assert result["shifts"]["A"]["kept_F_adj"] == result["shifts"]["A"]["bands"]["5"]["by_set"]["pooled"]["point"]["F_adj"]


def test_flip_is_pass_at_point_fail_at_upper():
    result = run(sf.round1(memo_F=F3), {"A": sf.FLIP, "B": sf.PASS, "C": sf.FAIL})
    assert [result["shifts"][s]["flip"] for s in "ABC"] == [True, False, False]
    for s in "ABC":
        for v in result["shifts"][s]["bands"]["5"]["by_set"].values():
            assert v["upper"]["F_adj"] <= v["point"]["F_adj"]
            assert not (v["upper"]["pass"] and not v["point"]["pass"])
    assert result["flips"] == ["A"] and result["owed"] == ["A"] and result["answer"]["tiebreak_round_owed"]


def test_round_rows_enter_only_their_shifts_own_set():
    base = sf.round1(memo_F=F3)
    spec = base + [(2, "round2", "C", "F", 30, 30, 0), (2, "round2", "C", "U", 20, 20, 0), (2, "round2", "C", "decoy", 15, 0, 0)]
    before, after = run(base, {"A": sf.FLIP, "B": sf.PASS, "C": sf.FLIP}), run(spec, {"A": sf.FLIP, "B": sf.PASS, "C": sf.FLIP})
    assert after["rate_sets"]["pooled"] == before["rate_sets"]["pooled"]
    assert after["rate_sets"]["own_B"] == before["rate_sets"]["own_B"]
    assert after["kill_criterion_2"] == before["kill_criterion_2"]
    assert (after["rate_sets"]["own_C"]["F"]["k"], after["rate_sets"]["own_C"]["F"]["n"]) == (31, 38)
    assert after["shifts"]["A"] == before["shifts"]["A"]
    assert after["shifts"]["C"]["sets"] == ["pooled", "own_C"] and after["shifts"]["C"]["verdict_b"] is False


def test_no_second_round_for_a_shift():
    spec = sf.round1(memo_F=F3) + [(2, "round2", "A", "F", 30, 3, 0), (2, "round2", "A", "U", 20, 0, 0),
                                   (2, "round2", "A", "decoy", 15, 0, 0)]
    result = run(spec, {"A": sf.FLIP, "B": sf.PASS, "C": sf.PASS})
    assert result["shifts"]["A"]["flip"] and result["shifts"]["A"]["round"] == 2
    assert result["owed"] == [] and not result["answer"]["tiebreak_round_owed"]
    assert result["shifts"]["A"]["verdict_b"] is True               # decided at the point estimates (D7)
    twice = spec + [(3, "round3", "A", "F", 1, 0, 0)]
    with pytest.raises(ScoreError):
        run(twice, {"A": sf.FLIP, "B": sf.PASS, "C": sf.PASS})


def test_two_flips_owe_two_rounds_in_order():
    result = run(sf.round1(memo_F=F3), {"A": sf.PASS, "B": sf.FLIP, "C": sf.FLIP})
    assert result["owed"] == ["B", "C"]
    after = sf.round1(memo_F=F3) + [(2, "round2", "B", "F", 30, 0, 0), (2, "round2", "B", "U", 20, 0, 0)]
    result = run(after, {"A": sf.PASS, "B": sf.FLIP, "C": sf.FLIP})
    assert result["flips"] == ["B", "C"] and result["owed"] == ["C"]


def test_kill2_owes_no_round():
    memo_F = {"A": (14, 14, 0), "B": (8, 2, 0), "C": (8, 0, 0)}
    result = run(sf.round1(memo_F=memo_F), {"A": (100000, 0, 1000), "B": sf.PASS, "C": sf.PASS})
    assert result["kill_criterion_2"]["fires"]
    assert result["owed"] == [] and result["answer"] == {"kill_criterion_2_fires": True, "tiebreak_round_owed": False}


def test_empty_own_stratum_takes_pooled():
    spec = sf.round1(memo_F=F3, memo_U={"A": (10, 1, 0), "B": (0, 0, 0), "C": (10, 0, 0)}, supp=(15, 0, 0, 0, 0, 0))
    sets = rate_sets(sf.rows(spec), "B")
    assert sets["own_B"]["U"]["from_pooled"] and sets["own_B"]["U"]["k"] == sets["pooled"]["U"]["k"]
    assert sets["own_B"]["U"]["wilson"] == sets["pooled"]["U"]["wilson"]
    assert not sets["own_B"]["F"]["from_pooled"]
    # An empty pooled stratum has rate 0 and no interval.
    empty = rate_sets(sf.rows(sf.round1(memo_U={"A": (0, 0, 0), "B": (0, 0, 0), "C": (0, 0, 0)}, supp=(15, 0, 0, 0, 0, 0))), "B")
    assert empty["pooled"]["U"]["rate"] == 0 and empty["pooled"]["U"]["empty"] and empty["own_B"]["U"]["from_pooled"]


def planted(rng: random.Random):
    """A random study: round 1 with random errors and unclears, random tie-break rounds, random counts."""
    quiet = rng.random() < 0.5                       # half the studies have few errors, so rounds are owed

    def cell(n):
        wrong = rng.randint(0, n // 6 if quiet else n)
        return (n, wrong, rng.randint(0, min(1, n - wrong) if quiet else n - wrong))
    memo_F = {s: cell(n) for s, n in zip("ABC", (14, 8, 8))}
    memo_U = {s: cell(rng.randint(0, 10)) for s in "ABC"}
    spec = sf.round1(memo_F=memo_F, memo_U=memo_U, supp=(*cell(rng.randint(0, 15)), *cell(rng.randint(0, 10))))
    for n, shift in enumerate(rng.sample("ABC", rng.randint(0, 3)), start=2):
        spec += [(n, f"round{n}", shift, "F", *cell(rng.randint(0, 30))), (n, f"round{n}", shift, "U", *cell(rng.randint(0, 20)))]
    per_shift = {s: (rng.choice([0, 150, 200, 250, 300, 600, 2000]), rng.randint(0, 300), rng.randint(0, 1500)) for s in "ABC"}
    return spec, per_shift


def test_second_implementation_agrees():
    rng = random.Random(20261026)
    flips = owed = kills = 0
    for _ in range(400):
        spec, per_shift = planted(rng)
        rows, counts = sf.rows(spec), sf.counts(per_shift)
        primary = score(rows, counts, CFG)
        assert disagreements(flatten(primary), independent_score(rows, counts, CFG)) == []
        flips += bool(primary["flips"])
        owed += bool(primary["owed"])
        kills += primary["kill_criterion_2"]["fires"]
    assert flips and owed and kills                 # the planted studies reach every branch
    # A planted disagreement is caught.
    rows, counts = sf.rows(sf.round1(memo_F=F3)), sf.counts({"A": sf.FLIP, "B": sf.PASS, "C": sf.PASS})
    flat = flatten(score(rows, counts, CFG))
    flat["shift.A.flip"] = False
    assert disagreements(flat, independent_score(rows, counts, CFG)) == ["shift.A.flip"]
