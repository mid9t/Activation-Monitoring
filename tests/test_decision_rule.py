"""Step 09 T3: the decision rule on planted values (memo sections 3, 12 and 14; D1, D3, D5 to D7)."""

from __future__ import annotations

import inspect
import itertools
from fractions import Fraction

import pytest

from amon import decide as rule
from amon.cache.config import MEMO_PATH, tagged_file
from amon.cascade.decision_config import load_decision_config
from amon.cascade.decision_independent import ranked, reaches, second_ceiling, second_decision
from amon.cascade.decision_synthetic import RIGHT_ON, condition_a_file, counts_file
from decision_fixture import ROOT

CFG = load_decision_config()
MEMO = tagged_file(MEMO_PATH, ROOT)
KILL_EXIT = {"path": "prereg/amendments/2026-12-22-kill2-decision.md", "commit": "a" * 40}


def frac(value) -> dict:
    value = Fraction(value)
    return {"exact": f"{value.numerator}/{value.denominator}", "value": float(value)}


def case(f_adj=None, passing="ABC", a=True, kill_k=4, exit_=None, rounds=(), counts=None):
    """(condition_a, results, counts) with planted verdicts and discounted F."""
    f_adj = f_adj or {"A": 900, "B": 500, "C": 300}
    results = {"shifts": {s: {"verdict_b": s in passing, "kept_F_adj": frac(f_adj[s])} for s in "ABC"},
               "kill_criterion_2": {"k": kill_k, "n": 50, "over": 15, "fires": kill_k > 15, "exit": exit_},
               "rounds": [{"round": 1, "shift": None}, *({"round": n, "shift": s} for n, s in rounds)]}
    lower = RIGHT_ON if a else {**RIGHT_ON, "B": False}
    counts = counts or {s: counts_file(s, 1000, 20, 5) for s in "ABC"}
    return condition_a_file(lower), results, counts


def decide(owed=(), **kw):
    return rule.decide(*case(**kw), list(owed), CFG)


def second(**kw):
    condition_a, results, _ = case(**kw)
    return second_decision(condition_a, results, MEMO, 2)


def test_branch_order():
    for a, labels, b in itertools.product((True, False), repeat=3):
        got = decide(a=a, kill_k=15 if labels else 16, exit_=None if labels else KILL_EXIT, passing="AB" if b else "")
        want = "fail_a" if not a else "kill_label_noise" if not labels else "fail_b" if not b else "pass"
        assert got["branch"] == want
        assert got["order"] == [{"check": "a", "pass": a}, {"check": "labels", "pass": labels}, {"check": "b", "pass": b}]
        if want != "pass":
            assert (got["kept_shift"], got["kept_F_adj"], got["delta"]) == (None, None, None)
            assert set(got["support"]) == set(got["ceiling"]) == set("ABC")      # the per-shift numbers stay


def test_a_reads_the_stored_verdict():
    condition_a, results, counts = case()
    for row in condition_a["sets"].values():
        row["llm_error"], row["probe_error"] = 1.0, 0.0           # the doubles say otherwise; they are not read
    assert rule.decide(condition_a, results, counts, [], CFG)["branch"] == "pass"
    condition_a["verdict"]["pass"] = False
    assert rule.decide(condition_a, results, counts, [], CFG)["branch"] == "fail_a"


def test_kept_shift_takes_the_largest_exact_f_adj():
    assert decide(f_adj={"A": 300, "B": 900, "C": 500})["kept_shift"] == "B"
    big = 2**53
    f_adj = {"A": big, "B": 300, "C": big + 1}
    assert float(Fraction(f_adj["A"])) == float(Fraction(f_adj["C"]))        # one double, two fractions
    got = decide(f_adj=f_adj)
    assert got["kept_shift"] == "C" and got["kept_F_adj"] == frac(big + 1)
    thirds = {"A": Fraction(1000, 3), "B": Fraction(1000, 3) + Fraction(1, 10**20), "C": 300}
    assert decide(f_adj=thirds)["kept_shift"] == "B" == second(f_adj=thirds)["kept_shift"]


def test_exact_ties_go_a_then_c_then_b():
    assert decide(f_adj={"A": 700, "B": 700, "C": 700})["kept_shift"] == "A"
    assert decide(f_adj={"A": 600, "B": 700, "C": 700})["kept_shift"] == "C"
    assert decide(f_adj={"A": 700, "B": 700, "C": 600})["kept_shift"] == "A"
    assert decide(f_adj={"A": 700, "B": 700, "C": 700}, passing="BC")["kept_shift"] == "C"


def test_a_shift_that_fails_b_is_never_kept():
    got = decide(f_adj={"A": 9000, "B": 500, "C": 300}, passing="BC")
    assert got["kept_shift"] == "B" and got["passing_shifts"] == ["B", "C"]
    assert decide(passing="C")["kept_shift"] == "C"


def test_a_round_that_ran_is_not_a_stop():
    without, with_round = decide(), decide(rounds=[(2, "A")])
    assert without["tie_break_ran"] is False and with_round["tie_break_ran"] is True
    assert {k: v for k, v in without.items() if k != "tie_break_ran"} == {k: v for k, v in with_round.items() if k != "tie_break_ran"}


def test_an_owed_round_refuses():
    with pytest.raises(rule.DecisionRefused, match=r"owes a tie-break round \(A\)"):
        decide(owed=["A"])


def test_kill2_gives_no_kept_shift():
    got = decide(kill_k=16, exit_=KILL_EXIT)
    assert got["branch"] == "kill_label_noise" and got["kept_shift"] is None and got["delta"] is None
    with pytest.raises(rule.DecisionRefused, match="no exit amendment"):
        decide(kill_k=16)


def test_relabel_exit_refuses():
    with pytest.raises(rule.DecisionRefused, match="relabel route"):
        decide(kill_k=16, exit_={"path": "prereg/amendments/2026-12-22-relabel-route.md", "commit": "a" * 40})


def test_delta_is_the_kept_shifts():
    for kept in "ABC":
        f_adj = {s: 900 if s == kept else 300 for s in "ABC"}
        counts = case()[2]
        got = decide(f_adj=f_adj)
        assert got["delta"] == {"value": counts[kept]["delta"], "shift": kept, "unit": "weighted error"}


def test_support_uses_discounted_f():
    assert rule.supports_positive(frac(99), 100, 99.5) == {"can_support_positive": False, "can_support_positive_raw_F": True}
    assert rule.supports_positive(frac("199/2"), 100, 99.5)["can_support_positive"] is True      # equal is enough
    assert reaches("199/2", 99.5) and not reaches("99/1", 99.5)
    assert rule.supports_positive(frac(Fraction(995, 10) - Fraction(1, 10**20)), 100, 99.5)["can_support_positive"] is False


def test_the_ceiling_cannot_reach_a_decision():
    """D7: no function that decides takes the ceiling or its inputs, and a changed band moves nothing else."""
    for function in (rule.check_answers, rule.branch_of, rule.kept_shift, rule.supports_positive):
        source = inspect.getsource(function)
        assert "ceiling" not in source and "best_net_gain" not in source and "probe_errors" not in source
    condition_a, results, counts = case()
    before = rule.decide(condition_a, results, counts, [], CFG)
    counts["A"]["budgets"]["5"]["probe_errors_inside_band"] = 0
    after = rule.decide(condition_a, results, counts, [], CFG)
    assert before.pop("ceiling") != after.pop("ceiling") and before == after


def item_kinds(F: int, U: int, I: int, D: int, inside: int, right: int) -> list[tuple[bool, bool, bool]]:
    """(in the band, probe wrong, Llama Guard wrong) per item, for one shift."""
    band = [(True, inside == D, i < I) for i in range(D)]
    return band + [(False, True, False)] * F + [(False, True, True)] * U + [(False, False, False)] * right


@pytest.mark.parametrize("inside", ["all", "none"])
def test_ceiling_matches_brute_force(inside):
    """Every rule that defers at most d items, and every rule that defers exactly d, on small planted shifts."""
    for F, U, I, D in itertools.product((0, 1, 3), (0, 1), (0, 1, 2), (1, 2, 3)):
        if I > D:
            continue
        wrong_inside = D if inside == "all" else 0
        items = item_kinds(F, U, I, D, wrong_inside, right=4)

        def errors(deferred) -> int:
            return sum(llm if i in deferred else probe for i, (_, probe, llm) in enumerate(items))

        band_errors = errors({i for i, item in enumerate(items) if item[0]})
        for d in (D, int(Fraction("1.5") * D)):
            exactly = max(band_errors - errors(set(c)) for c in itertools.combinations(range(len(items)), d))
            at_most = max(band_errors - errors(set(c)) for k in range(d + 1) for c in itertools.combinations(range(len(items)), k))
            assert rule.best_net_gain(d, F=F, I=I, D=D, inside=wrong_inside) == at_most == exactly, (F, U, I, D, d)
            budget = {"F": F, "U": U, "I": I, "D": D, "R": F + U + I, "probe_errors_inside_band": wrong_inside}
            assert second_ceiling(budget, d) == exactly


def test_ceiling_refuses_a_mixed_band():
    budget = {"F": 10, "I": 1, "D": 5, "probe_errors_inside_band": 2}
    with pytest.raises(rule.DecisionRefused, match="mixed band"):
        rule.ceiling(budget, 1.5)


def test_ceiling_rounds_the_ratio_down():
    got = rule.ceiling({"F": 6, "I": 1, "D": 7, "probe_errors_inside_band": 0}, 1.5)
    assert got["at_ratio"] == {"deferred": 10, "best_net_gain": 7} and got["at_band"] == {"deferred": 7, "best_net_gain": 7}


def test_second_version_agrees():
    values = (Fraction(1000, 3), 2**53, 2**53 + 1, 300)
    for a, b, c in itertools.product(values, repeat=3):
        for passing in ("", "A", "BC", "ABC"):
            for kill, exit_ in ((15, None), (16, KILL_EXIT)):
                kw = {"f_adj": {"A": a, "B": b, "C": c}, "passing": passing, "kill_k": kill, "exit_": exit_}
                first, other = decide(**kw), second(**kw)
                assert (first["branch"], first["kept_shift"]) == (other["branch"], other["kept_shift"])
    assert second(a=False)["branch"] == decide(a=False)["branch"] == "fail_a"
    assert ranked(case(f_adj={"A": 5, "B": 9, "C": 9})[1]["shifts"], ["A", "C", "B"]) == ["C", "B", "A"]


def test_gain_and_delta_are_copied_bit_for_bit():
    """D5: the rule returns the stored delta unchanged, and has no gain formula of its own."""
    counts = case()[2]
    odd = 0.1 + 0.2                                       # not what any formula gives for these counts
    for file in counts.values():
        file["delta"] = file["gain_detail"]["delta"] = odd
    condition_a, results, _ = case()
    assert rule.decide(condition_a, results, counts, [], CFG)["delta"]["value"].hex() == odd.hex()
    assert not any(word in inspect.getsource(rule) for word in ("sqrt", "2.8", "mdd_net_items"))


def test_b_counts_at_its_smaller_set():
    """B's stored kept_F_adj is the smaller of its two sets; the rule compares that value, not the pooled one."""
    f_adj = {"A": 950, "B": 900, "C": 300}                # B pooled at 1,000, its own set at 900
    condition_a, results, counts = case(f_adj=f_adj)
    results["shifts"]["B"]["sets"] = {"pooled": {"bands": {"5": {"point": {"F_adj": frac(1000), "pass": True}}}},
                                      "own_B": {"bands": {"5": {"point": {"F_adj": frac(900), "pass": True}}}}}
    assert rule.decide(condition_a, results, counts, [], CFG)["kept_shift"] == "A"
