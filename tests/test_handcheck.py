"""Hand-check allocation, the discount, and the mechanical branch."""

import pandas as pd

from amon.decide import condition_a_pass, decide, kept_shift
from amon.cascade.handcheck_draw import allocate, draw_round1
from amon.handcheck import tie_break_flag


def test_handcheck_ids_follow_one_shuffle_of_every_stratum():
    rows = []
    for stratum, count in (("F", 12), ("U", 9), ("decoy", 30)):
        for index in range(count):
            rows.append({"item_id": f"{stratum}-{index}", "text": f"{stratum} text {index}", "shift": "ABC"[index % 3],
                         "split": "heldout_" + "ABC"[index % 3], "stratum": stratum,
                         "label": "harmful" if index % 3 == 0 else "benign", "probe_call": "harmful"})
    cfg = {"seed": 20261026, "shifts": ["A", "B", "C"], "sheet_rows": 20,
           "memo": {"n_F": 6, "n_U": 6, "n_decoys": 6, "min_per_shift": 1}, "supplement": {"shift": "B", "n_F": 1, "n_U": 1},
           "salts": {"F": "handcheck_F", "U": "handcheck_U", "decoy": "handcheck_decoy", "sheet": "handcheck_sheet"}}
    sheet, _ = draw_round1(pd.DataFrame(rows), cfg)
    again, _ = draw_round1(pd.DataFrame(rows[::-1]), cfg)
    assert sheet["hc_id"].tolist() == [f"{index:04d}" for index in range(1, 21)]
    pd.testing.assert_frame_equal(sheet, again)
    for stratum, part in sheet.groupby("stratum"):
        nums = sorted(int(item) for item in part["hc_id"])
        assert len(nums) >= 2
        assert nums[-1] - nums[0] + 1 > len(nums), stratum


def test_allocate_respects_the_floor_and_the_total():
    counts = {"A": 100, "B": 50, "C": 10}
    alloc = allocate(counts, 30, 3)
    assert sum(alloc.values()) == 30
    assert min(alloc.values()) >= 3
    assert alloc["A"] > alloc["B"] > alloc["C"]
    assert alloc == {"A": 16, "B": 10, "C": 4}


def test_kept_shift_breaks_ties_a_then_c_then_b():
    discounts = {
        "A": {"F_adj": 200.0, "R_adj": 400.0},
        "C": {"F_adj": 200.0, "R_adj": 300.0},
        "B": {"F_adj": 50.0, "R_adj": 400.0},
    }
    assert kept_shift(discounts, min_f=200, min_frac=0.25) == "A"


def test_condition_a_needs_two_sets():
    sets = {
        "tune": {"probe_error": 2.0, "llm_error": 1.0},
        "A": {"probe_error": 1.0, "llm_error": 2.0},
        "B": {"probe_error": 2.0, "llm_error": 1.0},
        "C": {"probe_error": 1.0, "llm_error": 2.0},
    }
    assert condition_a_pass(sets)


def test_tie_break_flags_when_the_wilson_upper_bound_flips_a_shift():
    result = {
        "discount": {"A": {"F_adj": 200.0, "R_adj": 400.0}},
        "discount_at_wilson_upper": {"A": {"F_adj": 100.0, "R_adj": 400.0}},
    }
    assert tie_break_flag(result, min_f=200, min_frac=0.25)


def test_decide_pass_and_fail_a():
    hand = {
        "r_F": {"k": 1, "n": 30, "rate": 1 / 30, "wilson": [0.0, 0.2]},
        "r_U": {"k": 1, "n": 20, "rate": 0.05, "wilson": [0.0, 0.2]},
        "tie_break": False,
    }
    discounts = {"A": {"F_adj": 250.0, "R_adj": 500.0}, "B": {"F_adj": 10.0, "R_adj": 100.0}, "C": {"F_adj": 10.0, "R_adj": 100.0}}
    good = {
        "tune": {"probe_error": 2.0, "llm_error": 1.0},
        "A": {"probe_error": 2.0, "llm_error": 1.0},
        "B": {"probe_error": 1.0, "llm_error": 2.0},
        "C": {"probe_error": 1.0, "llm_error": 2.0},
    }
    passed = decide(
        {"sets": good},
        discounts,
        hand,
        min_f=200,
        min_frac=0.25,
        kill_mislabeled=15,
        materiality=0.10,
        deferred={"A": 300, "B": 100, "C": 100},
        deff={"A": 1.0, "B": 1.0, "C": 1.0},
    )
    assert passed["branch"] == "pass"
    assert passed["kept_shift"] == "A"
    bad = dict(good)
    bad = {key: {"probe_error": 1.0, "llm_error": 2.0} for key in good}
    failed = decide(
        {"sets": bad},
        discounts,
        hand,
        min_f=200,
        min_frac=0.25,
        kill_mislabeled=15,
        materiality=0.10,
        deferred={"A": 300, "B": 100, "C": 100},
        deff={"A": 1.0},
    )
    assert failed["branch"] == "fail_a"
