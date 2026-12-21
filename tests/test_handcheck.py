"""Hand-check allocation and the round 1 draw."""

import pandas as pd

from amon.cascade.handcheck_draw import allocate, draw_round1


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
