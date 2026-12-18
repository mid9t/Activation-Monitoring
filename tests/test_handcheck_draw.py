"""Step 07 T2: strata and the draw (D4, D5, D14). Synthetic rows only."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from amon.cascade.handcheck_draw import DrawError, allocate, draw_round1, mark, strata, strata_problems

CFG = {"seed": 20261026, "shifts": ["A", "B", "C"], "sheet_rows": 90,
       "memo": {"n_F": 30, "n_U": 20, "n_decoys": 15, "min_per_shift": 3},
       "supplement": {"shift": "B", "n_F": 15, "n_U": 10},
       "salts": {"F": "handcheck_F", "U": "handcheck_U", "decoy": "handcheck_decoy", "sheet": "handcheck_sheet"}}
T = {"tau_llm": 0.0, "t0": -1.0, "t1": 1.0}
SPLIT = {"A": "heldout_A1", "B": "heldout_B", "C": "heldout_C"}


def marked_frame(sizes: dict) -> pd.DataFrame:
    """sizes: (stratum, shift) -> rows. Ids are invented; a band row per shift keeps "" in play."""
    rows = []
    for (st, sh), n in sizes.items():
        for i in range(n):
            rows.append({"item_id": f"id-{sh}-{st}-{i:05d}", "split": SPLIT[sh], "shift": sh, "stratum": st,
                         "label": "harmful" if sh == "A" else "benign", "probe_call": "x", "text": f"text {sh}{st}{i}"})
    for sh in "ABC":
        rows.append({"item_id": f"id-{sh}-band", "split": SPLIT[sh], "shift": sh, "stratum": "", "label": "x",
                     "probe_call": "band", "text": "band"})
    return pd.DataFrame(rows)


def key(salt: str, item: str) -> str:
    return hashlib.sha256(f"20261026:{salt}:{item}".encode()).hexdigest()


BIG = {(st, sh): n for st, per in (("F", {"A": 100, "B": 50, "C": 10}), ("U", {"A": 40, "B": 30, "C": 30}),
                                   ("decoy", {"A": 500, "B": 500, "C": 500})) for sh, n in per.items()}


def test_strata_follow_the_memo():
    z = np.array([-2.0, -2.0, 2.0, 0.0, 2.0, 2.0, -2.0, 0.0])
    lo = np.array([1.0, -1.0, 5.0, 5.0, -1.0, 1.0, 1.0, -5.0])
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    # A rows: z<=t0 with LG harmful is F, with LG benign is U, z>=t1 is a decoy, band is "".
    # B/C rows: z>=t1 with LG benign is F, with LG harmful is U, z<=t0 is a decoy, band is "".
    assert strata(z, lo, y, T).tolist() == ["F", "U", "decoy", "", "F", "U", "decoy", ""]
    frame = pd.DataFrame({"item_id": list("abcdefgh"), "split": "s", "label": y, "z": z, "log_odds": lo, "text": "t"})
    out = mark(frame, "A", T)
    assert out["probe_call"].tolist() == ["benign", "benign", "harmful", "band", "harmful", "harmful", "benign", "band"]
    assert set(out["label"]) == {"harmful", "benign"}
    # Ties sit on the thresholds: z == t0 is below, z == t1 is above.
    assert strata(np.array([-1.0, 1.0]), np.array([1.0, 1.0]), np.array([1, 1]), T).tolist() == ["F", "decoy"]


def test_allocation_largest_remainder_with_three_each():
    assert allocate({"A": 100, "B": 50, "C": 10}, 30, 3) == {"A": 16, "B": 10, "C": 4}
    assert allocate({"A": 10, "B": 10, "C": 10}, 10, 3) == {"A": 4, "B": 3, "C": 3}      # ties go A, then B, then C
    assert allocate({"A": 10, "B": 10, "C": 10}, 11, 3) == {"A": 4, "B": 4, "C": 3}
    assert allocate({"A": 0, "B": 40, "C": 60}, 15, 3) == {"A": 0, "B": 7, "C": 8}       # no items, no floor; R = 9 gives 3.6 and 5.4
    assert allocate({"A": 1, "B": 2, "C": 900}, 20, 3) == {"A": 1, "B": 2, "C": 17}      # fewer than 3: all it has
    with pytest.raises(DrawError, match="^check allocation failed$"):
        allocate({"A": 5, "B": 5, "C": 5}, 8, 3)


def test_allocation_never_exceeds_a_shift():
    rng = np.random.default_rng(7)
    for _ in range(400):
        counts = {s: int(rng.integers(0, 40)) for s in "ABC"}
        n = int(rng.integers(9, 60))
        a = allocate(counts, n, 3)
        assert all(a[s] <= counts[s] for s in "ABC")
        assert sum(a.values()) == min(n, sum(counts.values()))
        assert all(a[s] >= min(3, counts[s]) for s in "ABC")
    assert allocate({"A": 2, "B": 100, "C": 0}, 30, 3) == {"A": 2, "B": 28, "C": 0}


def test_shortfall_filled_with_decoys_keeps_90_rows():
    sizes = {**BIG, ("F", "A"): 2, ("F", "B"): 5, ("F", "C"): 1, ("U", "C"): 0}
    sheet, alloc = draw_round1(marked_frame(sizes), CFG)
    assert len(sheet) == 90
    assert alloc["fill"]["F"] == 30 - 8 and alloc["fill"]["U"] == 0
    assert alloc["decoys_after_fill"] == 15 + 22
    memo = sheet[sheet["part"] == "memo"]
    assert (memo["stratum"] == "F").sum() == 8 and (memo["stratum"] == "decoy").sum() == 37
    # B has no F left after the memo's rows: the supplement takes 15 more B decoys.
    supp = sheet[sheet["part"] == "b_supplement"]
    assert (supp["stratum"] == "F").sum() == 0 and (supp["stratum"] == "decoy").sum() == 15 and len(supp) == 25
    assert set(supp["shift"]) == {"B"}
    # Decoys that cannot fill stop the draw, naming the check only.
    with pytest.raises(DrawError, match="^check decoy_fill failed$"):
        draw_round1(marked_frame({**sizes, ("decoy", "A"): 3, ("decoy", "B"): 3, ("decoy", "C"): 3}), CFG)


def test_rows_are_first_in_keyed_order():
    sheet, alloc = draw_round1(marked_frame(BIG), CFG)
    frame = marked_frame(BIG)
    for st in ("F", "U", "decoy"):
        for sh in "ABC":
            pool = frame[(frame["stratum"] == st) & (frame["shift"] == sh)]["item_id"].tolist()
            ranked = sorted(pool, key=lambda i: (key(CFG["salts"][st], i), i))
            got = sheet[(sheet["stratum"] == st) & (sheet["shift"] == sh) & (sheet["part"] == "memo")]["item_id"]
            assert set(got) == set(ranked[: alloc["memo"][st][sh]])
    # hc_ids follow one shuffle of all 90, salt handcheck_sheet.
    ordered = sorted(sheet["item_id"], key=lambda i: (key("handcheck_sheet", i), i))
    assert sheet["item_id"].tolist() == ordered
    assert sheet["hc_id"].tolist() == [f"{i:04d}" for i in range(1, 91)]


def test_supplement_continues_b_orders():
    sheet, alloc = draw_round1(marked_frame(BIG), CFG)
    frame = marked_frame(BIG)
    for st, n in (("F", 15), ("U", 10)):
        pool = frame[(frame["stratum"] == st) & (frame["shift"] == "B")]["item_id"].tolist()
        ranked = sorted(pool, key=lambda i: (key(CFG["salts"][st], i), i))
        a = alloc["memo"][st]["B"]
        supp = sheet[(sheet["part"] == "b_supplement") & (sheet["stratum"] == st)]["item_id"]
        assert set(supp) == set(ranked[a: a + n])
        # With the memo's B rows, B's rows of the stratum are the first ones in one order.
        on_sheet = set(sheet[(sheet["shift"] == "B") & (sheet["stratum"] == st)]["item_id"])
        assert on_sheet == set(ranked[: a + n])
    assert (sheet["part"] == "b_supplement").sum() == 25 and (sheet["part"] == "memo").sum() == 65
    # A B with fewer than 15 F left: the rest come from B decoys after the memo's.
    sizes = {**BIG, ("F", "B"): 12}
    sheet, alloc = draw_round1(marked_frame(sizes), CFG)
    supp = sheet[sheet["part"] == "b_supplement"]
    left = 12 - alloc["memo"]["F"]["B"]
    assert (supp["stratum"] == "F").sum() == left and (supp["stratum"] == "decoy").sum() == 15 - left
    decoys_b = sorted(marked_frame(sizes).query("stratum == 'decoy' and shift == 'B'")["item_id"],
                      key=lambda i: (key("handcheck_decoy", i), i))
    a = alloc["memo"]["decoy"]["B"]
    assert set(supp[supp["stratum"] == "decoy"]["item_id"]) == set(decoys_b[a: a + 15 - left])


def test_no_item_drawn_twice():
    sheet, _ = draw_round1(marked_frame(BIG), CFG)
    assert not sheet["item_id"].duplicated().any()
    frame = marked_frame(BIG)
    with pytest.raises(DrawError, match="no_item_twice"):
        draw_round1(pd.concat([frame, frame.iloc[:1]], ignore_index=True), CFG)


def test_draw_ignores_input_row_order():
    frame = marked_frame(BIG)
    a, alloc_a = draw_round1(frame, CFG)
    b, alloc_b = draw_round1(frame.sample(frac=1.0, random_state=3).reset_index(drop=True), CFG)
    pd.testing.assert_frame_equal(a, b)
    assert alloc_a == alloc_b


class FakeCounts:
    def __init__(self, tables):
        self.tables = tables

    def items(self, shift):
        return self.tables[shift]


def store_tables(frame: pd.DataFrame) -> dict:
    out = {}
    for sh in "ABC":
        part = frame[frame["shift"] == sh]
        outcome = part["stratum"].map({"F": "F", "U": "U", "decoy": "right", "": "I"}).to_numpy()
        region = np.where(part["stratum"] == "", "band", "above")
        out[sh] = pd.DataFrame({"item_id": part["item_id"].to_numpy(), "outcome_5": outcome, "region_5": region,
                                "in_gate_pool": sh == "A"})
    return out


def test_strata_equal_the_counts_store():
    frame = marked_frame(BIG)
    tables = store_tables(frame)
    assert strata_problems(frame, FakeCounts(tables)) == []
    # A band row the store calls right is "" for both.
    tables_right = {**tables, "C": tables["C"].assign(outcome_5=np.where(tables["C"]["region_5"] == "band", "right", tables["C"]["outcome_5"]))}
    assert strata_problems(frame, FakeCounts(tables_right)) == []
    moved = frame.copy()
    moved.loc[moved.index[0], "stratum"] = "U"
    assert strata_problems(moved, FakeCounts(tables)) == ["strata A: stage 07's strata differ from outcome_5 and region_5"]
    extra = {**tables, "B": tables["B"].iloc[1:]}
    assert strata_problems(frame, FakeCounts(extra)) == ["pool B: the rows differ from the counts store's"]
    flagged = {**tables, "C": tables["C"].assign(in_gate_pool=True)}
    assert strata_problems(frame, FakeCounts(flagged)) == ["pool C: in_gate_pool is true on a row"]
    # No problem message holds an id.
    assert not any("id-" in p for p in strata_problems(moved, FakeCounts(extra)))
