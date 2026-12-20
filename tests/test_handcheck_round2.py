"""Step 07: the tie-break round's draw (D13; rules amendment section 5) and the amendment names. Synthetic only."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from amon.cascade.handcheck_config import amendment_re, load_handcheck_config
from amon.cascade.handcheck_draw import DrawError, draw_round1, draw_round2, draw_tiebreak, keyed
from amon.cascade.handcheck_verify import independent_round2

ROOT = Path(__file__).resolve().parents[1]
SPLIT = {"A": "heldout_A1", "B": "heldout_B", "C": "heldout_C"}


@pytest.fixture(scope="module")
def cfg():
    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/amon-data-unused"}):
        return load_handcheck_config(ROOT / "configs" / "handcheck.yaml")


def marked(sizes: dict | None = None) -> pd.DataFrame:
    """Invented rows: sizes[(shift, stratum)] rows each, default 200, plus band rows that are never drawn."""
    rows = []
    for sh in ("A", "B", "C"):
        for st in ("F", "U", "decoy", ""):
            for i in range((sizes or {}).get((sh, st), 200)):
                rows.append({"item_id": f"{sh}{st or 'band'}{i:04d}", "split": SPLIT[sh], "shift": sh, "stratum": st,
                             "label": "harmful" if sh == "A" else "benign", "probe_call": "benign", "text": f"t {i}"})
    return pd.DataFrame(rows)


def round1_ids(frame, cfg) -> set:
    sheet, _ = draw_round1(frame, cfg)
    return set(sheet["item_id"])


def test_round2_continues_after_every_row_on_a_sheet(cfg):
    frame = marked()
    on_sheet = round1_ids(frame, cfg)
    for shift in ("A", "B", "C"):
        sheet, allocation = draw_round2(frame, cfg, shift, on_sheet)
        assert len(sheet) == 65 and set(sheet["shift"]) == {shift} and set(sheet["part"]) == {"round2"}
        assert set(sheet["round"]) == {2} and not set(sheet["item_id"]) & on_sheet
        assert sheet["hc_id"].tolist() == [f"{i:04d}" for i in range(101, 166)]
        for st, n in (("F", 30), ("U", 20), ("decoy", 15)):
            order = keyed(frame[(frame["shift"] == shift) & (frame["stratum"] == st)], cfg["salts"][st], int(cfg["seed"]))
            ids = order["item_id"].tolist()
            last = max(i for i, item in enumerate(ids) if item in on_sheet)
            assert set(sheet.loc[sheet["stratum"] == st, "item_id"]) == set(ids[last + 1: last + 1 + n])
        assert allocation["taken"] == {"F": 30, "U": 20, "decoy": 15} and allocation["fill"] == {"F": 0, "U": 0}


def test_round2_starts_after_the_last_drawn_row_not_at_the_first_gap(cfg):
    frame = marked()
    order = keyed(frame[(frame["shift"] == "C") & (frame["stratum"] == "F")], cfg["salts"]["F"], int(cfg["seed"]))
    ids = order["item_id"].tolist()
    on_sheet = {ids[0], ids[5]}                         # a gap at 1 to 4: those rows stay passed over
    sheet, _ = draw_round2(frame, cfg, "C", on_sheet)
    assert set(sheet.loc[sheet["stratum"] == "F", "item_id"]) == set(ids[6:36])


def test_round2_shortfall_is_filled_with_that_shifts_decoys(cfg):
    frame = marked({("C", "F"): 12, ("C", "U"): 5})
    on_sheet = round1_ids(frame, cfg)
    sheet, allocation = draw_round2(frame, cfg, "C", on_sheet)
    left_F = 12 - len(on_sheet & set(frame.loc[(frame["shift"] == "C") & (frame["stratum"] == "F"), "item_id"]))
    assert len(sheet) == 65 and set(sheet["shift"]) == {"C"}
    assert allocation["taken"]["F"] <= left_F and allocation["fill"]["F"] == 30 - allocation["taken"]["F"]
    assert allocation["taken"]["decoy"] == 15 + allocation["fill"]["F"] + allocation["fill"]["U"]


def test_round2_refuses_when_the_decoys_cannot_fill(cfg):
    frame = marked({("C", "F"): 4, ("C", "U"): 4, ("C", "decoy"): 30})
    with pytest.raises(DrawError, match="^check decoy_fill failed$"):
        draw_round2(frame, cfg, "C", set())


def test_round2_refuses_a_shift_that_is_not_listed(cfg):
    with pytest.raises(DrawError, match="^check tiebreak_record failed$"):
        draw_round2(marked(), cfg, "D", set())


def test_round2_has_its_own_shuffle(cfg):
    frame = marked()
    sheet, _ = draw_round2(frame, cfg, "B", round1_ids(frame, cfg))
    ids = sheet["item_id"].tolist()
    assert ids == keyed(sheet[["item_id"]], cfg["salts"]["sheet_round2"], int(cfg["seed"]))["item_id"].tolist()
    assert ids != keyed(sheet[["item_id"]], cfg["salts"]["sheet"], int(cfg["seed"]))["item_id"].tolist()


@pytest.mark.parametrize("sizes", [None, {("A", "F"): 9}, {("B", "U"): 3, ("B", "F"): 40}, {("C", "decoy"): 90}])
def test_round2_second_implementation_agrees(cfg, sizes):
    frame = marked(sizes)
    on_sheet = round1_ids(frame, cfg)
    for shift in ("A", "B", "C"):
        try:
            sheet, allocation = draw_round2(frame, cfg, shift, on_sheet)
        except DrawError:
            continue
        chosen, alloc2 = independent_round2(frame, cfg, shift, on_sheet)
        assert alloc2 == allocation
        assert {r.item_id: (r.part, r.stratum, r.shift) for r in sheet.itertuples()} == chosen


def test_round2_ignores_input_row_order(cfg):
    frame = marked()
    on_sheet = round1_ids(frame, cfg)
    a, _ = draw_round2(frame, cfg, "A", on_sheet)
    b, _ = draw_round2(frame.sample(frac=1.0, random_state=0), cfg, "A", on_sheet)
    assert a["item_id"].tolist() == b["item_id"].tolist()


# --- rounds 3 and 4 (step 08's D8) ------------------------------------------------------------------------------------


def test_round3_continues_after_both_earlier_sheets(cfg):
    frame = marked()
    on1 = round1_ids(frame, cfg)
    round2, _ = draw_tiebreak(frame, cfg, "C", on1, 2)
    on_sheet = on1 | set(round2["item_id"])
    sheet, allocation = draw_tiebreak(frame, cfg, "C", on_sheet, 3)
    assert len(sheet) == 65 and set(sheet["part"]) == {"round3"} and set(sheet["round"]) == {3}
    assert sheet["hc_id"].tolist() == [f"{i:04d}" for i in range(201, 266)] and not set(sheet["item_id"]) & on_sheet
    for st, n in (("F", 30), ("U", 20), ("decoy", 15)):
        ids = keyed(frame[(frame["shift"] == "C") & (frame["stratum"] == st)], cfg["salts"][st], int(cfg["seed"]))
        ids = ids["item_id"].tolist()
        last = max(i for i, item in enumerate(ids) if item in on_sheet)
        assert set(sheet.loc[sheet["stratum"] == st, "item_id"]) == set(ids[last + 1: last + 1 + n])
    assert allocation["round"] == 3


def test_rounds_3_and_4_have_their_own_shuffles_and_ranges(cfg):
    frame = marked()
    on_sheet = round1_ids(frame, cfg)
    for n, first in ((3, 201), (4, 301)):
        sheet, _ = draw_tiebreak(frame, cfg, "B", on_sheet, n)
        ids = sheet["item_id"].tolist()
        salt = cfg["score"]["rounds"][n]["salt"]
        assert ids == keyed(sheet[["item_id"]], salt, int(cfg["seed"]))["item_id"].tolist()
        assert ids != keyed(sheet[["item_id"]], cfg["salts"]["sheet_round2"], int(cfg["seed"]))["item_id"].tolist()
        assert sheet["hc_id"].tolist() == [f"{i:04d}" for i in range(first, first + 65)]


@pytest.mark.parametrize("n", [0, 1, 5])
def test_tiebreak_refuses_a_round_outside_2_to_4(cfg, n):
    with pytest.raises(Exception):
        draw_tiebreak(marked(), cfg, "A", set(), n)


@pytest.mark.parametrize("sizes", [None, {("A", "F"): 9}, {("C", "decoy"): 90}])
def test_round3_second_implementation_agrees(cfg, sizes):
    frame = marked(sizes)
    on_sheet = round1_ids(frame, cfg)
    for shift in ("A", "B", "C"):
        try:
            sheet, allocation = draw_tiebreak(frame, cfg, shift, on_sheet, 3)
        except DrawError:
            continue
        chosen, alloc2 = independent_round2(frame, cfg, shift, on_sheet, 3)
        assert alloc2 == allocation
        assert {r.item_id: (r.part, r.stratum, r.shift) for r in sheet.itertuples()} == chosen


# --- the six amendment names (C5) ------------------------------------------------------------------------------------


def test_each_step07_amendment_name_matches_exactly_one_pattern(cfg):
    from amon.cascade import counts_pool, counts_store, store
    from amon.llm import preflight as llm_preflight
    from amon.probe import amendment as probe_amendment

    names = cfg["amendments"]
    step07 = {"rubric-handcheck": names["rubric"], "step07": names["rules"], "step07-draw": names["draw"][1],
              "step07-labels": names["labels"][1], "step07-round2-draw": names["draw"][2],
              "step07-round2-labels": names["labels"][2]}
    assert list(step07) == list(step07.values())       # the config holds exactly the six names Ryu fixed
    patterns = {name: amendment_re(name) for name in step07.values()}
    others = [store.FIRST_RE, store.SECOND_RE, counts_pool.POOL_AMENDMENT_RE, counts_store.COUNTS_AMENDMENT_RE,
              counts_store.RULES_AMENDMENT_RE, llm_preflight.AMENDMENT_RE, probe_amendment.AMENDMENT_RE]
    for name in step07.values():
        path = f"prereg/amendments/2026-12-20-{name}.md"
        assert [n for n, pattern in patterns.items() if pattern.match(path)] == [name]
        assert not any(pattern.match(path) for pattern in others)
    # No other dated name, committed or likely, falls under a step 07 pattern.
    for other in ("step06", "step06-counts", "step06-pool-a", "step05-thresholds", "step07-draw-erratum",
                  "step07-labels-round2", "step07-round3-draw", "rubric"):
        path = f"prereg/amendments/2026-12-20-{other}.md"
        assert not any(pattern.match(path) for pattern in patterns.values())
    assert not any(p.match("prereg/amendments/2026-12-20-step07.md.bak") for p in patterns.values())
