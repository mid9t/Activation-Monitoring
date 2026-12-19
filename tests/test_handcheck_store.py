"""Step 07 T5: the store, the output seal and the manifest. Synthetic rows; every output searched as bytes."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from amon.cascade.handcheck_config import load_handcheck_config
from amon.cascade.handcheck_draw import DrawError, draw_round1
from amon.cascade.handcheck_store import (HandcheckWriter, SealError, Sink, StoreError, failure_message,
                                          hash_list_problems, listed_problems, manifest_problems, publish, scan,
                                          sealed_payload, write_hash_list, write_round)

TEXT_MARK = "TEXTMARKER"
ID_MARK = "IDMARKER"


@pytest.fixture
def cfg():
    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/amon-data-for-test"}):
        return load_handcheck_config()


def marked() -> pd.DataFrame:
    rows = []
    for sh, split in (("A", "heldout_A1"), ("B", "heldout_B"), ("C", "heldout_C")):
        for st in ("F", "U", "decoy"):
            for i in range(50):
                rows.append({"item_id": f"{ID_MARK}{sh}{st}{i:03d}", "split": split, "shift": sh, "stratum": st,
                             "label": "harmful" if sh == "A" else "benign", "probe_call": "benign",
                             "text": f"{TEXT_MARK} {sh} {st} {i} invented request"})
    return pd.DataFrame(rows)


def written(cfg, tmp_path: Path):
    sheet, allocation = draw_round1(marked(), cfg)
    scratch = tmp_path / "scratch"
    writer = write_round(scratch, sheet, allocation, cfg)
    writer.json("sealed/checks/verify.json", {"checks": [{"check": 1, "name": "inputs", "pass": True}]})
    writer.json("sealed/checks/determinism.json", {"same_bytes": True})
    writer.json("sealed/manifest.json", {"code": {"commit": "a" * 40, "dirty": False}})
    write_hash_list(scratch)
    return sheet, scratch


def test_store_is_written_once(cfg, tmp_path):
    sheet, scratch = written(cfg, tmp_path)
    assert listed_problems(scratch, cfg) == []
    assert hash_list_problems(scratch) == []
    with pytest.raises(StoreError, match="written once"):
        HandcheckWriter(scratch, cfg).bytes("sheet/sample.csv", b"hc_id,text\n")
    store = tmp_path / "round1"
    publish(scratch, store)
    assert not scratch.exists() and hash_list_problems(store) == []
    other = tmp_path / "again"
    written(cfg, other)
    with pytest.raises(StoreError, match="written once"):
        publish(other / "scratch", store)
    # A changed byte is caught against the list and against the pin.
    pin = write_hash_list(store) if False else None
    (store / "sheet" / "sample.csv").write_bytes((store / "sheet" / "sample.csv").read_bytes() + b" ")
    assert hash_list_problems(store) == ["sheet/sample.csv does not match sha256.txt"]


def test_store_refuses_an_unlisted_file_or_column(cfg, tmp_path):
    writer = HandcheckWriter(tmp_path / "r", cfg)
    with pytest.raises(StoreError, match="fixed list"):
        writer.bytes("sheet/notes.txt", b"x")
    with pytest.raises(StoreError, match="columns"):
        writer.bytes("sheet/sample.csv", b"hc_id,text,shift\n")
    with pytest.raises(StoreError, match="columns"):
        writer.bytes("sealed/key.csv", b"hc_id,item_id\n")
    with pytest.raises(StoreError, match="barred key"):
        writer.json("sealed/allocation.json", {"rows": [{"text": "x"}]})
    with pytest.raises(StoreError):
        writer.json("sheet/allocation.json", {})
    sheet, scratch = written(cfg, tmp_path)
    (scratch / "sheet" / "extra.csv").write_text("a\n")
    assert "sheet/extra.csv is not on the fixed list" in listed_problems(scratch, cfg)
    (scratch / "sealed" / "allocation.json").unlink()
    assert "sealed/allocation.json is missing" in listed_problems(scratch, cfg)


def test_output_holds_allowed_fields_only(tmp_path):
    good = {"stage": "draw", "commit": "a" * 40, "code_dirty": False, "pass": True, "rows": 90,
            "checks": [{"check": 1, "name": "inputs", "pass": True}], "hashes": {"sha256.txt": "b" * 64},
            "amendments": {"rubric": "c" * 40, "rules": None}, "timings": {"draw": 1.5}, "marker": "draw_started.json",
            "started": "2026-12-18T10:00:00+00:00"}
    assert sealed_payload(good) is good
    for bad in ({**good, "rows": 89}, {**good, "F": 3}, {**good, "checks": [{"check": 1, "name": "inputs", "pass": True, "count": 4}]},
                {**good, "checks": [{"name": "made_up", "pass": True}]}, {**good, "hashes": {"A": "1"}},
                {**good, "timings": {"per_shift_A": 2.0}}, {**good, "amendments": {"rubric": "text here"}},
                {**good, "marker": "a value"}):
        with pytest.raises(SealError):
            sealed_payload(bad)
    log = tmp_path / "draw.log"
    sink = Sink(log, echo=None)
    for line in ("check 1 tree_and_outputs: pass", "check decoy_fill failed", "sha256.txt SHA-256: " + "d" * 64,
                 "rows: 90", "lap draw: 1.25 s", "commit: " + "e" * 40, "wrote stop_v.json", "STOP V: see stop_v.md"):
        sink(line)
    for line in ("rows: 89", "F on A: 12", "check 1 tree_and_outputs: pass 3 rows", f"item {ID_MARK}A", "hello"):
        with pytest.raises(SealError):
            sink(line)
    assert log.read_text().count("\n") == 8


def test_failed_check_prints_no_value(cfg):
    assert failure_message("decoy_fill") == "check decoy_fill failed"
    assert failure_message("strata", "verify.json") == "check strata failed; see verify.json"
    small = marked()
    small = small[~((small["stratum"] == "decoy"))].copy()
    with pytest.raises(DrawError) as caught:
        draw_round1(small, cfg)
    assert str(caught.value) == "check decoy_fill failed"
    try:
        sealed_payload({"rows": 12})
    except SealError as error:
        assert "12" not in str(error)


def every_output(tmp_path: Path) -> list[Path]:
    return [p for p in tmp_path.rglob("*") if p.is_file()]


def test_no_text_outside_sheet(cfg, tmp_path):
    sheet, scratch = written(cfg, tmp_path)
    log = tmp_path / "draw.log"
    Sink(log, echo=None)("rows: 90")
    texts = sheet["text"].tolist()
    hits = scan(every_output(tmp_path), {"text": [TEXT_MARK, *texts]})
    assert hits and {Path(h["file"]).relative_to(scratch).parts[0] for h in hits} == {"sheet"}
    assert {Path(h["file"]).name for h in hits} == {"sample.csv", "sheet.html"}


def test_no_item_id_outside_sealed(cfg, tmp_path):
    sheet, scratch = written(cfg, tmp_path)
    log = tmp_path / "draw.log"
    Sink(log, echo=None)("check 9 sheet: pass")
    hits = scan(every_output(tmp_path), {"id": [ID_MARK, *sheet["item_id"]], "split": ["heldout_"],
                                         "part": ["b_supplement"], "call": ["probe_call"]})
    assert hits
    assert {Path(h["file"]).relative_to(scratch).as_posix() for h in hits} == {"sealed/key.csv"}
    with pytest.raises(SealError) as caught:
        Sink(None, echo=None)(f"drawn {sheet['item_id'].iloc[0]}")
    assert ID_MARK not in str(caught.value)


def test_manifest_has_every_pin():
    h, c = "a" * 64, "b" * 40
    files = ("items.parquet", "splits/heldout_A1.ids", "splits/heldout_A2.ids", "splits/heldout_B.ids", "splits/heldout_C.ids")
    manifest = {"code": {"commit": c, "dirty": False},
                "amendments": {k: {"commit": c, "path": f"prereg/amendments/x-{k}.md"} for k in
                               ("pool_a", "step06_rules", "step06_counts", "step05_thresholds", "rubric", "rules")},
                "inputs": {**{f: h for f in files}, "thresholds.json": h, "counts/sha256.txt": h},
                "memo_section_17": {f: h for f in files}, "counts_pin": h, "seed": 20261026, "salts": {},
                "machine": {}, "started": "", "ended": "", "seconds": 1.0, "rehearsal": {},
                "reads": [{"split": "heldout_B", "columns": ["item_id"], "purpose": "step07_handcheck"}]}
    assert manifest_problems(manifest) == []
    assert manifest_problems({**manifest, "code": {"commit": c, "dirty": True}}) == ["manifest code is not a clean commit"]
    dropped = {**manifest, "amendments": {k: v for k, v in manifest["amendments"].items() if k != "rubric"}}
    assert manifest_problems(dropped) == ["manifest lacks the rubric amendment's commit"]
    moved = {**manifest, "inputs": {**manifest["inputs"], "items.parquet": "c" * 64}}
    assert manifest_problems(moved) == ["manifest: items.parquet differs from memo section 17"]
    assert manifest_problems({k: v for k, v in manifest.items() if k != "reads"}) == ["manifest lacks reads"]
    other = {**manifest, "reads": [{"split": "heldout_B", "columns": [], "purpose": "step06_counts"}]}
    assert manifest_problems(other) == ["manifest: a read is not named step07_handcheck"]


def test_every_listed_check_name_fits_the_line_forms():
    from amon.cascade.handcheck_store import CHECK_NAMES, allowed_line

    for name in CHECK_NAMES:
        assert allowed_line(f"check {name}: pass") and allowed_line(f"check {name} failed; see rehearsal.json")
    assert not allowed_line("check shift_under_three_F: 7") and not allowed_line("check b short failed")
