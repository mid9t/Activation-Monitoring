"""Step 05 T7: the preflight, the length bins and the first amendment's draft, on the fixture stores."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amon.cache.preflight import PreflightError
from amon.cascade import preflight
from amon.cascade.preflight import (
    amendment_rules_draft,
    bin_index,
    check_pool,
    design_hull_text,
    first_amendment,
    length_bins,
    run_preflight,
    write_length_bins,
)
from cache_fixture import git
from gate_fixture import build_gate, gate_inputs

CLEAN = {"commit": "0" * 40, "dirty": False}
EDGES = [16, 24, 32, 48, 64, 128, 192, 256, 384, 512, 1024]


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = build_gate(tmp_path)
    fx.gate = {"weights": {"misses": 5, "hard_negatives": 2, "ordinary": 50}, "budgets": [0.05, 0.10],
               "thresholds": {name: "TBD" for name in ("tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10", "sha256")}}
    fx.lines = []
    fx.scripts = tmp_path / "scripts"
    fx.scripts.mkdir()
    (fx.scripts / "05_fit_thresholds.py").write_text("from amon.cascade.stage import run_stage\n")
    return fx


def run(fx, stage="stop_m", **changes):
    return run_preflight(repo=fx.repo, paths=fx.paths, cfg=changes.get("cfg", fx.tcfg), gate=changes.get("gate", fx.gate),
                         probe_cfg=fx.cfg, stage=stage, state=changes.get("state", CLEAN), log=fx.lines.append,
                         scripts=changes.get("scripts", fx.scripts))


def commit_first(fx, n=None, k5=None, k10=None):
    n = fx.tcfg["pool"]["rows"] if n is None else n
    k = fx.tcfg["budget"]["expected_k"]
    path = fx.repo / "prereg" / "amendments" / "2026-12-16-step05.md"
    path.write_text(f"# Amendment\n\n```text\nN = {n}\nk at 5% = {k[5] if k5 is None else k5}\nk at 10% = {k[10] if k10 is None else k10}\n```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "step 05 amendment")


def failed(error) -> dict:
    return next(check for check in error.value.report["checks"] if not check["pass"])


def test_preflight_passes_on_the_fixture(fx):
    report, inputs = run(fx)
    assert report["pass"] and [check["check"] for check in report["checks"]] == [1, 2, 3, 4, 5, 6]
    written = json.loads((fx.paths.reports_dir / "preflight.json").read_text())
    assert written["pass"] and written["checks"][4]["arrays_opened"] == 0
    assert {(read["split"], read["purpose"]) for read in report["reads"]} == {("tune", "step05_fit")}
    assert not [read for read in report["reads"] if {"z", "log_odds", "label"} & set(read["columns"])]


def test_refuses_dirty_tree(fx):
    with pytest.raises(PreflightError, match="check 1") as error:
        run(fx, state={"commit": "0" * 40, "dirty": True})
    assert "dirty" in failed(error)["problems"][0]
    (fx.scripts / "05_fit_thresholds.py").write_text("from amon.config import fill_tbd\nfill_tbd(path, {})\n")
    with pytest.raises(PreflightError, match="fills a config"):
        run(fx)
    (fx.scripts / "05_fit_thresholds.py").write_text("from amon.cascade.stage import run_stage\n")
    moved = {**fx.tcfg, "output_root": str(fx.data / "processed" / "thresholds")}
    from amon.cascade.config import threshold_paths

    with pytest.raises(PreflightError, match="resolves under"):
        run_preflight(repo=fx.repo, paths=threshold_paths(moved, fx.data), cfg=moved, gate=fx.gate, probe_cfg=fx.cfg, stage="stop_m",
                      state=CLEAN, log=fx.lines.append, scripts=fx.scripts)


def test_refuses_missing_amendment(fx):
    with pytest.raises(PreflightError, match="check 2") as error:
        run(fx, stage="run")
    assert "is not committed" in failed(error)["problems"][0]
    commit_first(fx)
    report, _ = run(fx, stage="run")
    assert report["amendments"]["first"]["n"] == fx.tcfg["pool"]["rows"]
    with pytest.raises(PreflightError, match="step05-thresholds.md"):
        run(fx, stage="reports")


def test_refuses_an_amendment_with_another_k(fx):
    commit_first(fx, k5=fx.tcfg["budget"]["expected_k"][5] + 1)
    with pytest.raises(PreflightError, match="check 2") as error:
        run(fx, stage="run")
    assert "states N" in failed(error)["problems"][0]
    with pytest.raises(PreflightError, match="check 2"):
        run(fx, stage="stop_m")


def test_first_amendment_needs_its_pin_block(fx):
    (fx.repo / "prereg" / "amendments" / "2026-12-16-step05.md").write_text("# Amendment\n\nNo block.\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "no block")
    with pytest.raises(PreflightError, match="pin block"):
        first_amendment(fx.repo)


def test_refuses_memo_mismatch(fx):
    for cfg, gate, message in (
        ({**fx.tcfg, "pool": {**fx.tcfg["pool"], "rows": fx.tcfg["pool"]["rows"] + 1}}, fx.gate, "pool.rows"),
        (fx.tcfg, {**fx.gate, "weights": {**fx.gate["weights"], "ordinary": 40}}, "weights"),
        (fx.tcfg, {**fx.gate, "budgets": [0.05, 0.2]}, "budgets"),
        ({**fx.tcfg, "seed": 1}, fx.gate, "seed"),
        ({**fx.tcfg, "band": {**fx.tcfg["band"], "tie_tolerance": 1e-9}}, fx.gate, "tie_tolerance"),
    ):
        with pytest.raises(PreflightError, match="check 4") as error:
            run(fx, cfg=cfg, gate=gate)
        assert message in " ".join(failed(error)["problems"])
    (fx.repo / "prereg" / "gate1_memo.md").write_text("edited\n")
    with pytest.raises(PreflightError, match="check 2|check 3"):
        run(fx)


def test_refuses_thresholds_already_set(fx):
    commit_first(fx)
    with pytest.raises(PreflightError, match="check 7") as error:
        run(fx, stage="run", gate={**fx.gate, "thresholds": {**fx.gate["thresholds"], "tau_llm": 0.5}})
    assert "tau_llm" in failed(error)["problems"][0]
    fx.paths.store_dir.mkdir(parents=True)
    with pytest.raises(PreflightError, match="runs once"):
        run(fx, stage="run")


def test_refuses_wrong_cell_counts(fx):
    inputs = gate_inputs(fx)
    assert check_pool(inputs, fx.tcfg)["pass"]
    cells = dict(fx.tcfg["pool"]["cell_rows"])
    cells["ordinary"] += 1
    result = check_pool(inputs, {**fx.tcfg, "pool": {**fx.tcfg["pool"], "cell_rows": cells}})
    assert not result["pass"] and "cell counts" in result["problems"][0]
    result = check_pool(inputs, {**fx.tcfg, "pool": {**fx.tcfg["pool"], "cells": {**fx.tcfg["pool"]["cells"], "ordinary": "misses"}}})
    assert not result["pass"] and "map to error groups" in result["problems"][0]
    result = check_pool(inputs, {**fx.tcfg, "pool": {**fx.tcfg["pool"], "rows": fx.tcfg["pool"]["rows"] - 1}})
    assert not result["pass"] and "tune.ids holds" in result["problems"][0]


def test_length_bin_edges():
    counts = [1, 16, 17, 24, 25, 32, 33, 48, 64, 65, 128, 192, 193, 256, 384, 512, 513, 1024, 1025, 2048]
    assert bin_index(counts, EDGES).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 7, 7, 8, 9, 10, 10, 11, 11]
    bins = length_bins(counts, EDGES)
    assert len(bins) == 12 and sum(entry["rows"] for entry in bins) == len(counts)
    assert (bins[0]["bin"], bins[0]["above"], bins[0]["up_to_and_including"]) == ("<= 16", None, 16)
    assert (bins[1]["bin"], bins[-1]["bin"], bins[-1]["above"], bins[-1]["up_to_and_including"]) == ("17 to 24", "> 1024", 1024, None)
    assert [entry["rows"] for entry in bins] == [2, 2, 2, 2, 1, 2, 1, 2, 1, 1, 2, 2]


def test_length_bins_read_token_counts_only(fx, monkeypatch):
    import amon.cascade.inputs as module

    inputs = gate_inputs(fx)
    monkeypatch.setattr(module.np, "load", lambda *a, **k: pytest.fail("the length bins opened an array"))
    opened = []
    real = pd.read_parquet

    def read(path, *args, **kwargs):
        opened.append((str(path), tuple(kwargs.get("columns") or ())))
        return real(path, *args, **kwargs)

    monkeypatch.setattr("amon.probe.data.pd.read_parquet", read)
    payload = write_length_bins(inputs, fx.tcfg, fx.paths.reports_dir)
    assert all(path.endswith("tune/meta.parquet") for path, _ in opened)
    assert {columns for _, columns in opened} <= {("item_id",), ("token_count",)}
    assert {(read["split"], tuple(read["columns"]), read["purpose"]) for read in inputs.reads} == {
        ("tune", ("item_id", "token_count"), "step05_fit")}
    meta = real(fx.cache / "tune" / "meta.parquet")
    assert payload["rows"] == len(meta) == sum(entry["rows"] for entry in payload["bins"])
    assert [entry["rows"] for entry in payload["bins"]] == np.bincount(np.searchsorted(EDGES, meta["token_count"]), minlength=12).tolist()
    written = json.loads((fx.paths.reports_dir / "length_bins.json").read_text())
    assert written["edges"] == EDGES and set(written) >= {"bins", "rule", "source"}


def test_amendment_draft(fx):
    text = amendment_rules_draft(repo=fx.repo, cfg=fx.tcfg, tune_ids_sha256="a" * 64)
    hull = design_hull_text()
    assert hull.startswith("> Section 8, hull check. The band holds exactly k items and is not randomized")
    assert hull.rstrip().endswith("They have no bar and change no threshold.") and hull in text
    for number in range(1, 8):
        assert f"\n## {number}. " in text
    path = fx.repo / "prereg" / "amendments" / "2026-12-16-step05.md"
    path.write_text(text)
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "draft as amendment")
    found = first_amendment(fx.repo)
    assert found["n"] == fx.tcfg["pool"]["rows"] and found["k"] == {int(p): k for p, k in fx.tcfg["budget"]["expected_k"].items()}
    assert "16, 24, 32, 48, 64, 128, 192, 256, 384, 512, 1,024" in text and "up to and including" in text


def test_no_step05_code_fills_a_config():
    assert preflight.config_writers(preflight.Path(preflight.__file__).parent) == []
