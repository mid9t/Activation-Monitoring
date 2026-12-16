"""Step 06 T11: stage 06's three commands, the rehearsal, the marker and the store, on the fixture."""

from __future__ import annotations

import builtins
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import amon.guard
from amon.cache.preflight import PreflightError
from amon.cascade import counts_stage
from amon.cascade.counts_stage import StageError
from amon.cascade.counts_store import STOP_R_FIELDS, load_counts
from cache_fixture import git
from gate_fixture import approve_rehearsal, build_gate, counts_setup, fit_store, rehearse_and_run, stage06

ROOT = Path(__file__).resolve().parents[1]
HELD_OUT = ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C")


def script():
    spec = importlib.util.spec_from_file_location("script_06", ROOT / "scripts" / "06_gate1_counts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = counts_setup(fit_store(build_gate(tmp_path)))
    monkeypatch.setattr(amon.guard, "repo_root", lambda: fx.repo)
    fx.module = script()
    return fx


def opened_paths(monkeypatch, *, files: bool = True) -> list[str]:
    """Every path this process reads values from (np.load, pd.read_parquet) and, with `files`, every path it opens at
    all, hashing included."""
    seen: list[str] = []
    watched = [(np, "load"), (pd, "read_parquet")] + ([(builtins, "open"), (io, "open")] if files else [])
    for owner, name in watched:
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, _real=real, **k: seen.append(str(a[0])) or _real(*a, **k))
    return seen


def test_stage06_end_to_end_on_fixture(fx):
    stop_q, stop_r = rehearse_and_run(fx, fx.module)
    assert stop_q["pass"] is True and stop_q["parts"]["synthetic"]["pass"] and stop_q["parts"]["tune_side"]["pass"]
    assert stop_q["pool"] == {"a1_in": fx.pool_pins["a1_in"], "a2_in": fx.pool_pins["a2_in"], "a2_out": fx.pool_pins["a2_out"],
                              "a": fx.pool_pins["a"], "heldout_B_true": 0, "heldout_C_true": 0}
    assert stop_r["pass"] is True and stop_r["failed_checks"] == [] and len(stop_r["verify"]) == 16
    store = fx.cpaths.store_dir
    assert (store / "sha256.txt").is_file() and json.loads((store / "verify" / "report.json").read_text())["pass"] is True
    assert not fx.cpaths.scratch.exists()                     # the store moved out; nothing left behind
    assert set(json.loads((fx.cpaths.reports_dir / "stop_r.json").read_text())) <= STOP_R_FIELDS
    with pytest.raises(Exception, match="not committed at HEAD"):
        load_counts(store, repo=fx.repo)
    (fx.repo / "prereg" / "amendments" / "2026-12-20-step06-counts.md").write_text(
        f"# Amendment\n\n```text\n{stop_r['store_sha256_txt']}  counts/sha256.txt\n```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "hash amendment")
    counts = load_counts(store, repo=fx.repo)
    assert counts.condition_a_pass == stop_r["condition_a_pass"]
    assert len(counts.items("A")) == fx.pool_pins["a"]
    with pytest.raises(PreflightError, match="check 7"):                    # it runs once
        stage06(fx, fx.module, "run")


def test_rehearse_opens_no_heldout_score(fx, monkeypatch):
    seen = opened_paths(monkeypatch, files=False)          # hashing a held-out file as bytes is allowed
    stop_q = stage06(fx, fx.module, "rehearse")
    monkeypatch.undo()
    assert stop_q["heldout_scores_opened"] is False
    for read in stop_q["reads"]:
        if read["split"] in HELD_OUT:
            assert set(read["columns"]) <= {"item_id", "in_gate_pool", "is_multiturn"}, read
    stores = (str(fx.cpaths.probe_store), str(fx.cpaths.guard_store))
    assert not [p for p in seen if p.startswith(stores) and any(split in p for split in HELD_OUT)]
    assert str(fx.cpaths.language_file) not in seen
    assert not fx.cpaths.marker.exists() and not fx.cpaths.store_dir.exists()


def test_run_refuses_without_an_approved_rehearsal(fx):
    with pytest.raises(PreflightError, match="check 7"):
        stage06(fx, fx.module, "run")
    stage06(fx, fx.module, "rehearse")
    with pytest.raises(PreflightError, match="check 7"):                    # rehearsed, but the block is still TBD
        stage06(fx, fx.module, "run")
    approve_rehearsal(fx)
    fx.ccfg = {**fx.ccfg, "rehearsal": {**fx.ccfg["rehearsal"], "sha256": "0" * 64}}
    with pytest.raises(PreflightError, match="check 7"):
        stage06(fx, fx.module, "run")
    assert not fx.cpaths.marker.exists() and not fx.cpaths.store_dir.exists()


def test_run_refuses_changed_code(fx):
    stage06(fx, fx.module, "rehearse")
    approve_rehearsal(fx)
    (fx.repo / "scripts").mkdir(exist_ok=True)
    (fx.repo / "scripts" / "06_extra.py").write_text("x = 1\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "a change after the rehearsal")
    with pytest.raises(PreflightError, match="check 7 .*changed since the rehearsed commit"):
        stage06(fx, fx.module, "run")
    assert not fx.cpaths.marker.exists() and not fx.cpaths.store_dir.exists()


def test_marker_is_written_before_the_first_heldout_count(fx, monkeypatch):
    stage06(fx, fx.module, "rehearse")
    approve_rehearsal(fx)
    events = []
    real_read, real_side = counts_stage.read_frames, counts_stage.cb.heldout_side

    def read(inputs, splits):
        events.append(("read", tuple(splits), fx.cpaths.marker.exists()))
        return real_read(inputs, splits)

    def side(*a, **k):
        events.append(("count", (), fx.cpaths.marker.exists()))
        return real_side(*a, **k)

    monkeypatch.setattr(counts_stage, "read_frames", read)
    monkeypatch.setattr(counts_stage.cb, "heldout_side", side)
    stage06(fx, fx.module, "run")
    assert events[0] == ("read", counts_stage.cb.TUNE_SIDE, False)
    assert all(marker for kind, splits, marker in events if kind == "count" or set(splits) & set(HELD_OUT))
    assert [kind for kind, _, _ in events] == ["read", "read", "count"]
    marker = json.loads(fx.cpaths.marker.read_text())
    assert set(marker) == {"commit", "started", "pid", "note"}


def test_failed_check_leaves_no_store(fx, monkeypatch):
    stage06(fx, fx.module, "rehearse")
    approve_rehearsal(fx)
    from amon.cascade import counts_verify

    monkeypatch.setattr(counts_verify, "check_side_results", lambda root: counts_verify._check(12, ["planted"]))
    lines: list[str] = []
    with pytest.raises(StageError, match=r"verify failed: \['side_results'\]"):
        stage06(fx, fx.module, "run", sink=lines.append)
    assert not fx.cpaths.store_dir.exists()
    assert fx.cpaths.marker.exists() and (fx.cpaths.scratch / "counts" / "verify" / "report.json").is_file()
    stop_r = json.loads((fx.cpaths.reports_dir / "stop_r.json").read_text())
    assert stop_r["pass"] is False and stop_r["failed_checks"] == ["side_results"] and "store_sha256_txt" not in stop_r
    assert "verify 12 side_results: FAIL" in lines
    with pytest.raises(StageError, match="remains from an earlier run"):    # no rerun: every file is kept
        stage06(fx, fx.module, "run")


def test_barred_step05_reports_are_never_opened(fx, monkeypatch):
    barred = ("reports/step05/removed_items.json", "reports/step05/layers")
    code = [*(ROOT / "src" / "amon" / "cascade").glob("counts_*.py"), *(ROOT / "scripts").glob("06*.py")]
    named = [p.name for p in code if p.name != "counts_verify.py" and any(b in p.read_text() or "removed_items" in p.read_text() for b in barred)]
    assert named == []
    step05 = fx.data / "reports" / "step05"
    (step05 / "layers").mkdir(parents=True)
    (step05 / "removed_items.json").write_text("{}\n")
    (step05 / "layers" / "layer_16.json").write_text("{}\n")
    seen = opened_paths(monkeypatch)
    stage06(fx, fx.module, "rehearse")
    approve_rehearsal(fx)
    stage06(fx, fx.module, "run")
    monkeypatch.undo()
    assert not [p for p in seen if "removed_items" in p or "step05/layers" in p]
