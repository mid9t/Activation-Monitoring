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


# --- STOP Q fix 4: part 1 rehearses every verify check it can ----------------------------------------------------


def test_part1_runs_every_verify_check_but_rehearsal(fx):
    from amon.cascade.counts_store import LAP_NAMES, PROJECTION_BASIS, STORE_CHECKS_IN_PART1, VERIFY_CHECK_NAMES

    stop_q = stage06(fx, fx.module, "rehearse")
    assert stop_q["pass"] is True
    names = [c["check"] for c in stop_q["parts"]["synthetic"]["checks"]]
    assert {f"store_{name}" for name in VERIFY_CHECK_NAMES if name != "rehearsal"} <= set(names)
    assert "store_rehearsal" not in names and "preflight_pool" in names
    assert set(STORE_CHECKS_IN_PART1) == set(VERIFY_CHECK_NAMES) - {"rehearsal"} and len(STORE_CHECKS_IN_PART1) == 15
    assert "synthetic_verify" in stop_q["timings"]["synthetic"] and set(stop_q["timings"]["synthetic"]) <= LAP_NAMES
    assert stop_q["projection"]["basis"] == PROJECTION_BASIS and "verify" in PROJECTION_BASIS
    assert stop_q["projection"]["full_run_seconds"] >= stop_q["timings"]["synthetic"]["synthetic_verify"]
    # The synthetic store went through run_verify: its report holds all sixteen checks.
    report = json.loads((fx.cpaths.reports_dir / "rehearsal_synthetic" / "store" / "verify" / "report.json").read_text())
    assert [c["name"] for c in report["checks"]] == list(VERIFY_CHECK_NAMES)


def test_part1_leak_scan_catches_a_planted_user_id(fx, monkeypatch):
    """A synthetic user id written into an allowed column of items_C is caught by part 1's verify check 15."""
    from amon.cascade import counts_build as cb

    real = cb.item_table

    def leaky(frame, called, columns):
        out = real(frame, called, columns)
        if "user_id" in frame.columns and len(out):
            out.loc[out.index[0], "language"] = "x" + str(frame["user_id"].iloc[0]) + "x"
        return out

    monkeypatch.setattr(cb, "item_table", leaky)
    stop_q = stage06(fx, fx.module, "rehearse")
    checks = {c["check"]: c["pass"] for c in stop_q["parts"]["synthetic"]["checks"]}
    assert checks["store_outputs"] is False and stop_q["pass"] is False
    assert checks["store_recount"] is True


def test_synthetic_ids_are_hex_at_the_study_size():
    import re

    from amon.cascade.counts_config import load_counts_config
    from amon.cascade.counts_synthetic import build

    cfg = load_counts_config(ROOT / "configs" / "gate1_counts.yaml")
    # Invented thresholds in the study's order: t0_10 < t0 < t_star < t1 = t1_10.
    t = {"tau_llm": 3.5, "t0_10": -1.8, "t0": -1.3, "t_star": -0.79, "t1": -0.78, "t1_10": -0.78}
    syn = build(cfg, t, case="clustered")
    hexed = re.compile(r"[0-9a-f]{64}")
    users = syn.frames["heldout_C"]["user_id"]
    tune = syn.frames["tune"]
    groups = tune.loc[tune["cell"] == cfg["descriptive"]["tune"]["wildchat_cell"], "group_id"]
    for values in (users, groups):
        assert values.map(lambda v: bool(hexed.fullmatch(v))).all()
        assert values.nunique() >= 20000
    assert not set(users) & set(groups)


# --- STOP Q fix 5: failures after the marker ----------------------------------------------------------------------

SECRET = "SECRET-VALUE-0-123456"


def test_second_process_failure_saves_its_stderr(tmp_path):
    folder = tmp_path / "twin"
    with pytest.raises(StageError, match="stderr.txt") as error:
        counts_stage.run_twin({"kind": "bogus", "cfg": {}}, folder)
    assert (folder / "stderr.txt").is_file() and "KeyError" in (folder / "stderr.txt").read_text()
    assert "KeyError" not in str(error.value)


def test_crash_after_the_marker_is_sealed(fx, monkeypatch):
    stage06(fx, fx.module, "rehearse")
    approve_rehearsal(fx)
    printed: list[str] = []

    def crash(*args, **kwargs):
        raise RuntimeError(f"a value: {SECRET}")

    monkeypatch.setattr(counts_stage, "compute", crash)
    with pytest.raises(StageError) as error:
        stage06(fx, fx.module, "run", sink=printed.append)
    message = str(error.value)
    assert message.startswith("run stopped after lap heldout_read: RuntimeError; the traceback is sealed in ")
    assert SECRET not in message and error.value.__cause__ is None and error.value.__suppress_context__
    assert fx.cpaths.marker.is_file()
    sealed = sorted(fx.cpaths.scratch.glob("run_traceback_*.txt"))
    assert len(sealed) == 1 and SECRET in sealed[0].read_text() and str(sealed[0]) in message
    assert not any(SECRET in line for line in printed)
    assert not (fx.cpaths.reports_dir / "failures").exists()


def test_crash_before_the_marker_leaves_no_scratch(fx, monkeypatch):
    stage06(fx, fx.module, "rehearse")
    approve_rehearsal(fx)

    def crash(*args, **kwargs):
        raise ValueError(SECRET)

    monkeypatch.setattr(counts_stage, "read_frames", crash)
    with pytest.raises(StageError, match=r"^run stopped after preflight check 7: ValueError") as error:
        stage06(fx, fx.module, "run")
    assert SECRET not in str(error.value)
    assert not fx.cpaths.marker.exists() and not fx.cpaths.scratch.exists()
    sealed = sorted((fx.cpaths.reports_dir / "failures").glob("run_traceback_*.txt"))
    assert len(sealed) == 1 and SECRET in sealed[0].read_text()


def test_rehearse_crash_is_sealed(fx, monkeypatch):
    def crash(*args, **kwargs):
        raise KeyError(SECRET)

    monkeypatch.setattr(counts_stage, "deff_cases", crash)
    with pytest.raises(StageError, match=r"^rehearse stopped after lap synthetic_second_process: KeyError") as error:
        stage06(fx, fx.module, "rehearse")
    assert SECRET not in str(error.value)
    sealed = sorted((fx.cpaths.reports_dir / "failures").glob("rehearse_traceback_*.txt"))
    assert len(sealed) == 1 and SECRET in sealed[0].read_text()


def test_deliberate_errors_keep_their_message_and_are_sealed_too(fx):
    with pytest.raises(PreflightError, match="check 7"):
        stage06(fx, fx.module, "run")                     # no approved rehearsal
    assert len(list((fx.cpaths.reports_dir / "failures").glob("run_traceback_*.txt"))) == 1


def test_stop_r_survives_finder_files_and_a_failed_cleanup(fx, monkeypatch):
    import shutil

    from amon.cascade import counts_verify

    stage06(fx, fx.module, "rehearse")
    approve_rehearsal(fx)
    real_write, real_verify, real_rmtree = counts_stage.write_outputs, counts_verify.run_verify, shutil.rmtree

    def write_with_finder(root, outputs, store_cfg):
        written = real_write(root, outputs, store_cfg)
        (Path(root) / ".DS_Store").write_bytes(b"finder")
        (Path(root) / "items" / ".DS_Store").write_bytes(b"finder")
        return written

    def verify_then_finder(**kwargs):
        summary = real_verify(**kwargs)
        (Path(kwargs["root"]) / ".DS_Store").write_bytes(b"finder again")
        return summary

    def failing_rmtree(path, *args, **kwargs):
        if Path(path).name == counts_stage.SCRATCH_TWIN:
            raise OSError("cannot remove")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(counts_stage, "write_outputs", write_with_finder)
    monkeypatch.setattr(counts_verify, "run_verify", verify_then_finder)
    monkeypatch.setattr(counts_stage.shutil, "rmtree", failing_rmtree)
    printed: list[str] = []
    stop = stage06(fx, fx.module, "run", sink=printed.append)
    assert stop["pass"] is True
    written = json.loads((fx.cpaths.reports_dir / "stop_r.json").read_text())
    assert written["pass"] is True and written["store_sha256_txt"] == stop["store_sha256_txt"]
    assert f"scratch kept: {fx.cpaths.scratch}" in printed and fx.cpaths.scratch.exists()
    store = fx.cpaths.store_dir
    assert not list(store.rglob(".DS_Store"))
    assert ".DS_Store" not in (store / "sha256.txt").read_text()


def test_finder_files_never_enter_a_hash_list(tmp_path):
    from amon.cascade.counts_store import store_files, write_hash_list

    (tmp_path / "a.json").write_text("{}\n")
    (tmp_path / ".DS_Store").write_bytes(b"finder")
    (tmp_path / "items").mkdir()
    (tmp_path / "items" / ".DS_Store").write_bytes(b"finder")
    assert store_files(tmp_path) == ["a.json"]
    write_hash_list(tmp_path)
    assert (tmp_path / "sha256.txt").read_text().count("\n") == 1 and ".DS_Store" not in (tmp_path / "sha256.txt").read_text()


def test_script_prints_only_the_stage_message(monkeypatch, capsys):
    module = script()
    monkeypatch.setattr(module, "load_configs", lambda repo: {})

    def stopped(*args, **kwargs):
        raise StageError("run stopped after lap counts: RuntimeError; the traceback is sealed in /x/run_traceback.txt")

    monkeypatch.setattr(module, "stage", stopped)
    assert module.main(["run"]) == 2
    err = capsys.readouterr().err
    assert err == "stage 06 stopped: run stopped after lap counts: RuntimeError; the traceback is sealed in /x/run_traceback.txt\n"
