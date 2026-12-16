"""Step 06 T9: the store, the fixed list and the seal (D4, D9, D18). Synthetic fixtures only."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from amon.cascade.counts_config import load_counts_config
from amon.cascade.counts_store import (SealError, StoreError, StoreWriter, listed_problems, load_counts, publish, scan_for_values,
                                       seal_message, sealed_payload, write_hash_list)
from cache_fixture import git

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def store_cfg():
    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/amon-data-for-test"}):
        return load_counts_config()["store"]


def item_frame(store_cfg, n=4, **values) -> pd.DataFrame:
    frame = pd.DataFrame({column: [""] * n for column in store_cfg["item_columns"]})
    for column in ("label", "z", "log_odds", "cat_mass14", "token_count", "probe_pred", "llm_pred"):
        frame[column] = np.arange(n, dtype=np.float64 if column in ("z", "log_odds", "cat_mass14") else np.int64)
    frame["in_gate_pool"] = True
    frame["item_id"] = [f"item-{i}" for i in range(n)]
    for column, value in values.items():
        frame[column] = value
    return frame


def test_outputs_hold_only_listed_files_and_columns(store_cfg, tmp_path):
    writer = StoreWriter(tmp_path / "store", store_cfg)
    writer.json("condition_a.json", {"verdict": {"pass": True}})
    writer.items("items/items_A.parquet", item_frame(store_cfg))
    writer.csv("categories/strata_A1.csv", pd.DataFrame({"stratum": ["x"], "n": [3]}))
    writer.npy("boot/A_templates.npy", np.zeros((3, 2), dtype=np.int64))
    for name in ("notes.json", "items/items_D.parquet", "boot/deep/A.npy", "categories.txt", "counts_A.csv"):
        with pytest.raises(StoreError, match="fixed list"):
            writer.json(name, {}) if name.endswith(".json") else writer.npy(name, np.zeros(1))
    assert listed_problems(tmp_path / "store", store_cfg) == []
    (tmp_path / "store" / "stray.json").write_text("{}\n")
    assert listed_problems(tmp_path / "store", store_cfg) == ["stray.json is not on the fixed list"]
    with pytest.raises(StoreError, match="barred keys"):
        writer.json("counts_A.json", {"by_user": {"user_id": "u"}})
    with pytest.raises(StoreError, match="numbers"):
        writer.npy("boot/ids.npy", np.array(["item-1"]))


def test_writer_refuses_an_unlisted_column(store_cfg, tmp_path):
    writer = StoreWriter(tmp_path / "store", store_cfg)
    for extra in ("user_id", "group_id", "messages", "y"):
        with pytest.raises(StoreError, match="fixed list"):
            writer.items("items/items_C.parquet", item_frame(store_cfg).assign(**{extra: "x"}))
    with pytest.raises(StoreError, match="fixed list"):
        writer.items("items/items_C.parquet", item_frame(store_cfg).drop(columns="lg_group"))
    with pytest.raises(StoreError, match="unlisted"):
        writer.csv("categories/c.csv", pd.DataFrame({"stratum": ["x"], "user_id": ["u"]}))
    assert not (tmp_path / "store" / "items" / "items_C.parquet").exists()


def test_parquet_scan_finds_a_marked_value_in_an_allowed_column(store_cfg, tmp_path):
    """A byte search can miss a value a parquet file stores compressed or dictionary-encoded; the scan also reads the
    decoded values and metadata."""
    mark, neighbour = "MARKEDUSER-heldout_C-07", "MARKEDUSER-heldout_C-06"
    frame = item_frame(store_cfg, n=2000, language=[neighbour if i % 2 == 0 else mark for i in range(2000)])
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = tmp_path / "items_C.parquet"
    # DELTA_BYTE_ARRAY stores each value as the length it shares with the one before plus its new suffix, so after
    # the first row the mark is only "7" in the file; no statistics hold it either.
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="none", write_statistics=False,
                   use_dictionary=False, column_encoding={"language": "DELTA_BYTE_ARRAY"})
    assert mark.encode() not in path.read_bytes()             # the bytes alone miss it
    hits = scan_for_values([path], {"user_id": [mark, ""]})
    assert hits == [{"file": str(path), "kind": "user_id", "how": "decoded"}]

    table = pa.Table.from_pandas(item_frame(store_cfg)).replace_schema_metadata({"note": mark})
    meta = tmp_path / "meta.parquet"
    pq.write_table(table, meta, compression="zstd")
    assert scan_for_values([meta], {"user_id": [mark]})[0]["kind"] == "user_id"
    clean = tmp_path / "clean.parquet"
    item_frame(store_cfg).to_parquet(clean, index=False)
    assert scan_for_values([clean], {"user_id": [mark, ""], "group_id": [""]}) == []
    log = tmp_path / "run.log"
    log.write_text(f"something {mark}\n")
    assert scan_for_values([log], {"user_id": [mark]}) == [{"file": str(log), "kind": "user_id", "how": "bytes"}]
    assert mark not in json.dumps(hits)


def _stage06_outputs(tmp_path, monkeypatch):
    """Stage 06 on the fixture, rehearsal and held-out run, with every file it wrote, everything it printed, and an
    error message from a refused run."""
    import amon.guard
    from amon.probe.store import THREAD_VARIABLES
    from gate_fixture import build_gate, counts_setup, fit_store, marked_values, rehearse_and_run, stage06

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = counts_setup(fit_store(build_gate(tmp_path)))
    monkeypatch.setattr(amon.guard, "repo_root", lambda: fx.repo)
    spec = importlib.util.spec_from_file_location("script_06", ROOT / "scripts" / "06_gate1_counts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    printed = tmp_path / "printed.log"
    lines: list[str] = []
    stop_q = stage06(fx, module, "rehearse", sink=lines.append)
    fx.ccfg = {**fx.ccfg, "rehearsal": {"sha256": stop_q["rehearsal_sha256"], "commit": stop_q["rehearsed_commit"]}}
    stage06(fx, module, "run", sink=lines.append)
    with open(printed, "w") as handle:
        handle.write("\n".join(lines) + "\n")
        wrong = {**fx.ccfg, "language_groups": {**fx.ccfg["language_groups"], "sha256": "0" * 64}}
        try:
            stage06(fx, module, "preflight", cfg=wrong, sink=lambda line: handle.write(line + "\n"))
        except Exception as error:   # the error message is an output too
            handle.write(f"{type(error).__name__}: {error}\n")
    roots = (fx.cpaths.store_dir, fx.cpaths.reports_dir)
    files = [p for root in roots for p in root.rglob("*") if p.is_file()] + [printed]
    return fx, files, marked_values(fx)


@pytest.fixture
def stage06(tmp_path, monkeypatch):
    return _stage06_outputs(tmp_path, monkeypatch)


def test_no_user_id_in_any_output(stage06):
    fx, files, marks = stage06
    assert marks["user_id"] and files
    assert scan_for_values(files, {"user_id": marks["user_id"]}) == []


def test_no_message_text_in_any_output(stage06):
    from probe_fixture import TEXT

    fx, files, _ = stage06
    assert scan_for_values(files, {"messages": [TEXT]}) == []


def test_no_group_id_in_any_output(stage06):
    fx, files, marks = stage06
    assert marks["group_id"]
    assert scan_for_values(files, {"group_id": marks["group_id"]}) == []


def test_counts_store_refuses_overwrite(store_cfg, tmp_path):
    scratch, store = tmp_path / "scratch", tmp_path / "counts"
    StoreWriter(scratch, store_cfg).json("condition_a.json", {"verdict": {"pass": False}})
    writer = StoreWriter(scratch, store_cfg)
    with pytest.raises(StoreError, match="written once"):
        writer.json("condition_a.json", {"verdict": {"pass": True}})
    publish(scratch, store)
    other = tmp_path / "scratch2"
    StoreWriter(other, store_cfg).json("condition_a.json", {})
    with pytest.raises(StoreError, match="written once"):
        publish(other, store)
    assert json.loads((store / "condition_a.json").read_text()) == {"verdict": {"pass": False}}


def test_stop_report_holds_allowed_fields_only():
    ok = {"stage": "run", "commit": "a" * 40, "condition_a_verdicts": [{"set": "A", "llm_lower": True}], "condition_a_pass": True,
          "verify": [{"check": 1, "name": "inputs", "pass": True}], "deff_below_one": False,
          "hashes": {"counts/sha256.txt": "b" * 64}, "seconds": 12.5}
    assert sealed_payload("stop_r", ok)["condition_a_pass"] is True
    for field, value in (("F", 210), ("rates", {"A": 0.1}), ("intervals", [0.1, 0.2]), ("deff", 1.3)):
        with pytest.raises(SealError, match="allowlist"):
            sealed_payload("stop_r", {**ok, field: value})
    with pytest.raises(SealError):
        sealed_payload("stop_r", {**ok, "condition_a_verdicts": [{"set": "A", "llm_lower": True, "llm_error": 0.12}]})
    with pytest.raises(SealError, match="number"):
        sealed_payload("stop_r", {**ok, "verify": [{"check": 1, "name": "inputs", "pass": True, "count": 0.5}]})
    with pytest.raises(SealError, match="allowlist"):
        sealed_payload("stop_q", {"stage": "rehearse", "llm_error": 0.3})


def test_failed_check_prints_no_value():
    message = seal_message("recount", "verify/report.json")
    assert message == "check recount failed; see verify/report.json"
    assert not any(ch.isdigit() for ch in message.replace("report.json", ""))


def test_counts_report_refuses_before_labels(tmp_path):
    spec = importlib.util.spec_from_file_location("script_06b", ROOT / "scripts" / "06b_counts_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit, match="sealed"):
        module.main([])
    assert module.labels_committed() is False
    out = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "06b_counts_report.py")], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert out.returncode != 0 and "sealed" in out.stderr
    assert "open(" not in (ROOT / "scripts" / "06b_counts_report.py").read_text()


def _repo_with_store(tmp_path, store_cfg):
    repo = tmp_path / "repo"
    (repo / "prereg" / "amendments").mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / "README").write_text("x\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "start")
    store = tmp_path / "counts"
    writer = StoreWriter(store, store_cfg)
    writer.json("condition_a.json", {"verdict": {"pass": True}})
    writer.json("counts_A.json", {"F": 3})
    digest = write_hash_list(store)
    return repo, store, digest


def _commit_pin(repo, digest, name="2026-12-20-step06-counts.md"):
    (repo / "prereg" / "amendments" / name).write_text(f"# Amendment\n\n```text\n{digest}  counts/sha256.txt\n```\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "pin")


def test_load_counts_refuses_without_the_hash_amendment(store_cfg, tmp_path):
    repo, store, digest = _repo_with_store(tmp_path, store_cfg)
    with pytest.raises(StoreError, match="not committed at HEAD"):
        load_counts(store, repo=repo)
    (repo / "prereg" / "amendments" / "2026-12-20-step06-counts.md").write_text(f"```text\n{digest}  counts/sha256.txt\n```\n")
    with pytest.raises(StoreError, match="not committed at HEAD"):     # written but not committed
        load_counts(store, repo=repo)
    _commit_pin(repo, "0" * 64)
    with pytest.raises(StoreError, match="pins"):
        load_counts(store, repo=repo)
    _commit_pin(repo, digest)
    counts = load_counts(store, repo=repo)
    assert counts.json("counts_A.json") == {"F": 3} and counts.condition_a_pass is True


def test_load_counts_refuses_a_changed_file(store_cfg, tmp_path):
    repo, store, digest = _repo_with_store(tmp_path, store_cfg)
    _commit_pin(repo, digest)
    load_counts(store, repo=repo)
    path = store / "counts_A.json"
    original = path.read_bytes()
    path.write_bytes(original.replace(b"3", b"4"))
    with pytest.raises(StoreError, match="does not match"):
        load_counts(store, repo=repo)
    path.write_bytes(original)
    (store / "extra.json").write_text("{}\n")
    with pytest.raises(StoreError, match="not listed"):
        load_counts(store, repo=repo)
    (store / "extra.json").unlink()
    (store / "counts_A.json").unlink()
    with pytest.raises(StoreError, match="listed but missing"):
        load_counts(store, repo=repo)
