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
    with pytest.raises(SealError, match="check entry holds check, name and pass only"):
        sealed_payload("stop_r", {**ok, "verify": [{"check": 1, "name": "inputs", "pass": True, "count": 0.5}]})
    with pytest.raises(SealError, match="allowlist"):
        sealed_payload("stop_q", {"stage": "rehearse", "llm_error": 0.3})



# --- the seal's check lists and number paths (STOP Q fix 1, departure 12) ---------------------------------------

STOP_Q_OK = {
    "stage": "rehearse", "commit": "a" * 40, "code_dirty": False, "pass": True, "heldout_scores_opened": False,
    "checks": [{"check": 1, "name": "tree_and_outputs", "pass": True}, {"check": 5, "name": "pool", "pass": True}],
    "parts": {"synthetic": {"checks": [{"check": "planted_counts", "pass": True}, {"check": "store_recount", "pass": True}], "pass": True},
              "tune_side": {"checks": [{"check": "known_facts", "pass": True}], "pass": True}},
    "pool": {"a1_in": 20000, "a2_in": 877, "a2_out": 449, "a": 20877, "heldout_B_true": 0, "heldout_C_true": 0},
    "row_counts": {"tune": 87114, "heldout_B": 20224},
    "timings": {"synthetic": {"synthetic_build": 1.5}, "tune_side": {"tune_read": 2.0}},
    "memory": {"peak_rss_mb": 900.5, "second_process_peak_mb": 800.0},
    "projection": {"full_run_seconds": 60.0, "basis": "part 1 at the study's size with its second process and verify, plus part 2's reads"},
    "reads": [{"split": "heldout_A2", "columns": ["in_gate_pool", "is_multiturn", "item_id"], "purpose": "step06_counts"}],
    "hashes": {"rehearsal.json": "c" * 64}, "rehearsal_sha256": "c" * 64, "rehearsed_commit": "a" * 40,
    "rules_amendment": "d" * 40, "pool_amendment": "e" * 40, "started": "2026-12-17T00:00:00.5+00:00",
    "ended": "2026-12-17T00:10:00+00:00", "seconds": 600.0, "machine": {"platform": "macOS-arm64", "python": "3.12.1"},
}
STOP_R_OK = {
    "stage": "run", "commit": "a" * 40, "code_dirty": False, "pass": True, "condition_a_pass": True, "deff_below_one": False,
    "condition_a_verdicts": [{"set": "A", "llm_lower": True}, {"set": "tune_adversarial", "llm_lower": False}],
    "verify": [{"check": 1, "name": "inputs", "pass": True}, {"check": 16, "name": "seal_and_manifest", "pass": True}],
    "failed_checks": [], "hashes": {"counts/sha256.txt": "b" * 64}, "store_sha256_txt": "b" * 64,
    "marker": "/data/reports/step06/run_started.json", "seconds": 12.5,
}
BAD_ENTRIES = {
    "count": {"check": 1, "name": "pool", "pass": True, "count": 210},
    "rows": {"check": 1, "name": "pool", "pass": True, "rows": 210},
    "file": {"check": 1, "name": "pool", "pass": True, "file": "counts_A.json"},
    "nested": {"check": 1, "name": "pool", "pass": {"F": 210}},
    "number_name": {"check": 1, "name": 210, "pass": True},
    "unlisted_name": {"check": 1, "name": "F_is_210", "pass": True},
    "unlisted_string_check": {"check": "F_is_210", "pass": True},
    "float_check": {"check": 0.21, "pass": True},
    "bool_check": {"check": True, "pass": True},
    "string_pass": {"check": 1, "pass": "210"},
}


def _check_list_places(kind):
    """Every place a check list may sit in this kind of stop payload."""
    if kind == "stop_q":
        return [("checks",), ("parts", "synthetic", "checks"), ("parts", "tune_side", "checks")]
    return [("verify",)]


def _with(payload, path, value):
    out = json.loads(json.dumps(payload))
    node = out
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return out


@pytest.mark.parametrize("kind", ["stop_q", "stop_r"])
def test_seal_refuses_bad_check_lists(kind):
    ok = STOP_Q_OK if kind == "stop_q" else STOP_R_OK
    assert sealed_payload(kind, ok) == json.loads(json.dumps(ok))
    for path in _check_list_places(kind):
        with pytest.raises(SealError, match="check entries"):
            sealed_payload(kind, _with(ok, path, 123))
        with pytest.raises(SealError):
            sealed_payload(kind, _with(ok, path, {"check": 1, "name": "pool", "pass": True}))
        for label, entry in BAD_ENTRIES.items():
            with pytest.raises(SealError) as error:
                sealed_payload(kind, _with(ok, path, [entry]))
            assert "210" not in str(error.value) and "F_is" not in str(error.value), label


def test_seal_refuses_check_lists_and_counts_off_their_paths():
    # "checks" nested where no check list belongs, and "count" or "rows" at any other depth.
    for path in (("pool", "checks"), ("parts", "synthetic", "rows"), ("parts", "tune_side", "count"), ("pool", "count"),
                 ("timings", "synthetic", "rows"), ("memory", "count"), ("projection", "rows"), ("machine", "count"),
                 ("reads",), ("row_counts", "count"), ("hashes", "count")):
        with pytest.raises(SealError):
            sealed_payload("stop_q", _with(STOP_Q_OK, path, 210))
    for path in (("condition_a_verdicts",), ("verify",), ("failed_checks",)):
        with pytest.raises(SealError):
            sealed_payload("stop_r", _with(STOP_R_OK, path, [{"count": 210}]))
    for field in ("count", "rows", "checks"):
        with pytest.raises(SealError, match="allowlist"):
            sealed_payload("stop_r", {**STOP_R_OK, field: 210})


def test_seal_accepts_numbers_only_at_their_paths():
    # Numbers stand where the schema expects them; the same number elsewhere is refused.
    with pytest.raises(SealError):
        sealed_payload("stop_q", _with(STOP_Q_OK, ("pool", "a"), 0.5))           # pool counts are whole numbers
    with pytest.raises(SealError):
        sealed_payload("stop_q", _with(STOP_Q_OK, ("timings", "synthetic", "F"), 1.0))   # unlisted lap
    with pytest.raises(SealError):
        sealed_payload("stop_q", _with(STOP_Q_OK, ("projection", "basis"), "F = 210"))
    with pytest.raises(SealError):
        sealed_payload("stop_q", _with(STOP_Q_OK, ("stage",), "210"))
    with pytest.raises(SealError):
        sealed_payload("stop_q", _with(STOP_Q_OK, ("reads", 0, "columns"), ["z", "F 210"]))
    with pytest.raises(SealError):
        sealed_payload("stop_r", _with(STOP_R_OK, ("condition_a_verdicts", 0, "llm_lower"), 1))
    with pytest.raises(SealError):
        sealed_payload("stop_r", _with(STOP_R_OK, ("marker",), "210"))


def test_check_entries_drop_extra_fields():
    from amon.cascade.counts_store import check_entries

    entries = [{"check": 5, "name": "pool", "pass": True, "problems": [], "counts": {"a": 20877}}, {"check": "known_facts", "pass": False}]
    assert check_entries(entries) == [{"check": 5, "name": "pool", "pass": True}, {"check": "known_facts", "pass": False}]


def test_check_names_cover_the_code():
    from amon.cascade import counts_verify
    from amon.cascade.counts_store import CHECK_NAMES, PREFLIGHT_CHECK_NAMES, SYNTHETIC_STORES, VERIFY_CHECK_NAMES
    from amon.cascade.counts_synthetic import STORES

    assert tuple(VERIFY_CHECK_NAMES) == tuple(counts_verify.CHECKS) and tuple(SYNTHETIC_STORES) == tuple(STORES)
    assert len(PREFLIGHT_CHECK_NAMES) == 7 and set(PREFLIGHT_CHECK_NAMES) <= CHECK_NAMES

def test_failed_check_prints_no_value():
    message = seal_message("recount", "verify/report.json")
    assert message == "check recount failed; see verify/report.json"
    assert not any(ch.isdigit() for ch in message.replace("report.json", ""))


def test_counts_report_refuses_before_labels(tmp_path, monkeypatch):
    """06b refuses while sealed. The data root is an empty tmp folder, never the real $AMON_DATA, so the test does not
    depend on the live seal (which opened at step 08) and opens no real store."""
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("AMON_DATA", str(data))
    spec = importlib.util.spec_from_file_location("script_06b", ROOT / "scripts" / "06b_counts_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit, match="sealed"):
        module.main([])
    assert module.counts_unsealed() is False
    out = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), str(ROOT / "scripts" / "06b_counts_report.py")], capture_output=True, text=True,
                         env={**os.environ, "AMON_DATA": str(data), "PYTHONPATH": str(ROOT / "src")})
    assert out.returncode != 0 and "sealed" in out.stderr
    assert "open(" not in (ROOT / "scripts" / "06b_counts_report.py").read_text()
    assert list(data.rglob("*")) == []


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


# --- the leak scan's speed (STOP Q fix 3) ------------------------------------------------------------------------


def _reference_scan(files, values):
    """The scan as it was at 003184f: a substring search for each value in the bytes and in every decoded value."""
    from amon.cascade.counts_store import _parquet_strings

    needles = {kind: [v for v in dict.fromkeys(map(str, vals)) if v] for kind, vals in values.items()}
    hits = []
    for path in files:
        path = Path(path)
        if not path.is_file():
            continue
        data = path.read_bytes()
        texts = _parquet_strings(path) if path.suffix == ".parquet" else []
        for kind, vals in needles.items():
            if any(v.encode() in data for v in vals):
                hits.append({"file": str(path), "kind": kind, "how": "bytes"})
            elif texts and any(v in text for text in texts for v in vals):
                hits.append({"file": str(path), "kind": kind, "how": "decoded"})
    return hits


def _hex(seed: str) -> str:
    import hashlib

    return hashlib.sha256(seed.encode()).hexdigest()


def _planted_files(store_cfg, tmp_path, users, groups, others):
    """Files that each plant one value in one place, and clean ones."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = []

    def text(name, body):
        path = tmp_path / name
        path.write_text(body)
        out.append(path)

    text("plain.log", f"line {users[3]}\n")                                  # a hex id alone
    text("longer.json", json.dumps({"x": "ab" + users[5] + "cd0f"}))          # inside a longer hex run
    text("prefixed.txt", f"id=zz{groups[7]}zz\n")                             # inside a longer non-hex string
    text("upper.txt", users[9].upper())                                       # another case: not the same string
    text("other.txt", f"[{others[0]}]")                                       # an id of another form
    text("clean.txt", _hex("not planted") + " " + "f" * 200)                  # hex runs, no id
    text("half.txt", users[11][:63] + "-" + users[11][63:])                   # split: no id
    path = tmp_path / "delta.parquet"
    frame = item_frame(store_cfg, n=400, language=["fr" if i % 2 else users[13] for i in range(400)])
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path, compression="none", write_statistics=False,
                   use_dictionary=False, column_encoding={"language": "DELTA_BYTE_ARRAY"})
    out.append(path)
    path = tmp_path / "compressed.parquet"
    item_frame(store_cfg, n=400, language=["x" + groups[17] + "y"] * 400).to_parquet(path, index=False, compression="zstd")
    out.append(path)
    path = tmp_path / "metadata.parquet"
    pq.write_table(pa.Table.from_pandas(item_frame(store_cfg)).replace_schema_metadata({"note": others[1]}), path, compression="zstd")
    out.append(path)
    path = tmp_path / "clean.parquet"
    item_frame(store_cfg).to_parquet(path, index=False)
    out.append(path)
    np.save(tmp_path / "boot.npy", np.random.default_rng(1).random((200, 30)))
    out.append(tmp_path / "boot.npy")
    return out


def test_fast_scan_matches_the_reference_scan(store_cfg, tmp_path):
    users = [_hex(f"user-{k}") for k in range(2000)]
    groups = [_hex(f"group-{k}") for k in range(2000)]
    others = ["user.with+regex(chars)?", "MARKEDGROUP-tune-0042"]
    files = _planted_files(store_cfg, tmp_path, users, groups, others)
    for values in ({"user_id": users, "group_id": groups},
                   {"user_id": [*users, others[0], ""], "group_id": [*groups, others[1]]},
                   {"user_id": [users[9].upper()], "group_id": []},
                   {"user_id": [], "group_id": [""]}):
        fast, slow = scan_for_values(files, values), _reference_scan(files, values)
        assert fast == slow
    hits = {(Path(h["file"]).name, h["kind"], h["how"]) for h in scan_for_values(files, {"user_id": [*users, others[0]],
                                                                                         "group_id": [*groups, others[1]]})}
    found = {(name, kind) for name, kind, _ in hits}
    assert {("plain.log", "user_id"), ("longer.json", "user_id"), ("prefixed.txt", "group_id"), ("other.txt", "user_id"),
            ("delta.parquet", "user_id"), ("compressed.parquet", "group_id"), ("metadata.parquet", "group_id")} <= found
    assert ("longer.json", "user_id", "bytes") in hits and ("prefixed.txt", "group_id", "bytes") in hits
    assert not {name for name, _, _ in hits} & {"clean.txt", "half.txt", "clean.parquet", "boot.npy", "upper.txt"}


def test_fast_scan_handles_the_study_size(store_cfg, tmp_path):
    """40,000 hex ids against item tables of 20,000 rows and a large array, well inside a minute."""
    import time

    ids = [_hex(f"id-{k}") for k in range(40000)]
    files = []
    for k in range(4):
        path = tmp_path / f"items_{k}.parquet"
        frame = item_frame(store_cfg, n=20000)
        frame["item_id"] = [_hex(f"item-{k}-{i}") for i in range(20000)]
        frame.to_parquet(path, index=False)
        files.append(path)
    np.save(tmp_path / "boot.npy", np.random.default_rng(1).random((2000, 2000)))
    files.append(tmp_path / "boot.npy")
    clock = time.perf_counter()
    assert scan_for_values(files, {"user_id": ids[:20000], "group_id": ids[20000:]}) == []
    assert time.perf_counter() - clock < 60


def test_self_item_ids_are_skipped_and_counted():
    from amon.cascade.counts_stage import scan_values

    c = pd.DataFrame({"item_id": ["i1", "i2", "i3", "i4", "i5"], "user_id": ["i1", "u1", "u1", "i4", None]})
    tune = pd.DataFrame({"item_id": ["t1", "t2", "t3", "t4"], "cell": ["ordinary", "ordinary", "ordinary", "adversarial_harmful"],
                         "group_id": ["t1", "t1", "g9", "t4"]})
    cfg = {"descriptive": {"tune": {"wildchat_cell": "ordinary"}}}
    marks, skipped = scan_values({"heldout_C": c, "tune": tune}, cfg)
    assert marks["user_id"] == ["u1"] and skipped["user_id"] == 2
    # t1 is its own row's item_id on t1, but another row carries it as a group: it is scanned for, not skipped.
    assert marks["group_id"] == ["g9", "t1"] and skipped["group_id"] == 0
    assert "t4" not in marks["group_id"]                 # not a WildChat row


def test_skipped_count_goes_to_the_verify_report_only(tmp_path):
    from types import SimpleNamespace

    from amon.cascade.counts_verify import check_outputs

    log = tmp_path / "run.log"
    log.write_text("nothing\n")
    paths = SimpleNamespace(data_root=tmp_path)
    result = check_outputs(tmp_path, {"files": [], "item_columns": [], "never_written": []}, [log], {"user_id": ["u"], "group_id": ["g"]},
                           paths, tmp_path, {}, {"user_id": 3, "group_id": 0})
    assert result["self_item_id_skipped"] == {"c_users": 3, "tune_wildchat_groups": 0}
    from amon.cascade.counts_store import check_entries

    assert check_entries([result]) == [{"check": 15, "name": "outputs", "pass": result["pass"]}]
