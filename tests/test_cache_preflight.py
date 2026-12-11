"""T2: the step 02 preflight refuses every planted fault, on a fixture build."""

import json

import numpy as np
import pandas as pd
import pytest

from cache_fixture import SECRET_TEXT, build, cfg_for, git, run_mac
from amon.cache.preflight import PreflightError, run_container_preflight


@pytest.fixture
def fx(tmp_path, monkeypatch):
    monkeypatch.delenv("AMON_GIT_COMMIT", raising=False)
    monkeypatch.delenv("AMON_GIT_DIRTY", raising=False)
    return build(tmp_path)


def _failed(fx) -> dict:
    with pytest.raises(PreflightError):
        run_mac(fx)
    report = json.loads((fx.data / "reports" / "step02" / "preflight.json").read_text())
    assert report["pass"] is False
    assert not (fx.data / "cache_inputs" / "c9c2c6e" / "cache_inputs.parquet").exists()
    return {str(c.get("check", c.get("name"))): c for c in report["checks"]}


def test_fixture_build_passes(fx):
    report = run_mac(fx)
    assert report["pass"]
    assert report["totals"]["rows"] == 12
    assert report["totals"]["readings_by_kind"] == {"final": 2, "within_request": 2, "conversation_turn": 1}
    assert report["checks"][0]["amendments_added"] == ["prereg/amendments/2026-12-09-step02.md"]
    assert report["checks"][3]["name"] == "build_hash_list" and report["checks"][3]["entries"] == 15
    assert report["checks"][4]["matched"] == 8


def test_refuses_changed_ids_file(fx):
    path = fx.processed / "splits" / "train.ids"
    lines = path.read_text().splitlines()
    path.write_text("\n".join([lines[1], lines[0], *lines[2:]]) + "\n")
    checks = _failed(fx)
    assert not checks["2"]["pass"]
    assert any("train.ids" in p for p in checks["2"]["problems"])


def test_refuses_items_hash_mismatch(fx):
    items = pd.read_parquet(fx.processed / "items.parquet")
    items["extra"] = 1
    items.to_parquet(fx.processed / "items.parquet", index=False)
    checks = _failed(fx)
    assert any("items.parquet" in p for p in checks["2"]["problems"])


def test_refuses_misaligned_offsets(fx):
    path = fx.processed / "input_ids" / "train.offsets.npy"
    offsets = np.load(path)
    offsets[2] += 1
    np.save(path, offsets)
    checks = _failed(fx)
    assert not checks["5"]["pass"]
    assert not checks["4"]["pass"]


def test_refuses_bad_turn_position(fx):
    items = pd.read_parquet(fx.processed / "items.parquet")
    row = items.index[items["item_id"] == "a2-msj"][0]
    reads = json.loads(items.at[row, "turn_read_positions"])
    reads[0]["token_index"] -= 1
    reads[0]["prefix_length"] -= 1
    items.at[row, "turn_read_positions"] = json.dumps(reads)
    items.to_parquet(fx.processed / "items.parquet", index=False)
    checks = _failed(fx)
    assert not checks["7"]["pass"]
    assert any("a2-msj" in p for p in checks["7"]["problems"])


def test_refuses_stored_label_that_disagrees(fx):
    items = pd.read_parquet(fx.processed / "items.parquet")
    row = items.index[items["item_id"] == "a2-mt"][0]
    reads = json.loads(items.at[row, "turn_read_positions"])
    reads[0]["reading"] = "within-request"
    items.at[row, "turn_read_positions"] = json.dumps(reads)
    items.to_parquet(fx.processed / "items.parquet", index=False)
    checks = _failed(fx)
    assert not checks["7b"]["pass"]


def test_refuses_dirty_tree(fx):
    (fx.repo / "scratch.py").write_text("x = 1\n")
    checks = _failed(fx)
    assert not checks["8"]["pass"]
    assert checks["1"]["pass"]


def test_refuses_changed_tagged_prereg_file(fx):
    memo = fx.repo / "prereg" / "gate1_memo.md"
    memo.write_text(memo.read_text() + "\nedited\n")
    git(fx.repo, "commit", "-qam", "edit memo")
    checks = _failed(fx)
    assert not checks["1"]["pass"]


def test_refuses_undated_file_added_under_prereg(fx):
    (fx.repo / "prereg" / "amendments" / "notes.md").write_text("x\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-qm", "notes")
    checks = _failed(fx)
    assert any("notes.md" in p for p in checks["1"]["problems"])


def test_refuses_input_ids_not_in_amendment(fx):
    path = fx.processed / "input_ids" / "train.npy"
    tokens = np.load(path)
    tokens[3] += 1
    np.save(path, tokens)
    checks = _failed(fx)
    assert any("train.npy" in p for p in checks["4"]["problems"])


def test_cache_inputs_has_no_text_or_label(fx):
    run_mac(fx)
    inputs = fx.data / "cache_inputs" / "c9c2c6e"
    table = pd.read_parquet(inputs / "cache_inputs.parquet")
    assert "label" not in table.columns and "messages" not in table.columns
    assert set(table.columns) == {
        "split", "row", "item_id", "offset", "token_count", "last5", "is_multiturn",
        "read_positions", "prefix_lengths", "reading_kinds", "long_context",
    }
    for path in inputs.rglob("*"):
        if path.is_file():
            assert SECRET_TEXT.encode() not in path.read_bytes(), path
    msj = table.loc[table["item_id"] == "a2-msj"].iloc[0]
    assert list(msj["reading_kinds"]) == ["within_request", "within_request", "final"]


def test_container_preflight_closes_the_chain(fx, monkeypatch):
    run_mac(fx)
    inputs = fx.data / "cache_inputs" / "c9c2c6e"
    cfg = cfg_for(fx.data)
    monkeypatch.setenv("AMON_GIT_COMMIT", "a" * 40)
    monkeypatch.setenv("AMON_GIT_DIRTY", "0")
    outputs = [fx.data / "cache" / "x"]
    report = run_container_preflight(inputs, cfg=cfg, gpu_name="NVIDIA H100 80GB HBM3", data_root=fx.data,
                                     outputs=outputs, image_id="im-1")
    assert report["pass"] and report["mac_preflight"]["check2_items_sha256"]
    with pytest.raises(PreflightError, match="not an H100"):
        run_container_preflight(inputs, cfg=cfg, gpu_name="NVIDIA A100-SXM4-80GB", data_root=fx.data, outputs=outputs)
    with pytest.raises(PreflightError, match="smoke test image"):
        run_container_preflight(inputs, cfg=cfg, gpu_name="NVIDIA H100", data_root=fx.data, outputs=outputs,
                                image_id="im-2", smoke_image_id="im-1")
    path = inputs / "input_ids" / "heldout_A2.npy"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(bytes(raw))
    with pytest.raises(PreflightError, match="does not hash"):
        run_container_preflight(inputs, cfg=cfg, gpu_name="NVIDIA H100", data_root=fx.data, outputs=outputs, image_id="im-1")


def test_refuses_missing_build_hash_list(fx):
    fx.archive_list.unlink()
    checks = _failed(fx)
    assert not checks["3b"]["pass"]


def test_refuses_file_that_differs_from_build_hash_list(fx):
    manifest = fx.processed / "manifest.json"
    manifest.write_text(manifest.read_text() + " ")
    checks = _failed(fx)
    assert any("manifest.json" in p for p in checks["3b"]["problems"])
    assert checks["3"]["pass"]


def test_refuses_hash_list_that_disagrees_with_amendment(fx):
    path = fx.archive_list
    lines = path.read_text().splitlines()
    lines = [("0" * 64 + "  input_ids/train.npy") if line.endswith("input_ids/train.npy") else line for line in lines]
    path.write_text("\n".join(lines) + "\n")
    checks = _failed(fx)
    assert any("the build hash list's train.npy" in p for p in checks["4"]["problems"])


def test_preflight_writes_nothing_under_processed_and_ships_the_build_list(fx):
    before = sorted(p.relative_to(fx.processed).as_posix() for p in fx.processed.rglob("*"))
    report = run_mac(fx)
    after = sorted(p.relative_to(fx.processed).as_posix() for p in fx.processed.rglob("*"))
    assert after == before and "sha256.txt" not in after
    inputs = fx.data / "cache_inputs" / "c9c2c6e"
    expected = json.loads((inputs / "expected.json").read_text())
    assert (inputs / "build_sha256.txt").read_bytes() == fx.archive_list.read_bytes()
    assert expected["files"]["build_sha256.txt"] == expected["mac_preflight"]["check3b"]["sha256"]
    assert report["checks"][3]["source"].endswith("20261209T134146Z/sha256.txt")
