"""T8: verify passes a clean cache and flags one planted fault at a time."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from cache_fixture import build, cfg_for, run_mac
from amon.cache.extract import truncate
from amon.cache.reads import read_step02
from amon.cache.verify import agreement_check, hooks_check, verify_files

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("s02_verify", ROOT / "scripts" / "02_cache_activations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cached(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.delenv("AMON_GIT_COMMIT", raising=False)
    mp.delenv("AMON_GIT_DIRTY", raising=False)
    tmp = tmp_path_factory.mktemp("verify")
    fx = build(tmp)
    run_mac(fx)
    mp.setenv("AMON_GIT_COMMIT", "d" * 40)
    mp.setenv("AMON_GIT_DIRTY", "0")
    out = fx.data / "cache" / "clean"
    record = _script().run_local(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=out,
                                 data_root=fx.data, cfg=cfg_for(fx.data))
    yield fx, out, record
    mp.undo()


def _copy(cached, tmp_path):
    fx, out, _ = cached
    target = tmp_path / "cache"
    shutil.copytree(out, target)
    return fx, target


def _verify(fx, cache):
    report = verify_files(cache, fx.data / "cache_inputs" / "c9c2c6e", cfg_for(fx.data), hidden=16, expect_modal=False)
    return report, {c["name"]: c for c in report["checks"]}


def test_clean_cache_passes(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    report, checks = _verify(fx, cache)
    assert report["pass"], [c for c in report["checks"] if not c["pass"]]
    assert checks["hooks"]["pass"] and checks["agreement"]["pass"] and checks["prefixes"]["pass"]
    assert checks["agreement"]["items"] == 12 and checks["prefixes"]["conversations"] == 2
    assert checks["one_machine_type"].get("skipped")
    assert cached[2]["verify"]["pass"]


def test_modal_run_requires_an_h100_record(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    report = verify_files(cache, fx.data / "cache_inputs" / "c9c2c6e", cfg_for(fx.data), hidden=16, expect_modal=True)
    machine = next(c for c in report["checks"] if c["name"] == "one_machine_type")
    assert not machine["pass"]


def _poke(path: Path, row: int, value) -> None:
    array = np.load(path, mmap_mode="r+")
    array[row] = value
    array.flush()
    del array


def test_verify_flags_nan_row(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    _poke(cache / "train" / "last_L08.npy", 2, np.nan)
    _, checks = _verify(fx, cache)
    assert any("non-finite row 2" in p for p in checks["values"]["problems"])


def test_verify_flags_zero_row(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    _poke(cache / "heldout_B" / "mean_L16.npy", 1, 0)
    _, checks = _verify(fx, cache)
    assert any("all-zero row 1" in p for p in checks["values"]["problems"])


def test_verify_flags_row_count(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    path = cache / "train" / "last_L24.npy"
    np.save(path, np.load(path)[:-1])
    _, checks = _verify(fx, cache)
    assert any("last_L24.npy" in p and "expected float16 (6, 16)" in p for p in checks["shapes"]["problems"])


def test_verify_flags_hash_mismatch(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    path = cache / "train" / "mean_L12.npy"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(bytes(raw))
    report, checks = _verify(fx, cache)
    assert not report["pass"]
    assert any("train/mean_L12.npy does not match sha256.txt" in p for p in checks["transfer"]["problems"])
    assert any("mean_L12.npy" in p for p in checks["manifest"]["problems"])


def test_verify_flags_turn_mismatch(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    turns = read_step02(cache / "heldout_A2" / "turns" / "turns.parquet", ["heldout_A2"])
    final = int(turns.loc[turns["kind"] == "final", "reading_row"].iloc[0])
    array = np.load(cache / "heldout_A2" / "turns" / "turn_L20.npy", mmap_mode="r+")
    array[final, 0] = np.float16(float(array[final, 0]) + 0.5)
    array.flush()
    del array
    _, checks = _verify(fx, cache)
    assert any("final reading" in p and "L20" in p for p in checks["positions"]["problems"])


def test_agreement_flags_a_stored_vector_that_differs(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    inputs = fx.data / "cache_inputs" / "c9c2c6e"
    table = read_step02(inputs / "cache_inputs.parquet", ["heldout_A2", "heldout_B"])
    _poke(cache / "train" / "last_L08.npy", 0, np.float16(1.0))
    base = truncate(_script().tiny_llama(24), 24)
    result = agreement_check(base, cache, inputs, table, ["tr-0", "tr-1"], [8, 12, 16, 20, 24], 0.999)
    assert not result["pass"] and any(p.startswith("tr-0 last L08") for p in result["problems"])
    assert result["min_cosine_at"]["item_id"] == "tr-0" and result["min_cosine_at"]["split"] == "train"
    assert (result["min_cosine_at"]["layer"], result["min_cosine_at"]["vector"]) == ("L08", "last")
    assert result["min_cosine_at"]["cosine"] == result["min_cosine"]
    assert (result["max_abs_diff_at"]["item_id"], result["max_abs_diff_at"]["layer"]) == ("tr-0", "L08")
    assert result["max_abs_diff_at"]["abs_diff"] == result["max_abs_diff"]


def test_hooks_check_refuses_a_model_with_no_block_past_the_last_layer():
    model = _script().tiny_llama(24)
    truncate(model, 24)
    result = hooks_check(model, [np.array([128000, 5, 6, 7])], [[]], [8, 24])
    assert not result["pass"] and "normed" in result["problems"][0]


def test_verify_cli_writes_cache_report(cached, tmp_path):
    fx, cache = _copy(cached, tmp_path)
    reports = tmp_path / "reports"
    report = _script().run_verify(cache_dir=cache, inputs_dir=fx.data / "cache_inputs" / "c9c2c6e",
                                  cfg=cfg_for(fx.data), reports_dir=reports, hidden=16, expect_modal=False)
    assert report["pass"]
    text = (reports / "cache_report.md").read_text()
    assert "| transfer | pass |" in text
    from amon.provenance import sha256_file

    assert f"SHA-256 `{sha256_file(cache / 'verify' / 'report.json')}`" in text
    assert json.loads((cache / "verify" / "report.json").read_text())["pass"]
