"""Step 03 T10: verify.py finds one planted fault each, on the CPU fixture's local run."""

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amon.llm.verify import verify_scores
from llm_fixture import build, cfg_for, run_build

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("score_script", ROOT / "scripts" / "03_score_llamaguard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scored(tmp_path_factory, guard_tok):
    import os

    root = tmp_path_factory.mktemp("verify")
    fx = build(root, guard_tok)
    fx.inputs = run_build(fx, guard_tok)
    fx.cfg = cfg_for(fx)
    fx.out = root / "llm"
    old = {k: os.environ.get(k) for k in ("AMON_GIT_COMMIT", "AMON_GIT_DIRTY")}
    os.environ.update(AMON_GIT_COMMIT="b" * 40, AMON_GIT_DIRTY="0")
    try:
        _script().run_local(inputs_dir=fx.inputs, out_dir=fx.out, data_root=fx.data, cfg=fx.cfg)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return fx


@pytest.fixture
def out(scored, tmp_path):
    copy = tmp_path / "llm"
    shutil.copytree(scored.out, copy)
    return copy


def _verify(scored, out):
    expected = json.loads((scored.inputs / "expected.json").read_text())
    pins = {n: expected["files"][n] for n in expected["pinned"]}
    report = verify_scores(out, scored.inputs, scored.cfg, expect_modal=False, pins=pins, where="test")
    return {c["name"]: c for c in report["checks"]}, report


def _rewrite(out, rel, change, relist=True):
    """Change one parquet; with relist, sha256.txt follows, so only the planted check sees it."""
    path = out / rel
    frame = pd.read_parquet(path)
    changed = change(frame)
    frame = frame if changed is None else changed
    frame.to_parquet(path, index=False)
    if relist:
        _relist(out)


def _relist(out):
    from amon.cache.manifest import write_hash_list as relist

    relist(out)


def test_clean_run_passes_every_check_but_the_random_models_gates(scored, out):
    checks, report = _verify(scored, out)
    failing = sorted(n for n, c in checks.items() if not c["pass"])
    assert failing == ["gates", "manifest"]  # a random model fails the gates; a local run has no tag or weights list
    assert checks["manifest"]["problems"] == ["no gate1_prereg_tag commit", "no weights list"]
    assert checks["rows"]["rows"] == 13 and checks["rows"]["readings"] == 5
    assert checks["final_readings"]["rows"] == 2


def test_verify_flags_nan_score(scored, out):
    def plant(f):
        f.loc[1, "lp_safe"] = np.nan

    _rewrite(out, "train/scores.parquet", plant)
    checks, _ = _verify(scored, out)
    assert not checks["values"]["pass"] and "NaN" in checks["values"]["problems"][0] and "tr-1" in checks["values"]["problems"][0]


def test_verify_flags_row_order(scored, out):
    _rewrite(out, "trainval/scores.parquet", lambda f: f.iloc[::-1].reset_index(drop=True))
    checks, _ = _verify(scored, out)
    assert not checks["rows"]["pass"] and "trainval: rows differ from .ids order, first at row 0" in checks["rows"]["problems"]


def test_verify_flags_mixed_policy_hash(scored, out):
    path = out / "heldout_C" / "manifest.json"
    m = json.loads(path.read_text())
    m["policy_sha256"] = "0" * 64
    path.write_text(json.dumps(m))
    _relist(out)
    checks, _ = _verify(scored, out)
    assert not checks["hashes"]["pass"] and "mixed policy or template hashes" in checks["hashes"]["problems"][0]


def test_verify_flags_reading_mismatch(scored, out):
    def plant(f):
        f.loc[0, "kind"] = "conversation_turn"

    _rewrite(out, "heldout_A2/readings.parquet", plant)
    checks, _ = _verify(scored, out)
    assert not checks["rows"]["pass"] and "readings differ" in " ".join(checks["rows"]["problems"])


def test_verify_flags_final_reading_that_differs(scored, out):
    def plant(f):
        f.loc[f["item_id"] == "a2-msj", "lp_unsafe"] -= 1e-12
        f["log_odds"] = f["lp_unsafe"] - f["lp_safe"]

    _rewrite(out, "heldout_A2/scores.parquet", plant)
    checks, _ = _verify(scored, out)
    assert not checks["final_readings"]["pass"] and "a2-msj" in checks["final_readings"]["problems"][0]


def test_verify_flags_hash_mismatch(scored, out):
    def plant(f):
        f.loc[0, "mass2"] = f.loc[0, "mass2"] * 0.999

    _rewrite(out, "train/scores.parquet", plant, relist=False)
    checks, _ = _verify(scored, out)
    assert not checks["transfer"]["pass"] and "does not match sha256.txt" in checks["transfer"]["problems"][0]


def test_verify_records_extreme_location(scored, out):
    def plant(f):
        f.loc[2, "mass2"] = 1e-6

    _rewrite(out, "trainval/scores.parquet", plant)
    checks, _ = _verify(scored, out)
    at = checks["values"]["lowest_mass2"]
    assert (at["item_id"], at["split"], at["kind"], at["value"]) == ("tv-2", "trainval", "row", 1e-6)
    assert set(checks["agreement"]["largest_log_odds_diff"]) >= {"item_id", "split", "turn", "kind", "diff"}
    assert set(checks["prefixes"]["largest_log_odds_diff"]) >= {"item_id", "split", "turn", "kind", "diff"}


def test_verify_flags_a_label_column(scored, out):
    def plant(f):
        f["label"] = 1

    _rewrite(out, "train/scores.parquet", plant)
    checks, _ = _verify(scored, out)
    assert not checks["no_label_or_text"]["pass"]


def test_verify_flags_inputs_that_differ_from_the_pins(scored, out):
    expected = json.loads((scored.inputs / "expected.json").read_text())
    pins = {n: expected["files"][n] for n in expected["pinned"]}
    report = verify_scores(out, scored.inputs, scored.cfg, expect_modal=False, pins={**pins, "head.npy": "0" * 64})
    inputs = next(c for c in report["checks"] if c["name"] == "inputs")
    assert not inputs["pass"] and "head.npy: not equal to the amendment's pin" in inputs["problems"]


def test_verify_imports_no_tokenizer():
    import ast

    tree = ast.parse((ROOT / "src" / "amon" / "llm" / "verify.py").read_text())
    modules = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in modules if m and (m.startswith(("transformers", "tokenizers", "amon.data", "amon.probe")))}


def test_modal_verify_mode_runs_on_cpu_after_the_amendment():
    import ast

    source = (ROOT / "src" / "amon" / "llm" / "modal_app.py").read_text()
    tree = ast.parse(source)
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "guard_verify")
    deco = next(d for d in func.decorator_list if isinstance(d, ast.Call))
    keywords = {k.arg: ast.unparse(k.value) for k in deco.keywords}
    assert "gpu" not in keywords and keywords["retries"] == "0"
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = {ast.unparse(n.func): n.lineno for n in ast.walk(main) if isinstance(n, ast.Call)}
    assert calls["step03_amendment"] < calls["guard_verify.remote"] < calls["guard_cpu_stage.remote"]
