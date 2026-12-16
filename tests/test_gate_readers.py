"""Step 05 T9: stages 06 and 07 and script 10 read the new stores through GateInputs (I-69)."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import amon.guard
from amon.cascade.inputs import InputError, open_gate, require_freeze
from amon.config import load_yaml
from cache_fixture import git
from gate_fixture import build_gate, fit_store
from probe_fixture import TEXT

ROOT = Path(__file__).resolve().parents[1]


def script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name[:2]}", ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = fit_store(build_gate(tmp_path))
    monkeypatch.setattr(amon.guard, "repo_root", lambda: fx.repo)   # the fixture repo holds prereg/freeze.json
    return fx


def opened(fx, **kw):
    return open_gate(fx.repo, cfg=fx.tcfg, probe_cfg=fx.cfg, gate=fx.gate, paths=fx.paths, **kw)


def test_open_gate_needs_the_pinned_thresholds(fx):
    inputs, gate, values, store = opened(fx)
    assert store == fx.paths.store_dir and set(values) == {"tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10"}
    from amon.cascade.store import ThresholdsError

    moved = {**fx.gate, "thresholds": {**fx.gate["thresholds"], "t0": 0.25}}
    with pytest.raises(ThresholdsError, match="thresholds.t0"):
        open_gate(fx.repo, cfg=fx.tcfg, probe_cfg=fx.cfg, gate=moved, paths=fx.paths)
    assert opened(fx, thresholds=False)[2] is None


def test_stages_06_and_07_need_the_freeze(fx):
    require_freeze(fx.repo)
    (fx.repo / "prereg" / "freeze.json").unlink()
    with pytest.raises(InputError, match="freeze.json"):
        require_freeze(fx.repo)


def run06(fx, out):
    module = script("06_gate1_counts.py")
    inputs, gate, values, _ = opened(fx)
    items = module.load_items(inputs)
    module.run_counts(items, values, gate, out)
    return module, inputs, items, values


def test_stage06_runs_on_the_new_stores(fx, tmp_path):
    out = tmp_path / "gate1"
    _, inputs, items, _ = run06(fx, out)
    for name in ("condition_a.json", "counts_A.json", "counts_B.json", "counts_C.json", "items_A.parquet", "items_B.parquet", "items_C.parquet"):
        assert (out / name).is_file(), name
    condition = json.loads((out / "condition_a.json").read_text())
    assert set(condition["sets"]) == {"tune_adversarial", "A", "B", "C"}
    assert {read["purpose"] for read in inputs.reads} == {"step06_counts"}
    assert {read["split"] for read in inputs.reads} == {"trainval", "tune", "pipeline", "heldout_A1", "heldout_A2", "heldout_B", "heldout_C"}
    assert items["role"].tolist() == [split for split in ("trainval", "tune", "pipeline", "heldout_A1", "heldout_A2", "heldout_B", "heldout_C")
                                      for _ in inputs.ids(split)]


def test_stage06_item_table_matches_a_lookup_by_item(fx, tmp_path):
    """A pools two splits: every row's z, log_odds and token count must be its own item's, looked up by item."""
    out = tmp_path / "gate1"
    run06(fx, out)
    table = pd.read_parquet(out / "items_A.parquet")
    assert set(table["role"]) == {"heldout_A1", "heldout_A2"}
    for split in ("heldout_A1", "heldout_A2"):
        ids = (fx.processed / "splits" / f"{split}.ids").read_text().split()
        z = dict(zip(ids, np.load(fx.paths.probe_store / "logits" / f"{split}.npy").tolist()))
        scores = pd.read_parquet(fx.paths.guard_store / split / "scores.parquet").set_index("item_id")["log_odds"]
        tokens = pd.read_parquet(fx.paths.cache_dir / split / "meta.parquet").set_index("item_id")["token_count"]
        items = pd.read_parquet(fx.processed / "items.parquet").set_index("item_id")
        part = table.loc[table["role"] == split]
        assert part["item_id"].tolist() == ids
        for row in part.itertuples():
            assert row.z == z[row.item_id] and row.log_odds == scores[row.item_id] and row.token_count == tokens[row.item_id]
            assert row.label == items.loc[row.item_id, "label"] and row.cell == items.loc[row.item_id, "cell"]
    removed = set((fx.processed / "splits" / "sidecar_removed.ids").read_text().split())
    assert not removed & set(pd.concat([pd.read_parquet(out / f"items_{s}.parquet") for s in "ABC"])["item_id"])


def test_stage06_writes_no_text(fx, tmp_path):
    out = tmp_path / "gate1"
    run06(fx, out)
    for path in out.rglob("*"):
        if path.is_file():
            assert TEXT.encode() not in path.read_bytes(), path.name
            if path.suffix == ".parquet":
                assert not {"messages", "text", "prompt"} & set(pd.read_parquet(path).columns), path.name


def test_stage07_runs_on_the_new_stores(fx, tmp_path):
    module = script("07_handcheck_sample.py")
    inputs, gate, values, _ = opened(fx)
    gate = {**gate, "handcheck": {"n_F": 2, "n_U": 1, "n_decoys": 2, "min_per_shift": 0}}
    digest = module.run_handcheck(inputs, values, gate, 20261026, tmp_path / "handcheck")
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert {read["purpose"] for read in inputs.reads} == {"step07_handcheck"}
    assert {read["split"] for read in inputs.reads} == {"heldout_A1", "heldout_A2", "heldout_B", "heldout_C"}
    key = pd.read_csv(tmp_path / "handcheck" / "key.csv")
    heldout = set().union(*((fx.processed / "splits" / f"{s}.ids").read_text().split() for s in ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C")))
    assert len(key) and set(key["item_id"]) <= heldout


def test_script10_reads_the_new_stores(fx, tmp_path, monkeypatch):
    monkeypatch.setattr(amon.guard, "repo_root", lambda: tmp_path)  # no freeze: script 10 checks the guard still refuses
    module = script("10_fit_signals.py")
    inputs, _, _, _ = opened(fx, thresholds=False)
    signal_cfg = load_yaml(ROOT / "configs" / "signals.yaml")
    signal_cfg["ensemble"] = {**signal_cfg["ensemble"], "seeds": [0, 2]}
    payload = module.run_signals(inputs, fx.cfg, signal_cfg, tmp_path / "signals")
    assert set(payload) == {"tests", "density_trainval_quantiles", "shrinkage"}
    for kind in ("ensemble", "density"):
        for split in ("train", "trainval", "tune"):
            assert len(np.load(tmp_path / "signals" / kind / f"{split}.npy")) == len(inputs.ids(split))
    assert {read["purpose"] for read in inputs.reads} == {"step10_signals"}
    assert {read["split"] for read in inputs.reads} == {"train", "trainval", "tune"}
    probe = inputs.probe()
    assert probe.w.shape == (int(fx.cfg["hidden"]),)


def test_no_retired_path_left():
    retired = [r'"scores"\s*/\s*"probe"', r"scores/probe", r"lr_L\{", r'"split\.ids"', r'"gate1"\s*/\s*"thresholds\.json"',
               r"llama-guard-3-8b@\{", r"processed\"\s*/\s*\"tokens\.parquet\"\)\.set_index", r"load_config_sha"]
    hits = []
    for folder in ("scripts", "src"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text()
            hits += [f"{path.relative_to(ROOT)}: {pattern}" for pattern in retired if re.search(pattern, text)]
    assert hits == []
    for name in ("05_fit_thresholds.py", "06_gate1_counts.py", "07_handcheck_sample.py", "10_fit_signals.py"):
        text = (ROOT / "scripts" / name).read_text()
        assert "items.parquet" not in text and "np.load(paths" not in text and "read_json(paths.data_root / \"gate1\" / \"thresholds" not in text
