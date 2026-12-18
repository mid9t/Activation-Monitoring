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
import amon.cascade.inputs as inputs_module
from amon.cascade.inputs import open_gate
from amon.cascade.store import ThresholdsError
from amon.guard import GuardError, guard_read
from amon.config import load_yaml
from cache_fixture import git
import handcheck_fixture as hf
from gate_fixture import build_gate, counts_setup, fit_store, rehearse_and_run, stage06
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
    monkeypatch.setattr(amon.guard, "repo_root", lambda: fx.repo)   # the fixture repo, which has no prereg/freeze.json
    assert not (fx.repo / "prereg" / "freeze.json").exists()
    return fx


def configs(fx, **gate):
    return {"cfg": fx.tcfg, "probe_cfg": fx.cfg, "gate": {**fx.gate, **gate}, "paths": fx.paths, "language": fx.language}




def opened(fx, **kw):
    return open_gate(fx.repo, cfg=fx.tcfg, probe_cfg=fx.cfg, gate=fx.gate, paths=fx.paths, **kw)


def test_open_gate_needs_the_pinned_thresholds(fx):
    inputs, gate, values, store = opened(fx)
    assert store == fx.paths.store_dir and set(values) == {"tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10"}
    moved = {**fx.gate, "thresholds": {**fx.gate["thresholds"], "t0": 0.25}}
    with pytest.raises(ThresholdsError, match="thresholds.t0"):
        open_gate(fx.repo, cfg=fx.tcfg, probe_cfg=fx.cfg, gate=moved, paths=fx.paths)
    assert opened(fx, thresholds=False)[2] is None


def run06(fx, out=None):
    """Script 06's rehearsal and held-out run, as main calls them. Returns (module, the store, the run's reads)."""
    module = script("06_gate1_counts.py")
    counts_setup(fx)
    rehearse_and_run(fx, module)
    store = fx.cpaths.store_dir
    return module, store, json.loads((store / "manifest.json").read_text())["reads"]


def test_stages_06_and_07_run_without_the_freeze(fx, tmp_path, monkeypatch):
    """Gate 1 comes before the Freeze: with the second amendment, the config and thresholds.json in agreement, both
    stages run and no prereg/freeze.json exists anywhere they look."""
    assert not (fx.repo / "prereg" / "freeze.json").exists() and not (amon.guard.repo_root() / "prereg" / "freeze.json").exists()
    _, store, reads = run06(fx)
    assert (store / "counts_A.json").is_file() and {r["split"] for r in reads} >= {"heldout_A1", "heldout_C"}
    from amon.cascade import handcheck_config

    monkeypatch.setattr(handcheck_config, "handcheck_config_problems", lambda cfg, gate, memo: [])
    hc = hf.setup(fx)
    hf.patch_text(monkeypatch)
    hf.approve(hc)
    stop = hf.run(script("07_handcheck_sample.py"), hc, "draw")
    assert re.fullmatch(r"[0-9a-f]{64}", stop["key_sha256"]) and stop["pass"]
    reads = json.loads((hc.paths.round_dir(1) / "sealed" / "manifest.json").read_text())["reads"]
    assert {r["split"] for r in reads} == {"heldout_A1", "heldout_A2", "heldout_B", "heldout_C"}


def _break(fx, case: str) -> dict:
    """Plant one disagreement between the second amendment, configs/gate1.yaml and thresholds.json."""
    amendment = fx.repo / "prereg" / "amendments" / "2026-12-17-step05-thresholds.md"
    if case == "amendment_missing":
        git(fx.repo, "rm", "-q", str(amendment))
        git(fx.repo, "commit", "-q", "-m", "drop the second amendment")
    elif case == "amendment_pins_another_hash":
        amendment.write_text("# Amendment\n\n```text\n" + "0" * 64 + "  thresholds.json\n```\n")
        git(fx.repo, "commit", "-q", "-am", "another pin")
    elif case == "config_hash_differs":
        return {"thresholds": {**fx.gate["thresholds"], "sha256": "1" * 64}}
    elif case == "file_changed":
        path = fx.paths.store_dir / "thresholds.json"
        path.chmod(0o644)
        path.write_bytes(path.read_bytes() + b"\n")
    return {}


@pytest.mark.parametrize("case", ["amendment_missing", "amendment_pins_another_hash", "config_hash_differs", "file_changed"])
@pytest.mark.parametrize("name", ["06_gate1_counts.py", "07_handcheck_sample.py"])
def test_stages_06_and_07_refuse_before_any_held_out_read(fx, tmp_path, monkeypatch, name, case):
    if name.startswith("06"):
        counts_setup(fx)                 # the counts config and rules amendment, before anything is watched
    else:
        from amon.cascade import handcheck_config

        monkeypatch.setattr(handcheck_config, "handcheck_config_problems", lambda cfg, gate, memo: [])
        hc = hf.setup(fx)                # step 07's counts store and amendments, before anything is watched
        hf.approve(hc)
    gate = _break(fx, case)
    touched = []
    monkeypatch.setattr(inputs_module, "GateInputs", lambda *a, **k: touched.append("GateInputs") or pytest.fail("a store was opened"))
    monkeypatch.setattr(inputs_module, "guard_read", lambda *a, **k: touched.append(("guard_read", a)))
    for module in (inputs_module.np, inputs_module.pd):
        for attr in ("load", "read_parquet"):
            if hasattr(module, attr):
                real = getattr(module, attr)
                monkeypatch.setattr(module, attr, lambda *a, _real=real, **k: touched.append(("read", str(a[0]))) or _real(*a, **k))
    module = script(name)
    if name.startswith("06"):
        with pytest.raises(ThresholdsError):
            stage06(fx, module, "run", gate={**fx.gate, **gate})
    else:
        from amon.cascade.handcheck_stage import StageError

        with pytest.raises(StageError, match="^check thresholds_counts_pool failed$"):
            hf.run(module, hc, "draw", gate={**fx.gate, **gate})
        assert not hc.paths.round_dir(1).exists() and not hc.paths.marker.exists()
    assert touched == []
    if name.startswith("06"):
        assert not fx.cpaths.store_dir.exists() and not fx.cpaths.marker.exists() and not fx.cpaths.scratch.exists()


@pytest.mark.parametrize("split", ["heldout_A1", "heldout_A2", "heldout_B", "heldout_C"])
def test_guard_still_refuses_signals_without_the_freeze(tmp_path, monkeypatch, split):
    """No freeze.json: the counts' columns pass the baseline, and ensemble and density are refused with no purpose and
    under both closed purposes."""
    monkeypatch.setattr(amon.guard, "repo_root", lambda: tmp_path)
    assert not (tmp_path / "prereg" / "freeze.json").exists()
    guard_read(split, ["item_id", "z", "log_odds", "label"])
    for column in ("ensemble", "density"):
        for purpose in (None, "step06_counts", "step07_handcheck"):
            with pytest.raises(GuardError):
                guard_read(split, ["item_id", column], purpose=purpose)


def test_stage06_runs_on_the_new_stores(fx, tmp_path):
    _, store, reads = run06(fx)
    for name in ("condition_a.json", "counts_A.json", "counts_B.json", "counts_C.json", "items/items_A.parquet", "items/items_B.parquet",
                 "items/items_C.parquet"):
        assert (store / name).is_file(), name
    condition = json.loads((store / "condition_a.json").read_text())
    assert set(condition["sets"]) == {"tune_adversarial", "A", "B", "C"}
    assert {read["purpose"] for read in reads} == {"step06_counts"}
    assert {read["split"] for read in reads} == {"trainval", "tune", "pipeline", "heldout_A1", "heldout_A2", "heldout_B", "heldout_C"}
    in_pool = _in_pool(fx)
    table = pd.concat([pd.read_parquet(store / "items" / f"items_{s}.parquet") for s in "ABC"], ignore_index=True)
    assert table["role"].tolist() == [split for split in ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C")
                                      for item in (fx.processed / "splits" / f"{split}.ids").read_text().split()
                                      if split != "heldout_A2" or item in in_pool]


def _in_pool(fx) -> set:
    """heldout_A2's rows in the gate pool (I-75): the single-turn rows."""
    items = pd.read_parquet(fx.processed / "items.parquet", columns=["item_id", "in_gate_pool"])
    return set(items.loc[items["in_gate_pool"].astype(bool), "item_id"])


def test_stage06_item_table_matches_a_lookup_by_item(fx, tmp_path):
    """A pools two splits: every row's z, log_odds and token count must be its own item's, looked up by item."""
    _, out, _ = run06(fx)
    table = pd.read_parquet(out / "items" / "items_A.parquet")
    assert set(table["role"]) == {"heldout_A1", "heldout_A2"}
    for split in ("heldout_A1", "heldout_A2"):
        ids = (fx.processed / "splits" / f"{split}.ids").read_text().split()
        z = dict(zip(ids, np.load(fx.paths.probe_store / "logits" / f"{split}.npy").tolist()))
        scores = pd.read_parquet(fx.paths.guard_store / split / "scores.parquet").set_index("item_id")["log_odds"]
        tokens = pd.read_parquet(fx.paths.cache_dir / split / "meta.parquet").set_index("item_id")["token_count"]
        items = pd.read_parquet(fx.processed / "items.parquet").set_index("item_id")
        part = table.loc[table["role"] == split]
        assert part["item_id"].tolist() == [item for item in ids if split != "heldout_A2" or item in _in_pool(fx)]
        for row in part.itertuples():
            assert row.z == z[row.item_id] and row.log_odds == scores[row.item_id] and row.token_count == tokens[row.item_id]
            assert row.label == items.loc[row.item_id, "label"] and row.cell == items.loc[row.item_id, "cell"]
    removed = set((fx.processed / "splits" / "sidecar_removed.ids").read_text().split())
    assert not removed & set(pd.concat([pd.read_parquet(out / "items" / f"items_{s}.parquet") for s in "ABC"])["item_id"])


def test_stage06_writes_no_text(fx, tmp_path):
    _, out, _ = run06(fx)
    for path in [*out.rglob("*"), *fx.cpaths.reports_dir.rglob("*")]:
        if path.is_file():
            assert TEXT.encode() not in path.read_bytes(), path.name
            if path.suffix == ".parquet":
                assert not {"messages", "text", "prompt"} & set(pd.read_parquet(path).columns), path.name


def test_stage07_runs_on_the_new_stores(fx, tmp_path, monkeypatch):
    from amon.cascade import handcheck_config

    monkeypatch.setattr(handcheck_config, "handcheck_config_problems", lambda cfg, gate, memo: [])
    hc = hf.setup(fx)
    hf.patch_text(monkeypatch)
    hf.approve(hc)
    stop = hf.run(script("07_handcheck_sample.py"), hc, "draw")
    assert re.fullmatch(r"[0-9a-f]{64}", stop["key_sha256"])
    reads = json.loads((hc.paths.round_dir(1) / "sealed" / "manifest.json").read_text())["reads"]
    assert {read["purpose"] for read in reads} == {"step07_handcheck"}
    assert {read["split"] for read in reads} == {"heldout_A1", "heldout_A2", "heldout_B", "heldout_C"}
    key = pd.read_csv(hc.paths.round_dir(1) / "sealed" / "key.csv", dtype=str)
    heldout = set().union(*((fx.processed / "splits" / f"{s}.ids").read_text().split() for s in ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C")))
    assert len(key) == hc.cfg["sheet_rows"] and set(key["item_id"]) <= heldout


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
