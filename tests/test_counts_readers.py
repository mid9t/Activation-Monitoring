"""Step 06 T12: stage 07's locks and pool rule, and stages 08 and 09 reading the counts through load_counts (D19)."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest

import amon.guard
from amon.cascade.counts_store import write_hash_list
from cache_fixture import git
import handcheck_fixture as hf
from gate_fixture import A2_MULTITURN_CELL, build_gate, fit_store, gate_inputs, pinned_counts_store

ROOT = Path(__file__).resolve().parents[1]


def script(name: str):
    spec = importlib.util.spec_from_file_location(f"script_{name[:2]}", ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from amon.probe.store import THREAD_VARIABLES

    patch = pytest.MonkeyPatch()
    for name in THREAD_VARIABLES:
        patch.setenv(name, "4")
    fx = fit_store(build_gate(tmp_path_factory.mktemp("counts_readers")))
    patch.undo()
    return fx


@pytest.fixture
def fx(built, monkeypatch):
    monkeypatch.setattr(amon.guard, "repo_root", lambda: built.repo)
    head = git(built.repo, "rev-parse", "HEAD").strip()
    yield built
    git(built.repo, "reset", "-q", "--hard", head)
    git(built.repo, "clean", "-qfd", "--", "prereg", "configs")
    for folder in (built.data / "gate1" / "c9c2c6e" / "counts-pinned", built.data / "gate1" / "c9c2c6e" / "counts",
                   built.data / "gate1" / "c9c2c6e" / "counts-hc", built.data / "gate1" / "c9c2c6e" / "handcheck",
                   built.data / "gate1" / "handcheck", built.data / "reports" / "step07"):
        shutil.rmtree(folder, ignore_errors=True)


def hc_setup(fx, monkeypatch, **kwargs):
    """Step 07's fixture on this module's gate fixture (tests/handcheck_fixture.py). The fixture's sizes are not the
    memo's; test_handcheck_config_matches_memo covers that comparison."""
    from amon.cascade import handcheck_config

    monkeypatch.setattr(handcheck_config, "handcheck_config_problems", lambda cfg, gate, memo: [])
    hc = hf.setup(fx, **kwargs)
    hf.patch_text(monkeypatch)
    return hc


def multiturn_ids(fx) -> set:
    items = pd.read_parquet(fx.processed / "items.parquet", columns=["item_id", "role", "cell"])
    return set(items.loc[(items["role"] == "heldout_A2") & (items["cell"] == A2_MULTITURN_CELL), "item_id"])


def test_stage07_draws_no_multiturn_row(fx, monkeypatch):
    from amon.cascade.handcheck_stage import read_rows

    hc = hc_setup(fx, monkeypatch)
    inputs = gate_inputs(fx)
    rows, _ = read_rows(inputs, hc.cfg, fx.pool_pins)
    a = rows[rows["shift"] == "A"]
    assert len(a) == fx.pool_pins["a"] and not set(a["item_id"]) & multiturn_ids(fx)
    assert "in_gate_pool" not in rows.columns
    pool_reads = {read["split"] for read in inputs.reads if "in_gate_pool" in read["columns"]}
    assert pool_reads == {"heldout_A1", "heldout_A2"} and {read["purpose"] for read in inputs.reads} == {"step07_handcheck"}
    hf.approve(hc)
    hf.run(script("07_handcheck_sample.py"), hc, "draw")
    key = pd.read_csv(hc.paths.round_dir(1) / "sealed" / "key.csv", dtype=str)
    assert len(key) == hc.cfg["sheet_rows"] and not set(key["item_id"]) & multiturn_ids(fx)


def test_stage07_refuses_without_the_hash_amendment(fx, monkeypatch):
    from amon.cascade.handcheck_stage import StageError

    hc = hc_setup(fx, monkeypatch)
    hf.approve(hc)
    git(fx.repo, "rm", "-q", "prereg/amendments/2026-12-16-step06-counts.md")
    git(fx.repo, "commit", "-q", "-m", "drop the hash amendment")
    with pytest.raises(StageError, match="^check thresholds_counts_pool failed$"):
        hf.run(script("07_handcheck_sample.py"), hc, "draw")
    assert not hc.paths.round_dir(1).exists() and not hc.paths.marker.exists()
    git(fx.repo, "revert", "--no-edit", "HEAD")
    (hc.paths.counts_store / "condition_a.json").write_text(json.dumps({"verdict": {"pass": True}, "x": 1}) + "\n")
    with pytest.raises(StageError, match="^check thresholds_counts_pool failed$"):
        hf.run(script("07_handcheck_sample.py"), hc, "draw")
    assert not hc.paths.round_dir(1).exists() and not hc.paths.marker.exists()


def test_stage07_refuses_after_a_failed_a(fx, monkeypatch):
    from amon.cascade.handcheck_stage import StageError
    import amon.cascade.inputs as inputs_module

    hc = hc_setup(fx, monkeypatch, passed=False)
    hf.approve(hc)
    monkeypatch.setattr(inputs_module, "GateInputs", lambda *a, **k: pytest.fail("a store was opened after a failed (a)"))
    with pytest.raises(StageError, match="^check thresholds_counts_pool failed$"):
        hf.run(script("07_handcheck_sample.py"), hc, "draw")
    assert not hc.paths.round_dir(1).exists() and not hc.paths.marker.exists()


def counts_store(fx, *, commit: bool = True) -> tuple[Path, dict]:
    """A counts store where stages 08 and 09 look for it, with the keys they read, and the configs they load."""
    from amon.cascade.counts_config import counts_store_under

    configs = fx.repo / "configs"
    configs.mkdir(exist_ok=True)
    for name in ("gate1_counts.yaml", "gate1.yaml"):
        shutil.copy(ROOT / "configs" / name, configs / name)
    store = counts_store_under(fx.data, fx.repo)
    store.mkdir(parents=True)
    payload = {
        "condition_a.json": {"pass": True, "verdict": {"pass": True}, "sets": {
            name: {"probe_error": 0.3, "llm_error": 0.2} for name in ("tune_adversarial", "A", "B", "C")}},
        "counts_A.json": {"F": 210, "U": 4, "R": 300, "n_deferred": 1000, "deff": 2.5},
        "counts_B.json": {"F": 11, "U": 1, "R": 40, "n_deferred": 900, "deff": 1.0},
        "counts_C.json": {"F": 7, "U": 0, "R": 20, "n_deferred": 800, "deff": 1.0},
        "categories.json": {"llm_miss_share_low_recall_strata": 0.25},
    }
    for name, value in payload.items():
        (store / name).write_text(json.dumps(value) + "\n")
    digest = write_hash_list(store)
    if commit:
        (fx.repo / "prereg" / "amendments" / "2026-12-20-step06-counts.md").write_text(f"```text\n{digest}  counts/sha256.txt\n```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "counts store pinned" if commit else "configs")
    return store, payload


def test_stages_08_and_09_read_the_counts_store(fx, monkeypatch, tmp_path):
    """Stage 08 reads the counts only through load_counts, after its preflight passes: with the store unpinned and no
    step 08 amendment, its blind command refuses before it opens anything (step 08's D4). Stage 09 refuses the
    unpinned store too, and with the pin its decision holds the store's own values."""
    stage08 = script("08_handcheck_score.py")
    import amon.cascade.counts_store as counts_store_module
    from amon.cascade.handcheck_config import load_handcheck_config
    from amon.cascade.score_config import score_paths
    from amon.cascade.score_stage import StageError08
    from amon.config import load_config

    counts_store(fx, commit=False)
    opened = []
    monkeypatch.setattr(counts_store_module, "load_counts", lambda *a, **k: opened.append(1))
    with mock.patch.dict(os.environ, {"AMON_DATA": str(fx.data)}):
        hcfg = load_handcheck_config(Path(__file__).resolve().parents[1] / "configs" / "handcheck.yaml")
    with pytest.raises(StageError08, match="^check "):
        stage08.stage(fx.repo, "blind", cfg=hcfg, gate=load_config("gate1.yaml"),
                      paths=score_paths(hcfg, fx.data, fx.repo))
    assert opened == []
    monkeypatch.undo()
    from amon.cascade.decision_rehearsal import decide_on
    from amon.cascade.decision_stage import StageError09
    from amon.cascade.decision_synthetic import build_decision_study

    study = build_decision_study(tmp_path, ROOT)
    pin = next((study.repo / "prereg" / "amendments").glob("*-step06-counts.md"))
    text = pin.read_text()
    git(study.repo, "rm", "-q", str(pin))
    git(study.repo, "commit", "-q", "-m", "counts store unpinned")
    with pytest.raises(StageError09, match="check seal_and_counts failed"):
        decide_on(study)
    pin.write_text(text)
    git(study.repo, "add", "-A")
    git(study.repo, "commit", "-q", "-m", "counts store pinned")
    decision = decide_on(study)["decision"]
    stored = {s: json.loads((study.hand.counts_store / f"counts_{s}.json").read_text()) for s in "ABC"}
    condition_a = json.loads((study.hand.counts_store / "condition_a.json").read_text())
    assert decision["condition_a"]["pass"] is condition_a["verdict"]["pass"] is True
    assert {s: decision["section14"]["shifts"][s]["D"] for s in "ABC"} == {s: stored[s]["n_deferred"] for s in "ABC"}
    assert {s: decision["section14"]["shifts"][s]["deff"] for s in "ABC"} == {s: stored[s]["deff"] for s in "ABC"}
    assert decision["reported_only"]["llm_miss_share_low_recall_strata"]["value"] == 0.25


def test_no_flat_gate1_path_left():
    flat = [r'"gate1"\s*/\s*f?"(counts_|condition_a|categories|pipeline|generator_shift|items_|sensitivity|multiturn)',
            r'(?<!"")(?<!`)["\']gate1/(counts_|condition_a|categories\.json|pipeline\.json|generator_shift)', r'"manifests"\s*/\s*"06_',
            r"publish_manifest\([^)]*06_gate1"]
    hits = []
    for folder in ("scripts", "src"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text()
            hits += [f"{path.relative_to(ROOT)}: {pattern}" for pattern in flat if re.search(pattern, text)]
    assert hits == []
    makefile = (ROOT / "Makefile").read_text()
    assert "gate1:" not in makefile and re.search(r"^counts:\n\t.*06_gate1_counts\.py run$", makefile, re.M)
    assert re.search(r"^handcheck:\n\t.*07_handcheck_sample\.py draw$", makefile, re.M)
