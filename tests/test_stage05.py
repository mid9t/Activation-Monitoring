"""Step 05 T8: stage 05 end to end on the fixture stores."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

import amon.cascade.stage as stage
from amon.cascade import verify as verify_module
from amon.cascade.preflight import config_writers
from amon.cascade.stage import StageError, run_stage
from amon.cascade.store import read_thresholds, store_problems
from amon.config import configs_dir, repo_root
from amon.gate import fit_thresholds
from amon.provenance import sha256_file
from cache_fixture import git
from gate_fixture import build_gate

WEIGHTS = {"misses": 5, "hard_negatives": 2, "ordinary": 50}
GATE = {"weights": WEIGHTS, "budgets": [0.05, 0.10],
        "thresholds": {name: "TBD" for name in ("tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10", "sha256")}}
STEP05_CODE = ("config", "thresholds", "frontier", "inputs", "store", "preflight", "verify", "stage")


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = build_gate(tmp_path)
    k = fx.tcfg["budget"]["expected_k"]
    (fx.repo / "prereg" / "amendments" / "2026-12-16-step05.md").write_text(
        f"# Amendment\n\n```text\nN = {fx.tcfg['pool']['rows']}\nk at 5% = {k[5]}\nk at 10% = {k[10]}\n```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "step 05 amendment")
    fx.lines = []
    return fx


def run(fx, **changes):
    state = {"commit": git(fx.repo, "rev-parse", "HEAD").strip(), "dirty": False}
    return run_stage(repo=fx.repo, paths=fx.paths, cfg=fx.tcfg, gate=changes.get("gate", GATE), probe_cfg=fx.cfg, state=state, log=fx.lines.append)


def test_stage05_end_to_end_on_fixture(fx):
    report = run(fx)
    store = fx.paths.store_dir
    assert report["pass"] and len(report["checks"]) == 14
    assert store_problems(store) == [] and not (fx.paths.reports_dir / "scratch").exists()
    values = read_thresholds(store / "thresholds.json")
    payload = json.loads((store / "thresholds.json").read_text())
    n = fx.tcfg["pool"]["rows"]
    assert payload["n"] == n and payload["fit_order"] == fx.tcfg["fit_order"]
    for percent in ("5", "10"):
        entry = payload["budgets"][percent]
        assert entry["deferred"] == entry["k"] == fx.tcfg["budget"]["expected_k"][int(percent)] and entry["share"] == entry["k"] / n
    assert values["t0"] <= values["t1"] and values["t0_10"] <= values["t1_10"]
    determinism = json.loads((store / "checks" / "determinism.json").read_text())
    assert determinism["equal"] and len(set(determinism["pids"])) == 2
    hull = json.loads((store / "checks" / "hull.json").read_text())
    assert set(hull) == {"5", "10"} and all(entry["pass"] for entry in hull.values())
    manifest = json.loads((store / "manifest.json").read_text())
    assert manifest["draws"] == {"seed": 20261026, "salts": [], "draws": 0}
    assert manifest["commits"]["step05_amendment"] == git(fx.repo, "rev-parse", "HEAD").strip()
    with pytest.raises(StageError, match="runs once"):
        run(fx)


def test_fit_order_is_fixed(monkeypatch):
    import amon.gate as gate

    calls = []

    def record(name, real):
        def wrapped(*args, **kwargs):
            calls.append(name if name != "band" else f"band_{round(args[-1] * 100)}")
            return real(*args, **kwargs)
        return wrapped

    monkeypatch.setattr(gate, "fit_llm_threshold", record("tau_llm", gate.fit_llm_threshold))
    monkeypatch.setattr(gate, "fit_band", record("band", gate.fit_band))
    monkeypatch.setattr(gate, "fit_single_threshold", record("t_star", gate.fit_single_threshold))
    rng = np.random.default_rng(0)
    groups = np.array(["misses"] * 60 + ["hard_negatives"] * 60 + ["ordinary"] * 80)
    y = (groups == "misses").astype(int)
    fitted = fit_thresholds(rng.normal(size=200) + y, rng.normal(size=200) + 2 * y, y, groups, WEIGHTS, [0.05, 0.10])
    order = ["tau_llm", "band_5", "band_10", "t_star"]
    assert calls == order == fitted["order"]
    from amon.cascade.config import load_thresholds_config

    assert load_thresholds_config()["fit_order"] == order
    assert {p: e["k"] for p, e in fitted["deferral"].items()} == {"5": 10, "10": 20}
    assert all(e["deferred"] == e["k"] for e in fitted["deferral"].values())


def test_stage05_opens_tune_only(fx, monkeypatch):
    import amon.cascade.inputs as inputs_module

    opened = []
    real = inputs_module.np.load

    def load(path, *args, **kwargs):
        opened.append(Path(path).name)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(inputs_module.np, "load", load)
    run(fx)
    manifest = json.loads((fx.paths.store_dir / "manifest.json").read_text())
    assert manifest["reads"] and {(read["split"], read["purpose"]) for read in manifest["reads"]} == {("tune", "step05_fit")}
    assert manifest["runs"][0]["reads"] == manifest["reads"]
    assert set(opened) == {"tune.npy"}
    assert not [name for name in manifest["inputs"]["cache"]["files"] if not name.startswith("tune/")]


def test_stage05_writes_no_config(fx):
    before = {path.name: sha256_file(path) for path in configs_dir().glob("*.yaml")}
    gate = json.loads(json.dumps(GATE))
    run(fx, gate=gate)
    assert {path.name: sha256_file(path) for path in configs_dir().glob("*.yaml")} == before
    assert gate == GATE and config_writers() == []
    for name in ("thresholds.yaml", "gate1.yaml"):
        assert name in json.loads((fx.paths.store_dir / "manifest.json").read_text())["inputs"]["configs"]


def test_failed_check_leaves_no_store(fx, monkeypatch):
    real = stage.verify_run

    def planted(**kwargs):                                          # chosen.json's refit threshold set to t_star
        kwargs["refit_threshold"] = read_thresholds(kwargs["scratch"] / "thresholds.json")["t_star"]
        return real(**kwargs)

    monkeypatch.setattr(stage, "verify_run", planted)
    with pytest.raises(StageError, match="not_the_refit_threshold"):
        run(fx)
    assert not fx.paths.store_dir.exists()
    scratch = fx.paths.reports_dir / "scratch" / "thresholds"
    report = json.loads((scratch / "verify" / "report.json").read_text())
    assert [check["name"] for check in report["checks"] if not check["pass"]] == ["not_the_refit_threshold"]
    with pytest.raises(StageError, match="remains from an earlier run"):
        run(fx)


def test_failed_preflight_leaves_no_store(fx):
    with pytest.raises(Exception, match="check 7"):
        run(fx, gate={**GATE, "thresholds": {**GATE["thresholds"], "t0": 0.5}})
    assert not fx.paths.store_dir.exists() and not (fx.paths.reports_dir / "scratch").exists()


def _names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {alias.name.split(".")[-1] for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
    names |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    return names


def test_no_random_draw_in_step05_code():
    files = [Path(stage.__file__).parent / f"{name}.py" for name in STEP05_CODE]
    files.append(repo_root() / "scripts" / "05_fit_thresholds.py")
    drawing = {"random", "default_rng", "RandomState", "shuffle", "permutation", "choice", "seed", "sample", "uniform", "normal"}
    for path in files:
        assert not (_names(path) & drawing), (path.name, _names(path) & drawing)
    import inspect

    assert not ({"default_rng", "random", "choice"} & set(inspect.getsource(fit_thresholds).replace("(", " ").replace(".", " ").split()))
    assert Path(verify_module.__file__).parent == Path(stage.__file__).parent
