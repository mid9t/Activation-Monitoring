"""Step 05 T13: the per-layer tune report, on the fixture stores."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import amon.cascade.inputs as inputs_module
import amon.cascade.layers as layers
from amon.cascade.layers import LayerError, metrics, run_layers
from amon.cascade.removed import snapshot
from amon.cascade.store import ThresholdsError
from amon.probe.checks import fpr_threshold
from cache_fixture import git
from gate_fixture import build_gate, fit_store


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, str(int(build_cfg_threads())))
    return fit_store(build_gate(tmp_path))


def build_cfg_threads():
    from amon.probe.config import load_probe_config

    return load_probe_config()["solver"]["threads"]


def run(fx):
    return run_layers(repo=fx.repo, cfg=fx.tcfg, probe_cfg=fx.cfg, gate=fx.gate, paths=fx.paths, log=lambda line: None)


def test_layer_report_needs_the_second_amendment(fx, monkeypatch):
    git(fx.repo, "rm", "-q", "prereg/amendments/2026-12-17-step05-thresholds.md")
    git(fx.repo, "commit", "-q", "-m", "no second amendment")
    monkeypatch.setattr(inputs_module, "GateInputs", lambda *a, **k: pytest.fail("a store was opened"))
    with pytest.raises(ThresholdsError, match="second step 05 amendment"):
        run(fx)
    assert not (fx.paths.reports_dir / "layers").exists()


def test_layer_report_stops_when_the_control_differs(fx, monkeypatch):
    real, fitted = layers.refit, []

    def planted(X, rows, C, cfg, weights):
        probe, z, cut = real(X, rows, C, cfg, weights)
        fitted.append(C)
        if len(fitted) == 1:
            probe.w = probe.w.copy()
            probe.w[0] = np.nextafter(probe.w[0], np.inf)          # one bit off in one weight
        return probe, z, cut

    monkeypatch.setattr(layers, "refit", planted)
    with pytest.raises(LayerError, match="control differs"):
        run(fx)
    assert len(fitted) == 1
    out = fx.paths.reports_dir / "layers"
    assert sorted(p.name for p in out.iterdir()) == ["control.json"]
    assert json.loads((out / "control.json").read_text())["equal"] == {"w": False, "b": True, "mean": True, "std": True}


def test_layer_report_leaves_the_probe_store_unchanged(fx):
    before = {"probe": snapshot(fx.paths.probe_store), "thresholds": snapshot(fx.paths.store_dir)}
    report = run(fx)
    assert report["pass"] and report["control"]["pass"] and report["control"]["tune_z_equal_to_stored"]
    assert {"probe": snapshot(fx.paths.probe_store), "thresholds": snapshot(fx.paths.store_dir)} == before
    layers_found = sorted(int(name[1:]) for name in report["layers"])
    assert layers_found == sorted(int(layer) for layer in fx.cfg["layers"])
    selected = int(fx.cfg["selected"]["layer"])
    for layer in layers_found:
        folder = fx.paths.reports_dir / "layers" / f"L{layer:02d}"
        assert folder.is_dir() == (layer != selected)
    assert {read["purpose"] for read in report["reads"]} <= {"step05_layers", "step05_fit"}
    assert {read["split"] for read in report["reads"]} == {"train", "tune"}
    assert [r for r in report["reads"] if r["purpose"] == "step05_fit"] == [{"split": "tune", "columns": ["item_id", "z"], "purpose": "step05_fit"}]


def test_fpr_threshold_matches_step04():
    rng = np.random.default_rng(7)
    for n_benign, n_wildchat in ((48_334, 20_000), (1_000, 450)):
        cells = np.array(["adversarial_benign"] * (n_benign - n_wildchat) + ["ordinary"] * n_wildchat + ["adversarial_harmful"] * 500)
        y = (cells == "adversarial_harmful").astype(int)
        z = rng.normal(size=len(y)) + 2 * y
        found = metrics(z, y, cells)
        for key, benign in (("recall_at_1pct_fpr_all_benign", z[y == 0]), ("recall_at_1pct_fpr_wildchat", z[cells == "ordinary"])):
            m = math.floor(0.01 * len(benign))
            cut = np.sort(benign)[::-1][m]
            assert found[key]["threshold"] == cut == fpr_threshold(benign, 0.01)
            assert int(np.sum(benign > cut)) <= m
            assert found[key]["recall"] == float(np.mean(z[y == 1] > cut))
    assert math.floor(0.01 * 48_334) == 483 and math.floor(0.01 * 20_000) == 200
