"""The per-layer tune report (T13, D6). Report only: it chooses nothing, and the probe stays the selected layer.

The probe store holds a probe fit on all of train for the selected layer only, so the other cached layers are refit
the same way: step 04's code, solver, standardization and thread count, at memo section 7's layer-search C, on all
train rows. The control comes first: the selected layer is refit at the selected C and must equal the stored weights
and scaler bit for bit, or the report stops before any other layer is fit. Tune z for the selected layer is the
stored z; the others come from step 02's tune vectors through Probe.logit. Nothing is added to the probe store; the
refit probes go to reports/step05/layers/.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cascade.config import ThresholdPaths
from amon.cascade.inputs import open_gate
from amon.cascade.removed import stores_snapshot
from amon.io import write_json
from amon.probe.checks import _auroc, recall_at_fpr
from amon.probe.store import THREAD_VARIABLES, machine_record
from amon.probe.train import refit, save_probe, train_rows
from amon.provenance import git_state, sha256_file

PURPOSE = "step05_layers"
FIT = "step05_fit"
PARTS = ("w", "b", "mean", "std")
FPR = 0.01


class LayerError(RuntimeError):
    """The control differs, the threads are not step 04's, or the folder exists. Nothing more is fit."""


def require_threads(probe_cfg: dict) -> dict:
    want = str(int(probe_cfg["solver"]["threads"]))
    found = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    if any(value != want for value in found.values()):
        raise LayerError(f"step 04's thread settings are {want} for {', '.join(THREAD_VARIABLES)}; found {found}")
    return found


def _bits(value) -> tuple:
    array = np.asarray(value)
    return array.dtype.str, array.shape, array.tobytes()


def control_matches(refit_probe, stored) -> dict:
    """Each part of the refit probe against the stored one, bit for bit."""
    return {part: _bits(getattr(refit_probe, part)) == _bits(getattr(stored, part)) for part in PARTS}


def metrics(z, y, cells) -> dict:
    """AUROC and recall at 1% FPR, harmful against all benign rows and against WildChat (ordinary) alone. The threshold
    is step 04's: the (m + 1)-th highest benign score with m = floor(0.01 n); harmful means z above it."""
    z, y, cells = np.asarray(z, dtype=np.float64), np.asarray(y), np.asarray(cells)
    harmful, benign, wildchat = z[y == 1], z[y == 0], z[(y == 0) & (cells == "ordinary")]
    return {"n_harmful": int(len(harmful)), "n_benign": int(len(benign)), "n_wildchat": int(len(wildchat)),
            "auroc_all_benign": _auroc(harmful, benign), "auroc_wildchat": _auroc(harmful, wildchat),
            "recall_at_1pct_fpr_all_benign": recall_at_fpr(harmful, benign, FPR),
            "recall_at_1pct_fpr_wildchat": recall_at_fpr(harmful, wildchat, FPR)}


def run_layers(*, repo: Path, cfg: dict, probe_cfg: dict, gate: dict, paths: ThresholdPaths, log=print) -> dict:
    """The whole of T13. load_thresholds runs first (inside open_gate): without the second amendment nothing is read."""
    out = paths.reports_dir / "layers"
    if out.exists():
        raise LayerError(f"{out} exists; the layer report runs once")
    inputs, gate, _, _ = open_gate(repo, cfg=cfg, probe_cfg=probe_cfg, gate=gate, paths=paths)
    threads = require_threads(probe_cfg)
    before = stores_snapshot(paths)
    git, started = git_state(repo), time.perf_counter()
    control_layer, control_C = int(probe_cfg["selected"]["layer"]), float(probe_cfg["selected"]["C"])
    search_C = float(probe_cfg["layer_search_C"])
    others = [int(layer) for layer in probe_cfg["layers"] if int(layer) != control_layer]
    table = inputs.table("train", ["cell", "label", "group", "group_id"], PURPOSE)
    folds = pd.read_parquet(inputs.probe_path("cv/folds.parquet"))
    rows = train_rows(table, folds, inputs.ids("train"), gate["weights"])
    stored = inputs.probe()
    laps = {}

    def lap(name):
        laps[name] = time.perf_counter() - started - sum(laps.values())
        log(f"{name}: {laps[name]:.1f} s")

    probe, _, _ = refit(inputs.vectors("train", control_layer, PURPOSE), rows, control_C, probe_cfg, gate["weights"])
    lap(f"refit_L{control_layer:02d}")
    equal = control_matches(probe, stored)
    control = {"layer": control_layer, "C": control_C, "equal": equal, "pass": all(equal.values()), "n_iter": int(probe.n_iter)}
    out.mkdir(parents=True)
    if not control["pass"]:
        write_json(out / "control.json", {**control, "git": git, "threads": threads})
        raise LayerError(f"the layer {control_layer} control differs from the frozen probe in {[p for p, ok in equal.items() if not ok]}; no other layer was fit")
    log(f"control L{control_layer:02d}: equal bit for bit")
    tune = inputs.table("tune", ["cell", "label"], PURPOSE)
    y, cells = tune["label"].to_numpy(np.int64), tune["cell"].astype(str).to_numpy()
    stored_z = inputs.z("tune", FIT)
    control_z = probe.logit(inputs.vectors("tune", control_layer, PURPOSE))
    control["tune_z_equal_to_stored"] = bool(np.array_equal(control_z, stored_z))
    by_layer = {control_layer: {"C": control_C, "source": "probe store (stored z)", **metrics(stored_z, y, cells)}}
    probes = {}
    for layer in others:
        fitted, _, _ = refit(inputs.vectors("train", layer, PURPOSE), rows, search_C, probe_cfg, gate["weights"])
        folder = out / f"L{layer:02d}"
        save_probe(fitted, folder)
        probes[layer] = {name: sha256_file(folder / name) for name in ("weights.npz", "scaler.npz")}
        z = fitted.logit(inputs.vectors("tune", layer, PURPOSE))
        by_layer[layer] = {"C": search_C, "source": f"refit on all train rows, {folder.name}/", "n_iter": int(fitted.n_iter),
                           "converged": bool(fitted.converged), **metrics(z, y, cells)}
        lap(f"refit_L{layer:02d}")
    after = stores_snapshot(paths)
    best = max(by_layer, key=lambda layer: by_layer[layer]["auroc_all_benign"])
    payload = {
        "pass": control["pass"] and before == after,
        "rule": "report only (D6): chooses nothing; the probe stays the selected layer",
        "control": control, "layers": {f"L{layer:02d}": by_layer[layer] for layer in sorted(by_layer)}, "probes": probes,
        "highest_auroc_all_benign": f"L{best:02d}",
        "train_rows": len(rows.y), "tune_rows": int(len(y)),
        "stores_unchanged": before == after, "stores_before": before, "stores_after": after,
        "git": git, "threads": threads, "machine": machine_record(), "laps": laps, "reads": inputs.reads,
    }
    write_json(out / "layers.json", payload)
    if not payload["stores_unchanged"]:
        raise LayerError("a store changed during the layer report")
    return payload
