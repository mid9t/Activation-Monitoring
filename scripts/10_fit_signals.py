"""Stage 10. Fit the two Gate 2 signals on train. Runs only after a pass.

Reads through GateInputs under the closed purpose step10_signals, which covers train, train-val and tune only: the
frozen probe and its train-val z from the probe store, and the vectors from step 02's cache through CacheReader.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from amon.cascade.decision_store import load_decision
from amon.cascade.inputs import open_gate
from amon.config import load_config, repo_root, require_paths
from amon.density import fit_tied_density, min_mahalanobis_sq, reference_quantiles
from amon.guard import GuardError, guard_read
from amon.io import write_json
from amon.probe import ensemble_std, fit_ensemble
from amon.probe.config import load_probe_config
from amon.provenance import publish_manifest, write_manifest
from amon.registry import clear_registry, orientation_holds, register_score, run_orientation_tests

PURPOSE = "step10_signals"
SPLITS = ("train", "trainval", "tune")


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Fit Gate 2 signals.").parse_args(argv)
    paths = require_paths()
    decision = load_decision(repo=repo_root(), data_root=paths.data_root)
    if decision["branch"] != "pass":
        raise SystemExit(f"stage 10 runs only after a pass; branch is {decision['branch']}")
    probe_cfg = load_probe_config()
    inputs, _, _, _ = open_gate(repo_root(), thresholds=False, probe_cfg=probe_cfg)
    out = paths.data_root / "signals"
    run_signals(inputs, probe_cfg, load_config("signals.yaml"), out)
    sha = load_config("models.yaml")["monitored"]["revision"]
    manifest = write_manifest(out, [], {"seed": 0, "device": paths.device, "model_sha": sha, "reads": inputs.reads})
    publish_manifest(manifest, "10_signals.json")
    return 0


def run_signals(inputs, probe_cfg: dict, signal_cfg: dict, out: Path) -> dict:
    out = Path(out)
    layer = int(probe_cfg["selected"]["layer"])
    C = float(probe_cfg["selected"]["C"])
    train = _matrix(inputs, "train", layer)
    probe = inputs.probe()
    seeds = list(range(int(signal_cfg["ensemble"]["seeds"][0]), int(signal_cfg["ensemble"]["seeds"][1]) + 1))
    members = fit_ensemble(
        train["X"], train["y"], train["group_id"], C, (probe.mean, probe.std), seeds, probe_cfg["class_weight"]
    )
    density = fit_tied_density(train["X"], train["cell"], signal_cfg["density"]["classes"])
    clear_registry()
    for split in SPLITS:
        block = train if split == "train" else _matrix(inputs, split, layer)
        std = ensemble_std(members, block["X"])
        dist = min_mahalanobis_sq(block["X"], density)
        _save(out / "ensemble" / f"{split}.npy", std)
        _save(out / "density" / f"{split}.npy", dist)
        guard_read(split, ["ensemble", "density"])
    try:
        guard_read("heldout_A1", ["ensemble"])
    except GuardError:
        heldout_blocked = True
    else:
        heldout_blocked = False
    if not heldout_blocked:
        raise SystemExit("guard_read did not refuse a held-out signal")
    trainval = _matrix(inputs, "trainval", layer)
    z = inputs.z("trainval", PURPOSE)
    probe_error = ((z > 0) != trainval["y"]).astype(float)
    ensemble_signal = np.load(out / "ensemble" / "trainval.npy")
    density_signal = np.load(out / "density" / "trainval.npy")
    register_score("ensemble", "defer", lambda: orientation_holds(ensemble_signal, probe_error))
    register_score("density", "defer", lambda: orientation_holds(density_signal, probe_error))
    results = run_orientation_tests()
    quantiles = reference_quantiles(density_signal)
    payload = {"tests": results, "density_trainval_quantiles": quantiles, "shrinkage": density["shrinkage"]}
    write_json(out / "orientation.json", payload)
    return payload


def _matrix(inputs, split, layer):
    table = inputs.table(split, ["cell", "label", "group_id"], PURPOSE)
    cells = table["cell"].astype(str).to_numpy()
    mapped = np.array([
        "harmful" if cell == "vanilla_harmful" else "benign_wj" if cell == "vanilla_benign" else "ordinary"
        for cell in cells
    ])
    return {
        "X": np.asarray(inputs.vectors(split, layer, PURPOSE), dtype=np.float64),
        "y": table["label"].to_numpy(),
        "group_id": table["group_id"].to_numpy(),
        "cell": mapped,
    }


def _save(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(values, dtype=np.float64))


if __name__ == "__main__":
    raise SystemExit(main())
