"""I-19 (T12): the four fits again with the 11,708 removed tune rows put back. Report only (D4).

The 87,114-row fit is primary and stays pinned. This refits tau_llm, both bands and t_star on the larger pool, with
group sizes, item costs and k counted on it, runs the second search and the stored-value checks on it, and compares
both sets of thresholds on the primary pool. It changes no threshold, config or store, and reads no held-out data.
The removed rows come from GateInputs.removed_tune: role and cell for every sidecar row to find the tune rows, and
every other column for those rows only.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from amon.cascade.config import SIX, ThresholdPaths
from amon.cascade.frontier import integer_costs
from amon.cascade.inputs import open_gate
from amon.cascade.thresholds import cascade_predict, llm_predict
from amon.cascade.verify import fit_checks
from amon.gate import fit_thresholds
from amon.io import write_json
from amon.provenance import git_state, sha256_file

REPORT = "removed_items.json"
FIT = "step05_fit"
POLICIES = ("llama_guard", "band_5", "band_10", "probe")


class RemovedError(RuntimeError):
    """A check failed or the report exists. The run stops, and Ryu reads why."""


def snapshot(root: Path) -> dict[str, str]:
    """Every file under a store, by its path in the store, with its SHA-256."""
    root = Path(root)
    return {path.relative_to(root).as_posix(): sha256_file(path) for path in sorted(root.rglob("*")) if path.is_file()}


def stores_snapshot(paths: ThresholdPaths) -> dict:
    return {"thresholds_store": snapshot(paths.store_dir), "probe_store": snapshot(paths.probe_store)}


def combined_config(cfg: dict) -> dict:
    """thresholds.yaml with the pool and k of the pool with the removed rows put back."""
    added = {cell: int(n) for cell, n in cfg["removed"]["tune_cell_rows"].items()}
    cell_rows = {cell: int(n) + added.get(cell, 0) for cell, n in cfg["pool"]["cell_rows"].items()}
    return {**cfg, "pool": {**cfg["pool"], "rows": sum(cell_rows.values()), "cell_rows": cell_rows},
            "budget": {**cfg["budget"], "expected_k": dict(cfg["budget"]["expected_k_with_removed"])}}


def predictions(z, log_odds, values: dict) -> dict:
    """Each policy's calls, and which items each band defers."""
    llm = llm_predict(log_odds, values["tau_llm"])
    return {
        "llama_guard": (llm, np.zeros(len(z), dtype=bool)),
        "band_5": (cascade_predict(z, llm, values["t0"], values["t1"]), (z > values["t0"]) & (z < values["t1"])),
        "band_10": (cascade_predict(z, llm, values["t0_10"], values["t1_10"]), (z > values["t0_10"]) & (z < values["t1_10"])),
        "probe": ((z > values["t_star"]).astype(np.int64), np.zeros(len(z), dtype=bool)),
    }


def compare_on_primary(z, log_odds, y, groups, weights: dict, primary: dict, refit: dict) -> dict:
    """How many primary rows change their call, by direction, and each policy's pooled error under both sets."""
    costs, D = integer_costs(groups, weights)
    before, after = predictions(z, log_odds, primary), predictions(z, log_odds, refit)
    out = {}
    for name in POLICIES:
        (old, old_deferred), (new, new_deferred) = before[name], after[name]

        def error(pred):
            units = int(np.sum(costs * (pred != y)))
            return {"error": float(Fraction(units, D)), "numerator": units}

        out[name] = {
            "changed": int(np.sum(old != new)),
            "benign_to_harmful": int(np.sum((old == 0) & (new == 1))),
            "harmful_to_benign": int(np.sum((old == 1) & (new == 0))),
            "primary_thresholds": {**error(old), "deferred": int(old_deferred.sum()), "deferral": float(old_deferred.mean())},
            "removed_fit_thresholds": {**error(new), "deferred": int(new_deferred.sum()), "deferral": float(new_deferred.mean())},
        }
        if name.startswith("band"):
            out[name]["deferral_changed"] = {"newly_deferred": int(np.sum(~old_deferred & new_deferred)),
                                             "no_longer_deferred": int(np.sum(old_deferred & ~new_deferred))}
    return {"denominator": D, "policies": out}


def run_removed(*, repo: Path, cfg: dict, probe_cfg: dict, gate: dict, paths: ThresholdPaths, log=print) -> dict:
    """The whole of T12. load_thresholds runs first (inside open_gate): without the second amendment nothing is read."""
    report_path = paths.reports_dir / REPORT
    if report_path.exists():
        raise RemovedError(f"{report_path} exists; the removed-items fit runs once")
    inputs, gate, primary, store = open_gate(repo, cfg=cfg, probe_cfg=probe_cfg, gate=gate, paths=paths)
    before = stores_snapshot(paths)
    git = git_state(repo)
    pool = inputs.frame(cfg["pool"]["split"], ["cell", "label", "group", "z", "log_odds"], FIT)
    expected = {cell: int(n) for cell, n in cfg["removed"]["tune_cell_rows"].items()}
    cells = {cell: cfg["pool"]["cells"][cell] for cell in expected}
    removed = inputs.removed_tune(cells, expected)
    wrong = removed.loc[removed["cell"].map(cells) != removed["group"].astype(str)]
    if len(wrong):
        raise RemovedError(f"{len(wrong)} removed tune rows sit in another error group than their cell's, first {wrong['item_id'].iloc[0]}")
    if set(removed["item_id"]) & set(pool["item_id"]):
        raise RemovedError("a removed row is also in tune.ids")
    z = np.concatenate([pool["z"].to_numpy(np.float64), removed["z"].to_numpy(np.float64)])
    log_odds = np.concatenate([pool["log_odds"].to_numpy(np.float64), removed["log_odds"].to_numpy(np.float64)])
    y = np.concatenate([pool["label"].to_numpy(np.int64), removed["label"].to_numpy(np.int64)])
    groups = np.concatenate([pool["group"].astype(str).to_numpy(), removed["group"].astype(str).to_numpy()])
    big = combined_config(cfg)
    fitted = fit_thresholds(z, log_odds, y, groups, gate["weights"], gate["budgets"])
    values = {name: float(fitted[name]) for name in SIX}
    names, counts = np.unique(groups, return_counts=True)
    facts = {"n": int(len(z)), "group_sizes": {str(a): int(b) for a, b in zip(names, counts)}, "budgets": fitted["deferral"]}
    refit_threshold = float(json.loads((paths.probe_store / "chosen.json").read_text())["refit"]["threshold"])
    checks, details = fit_checks(z=z, log_odds=log_odds, y=y, groups=groups, weights=gate["weights"], values=values, facts=facts,
                                 cfg=big, refit_threshold=refit_threshold)
    n = len(pool)
    comparison = compare_on_primary(pool["z"].to_numpy(np.float64), pool["log_odds"].to_numpy(np.float64), pool["label"].to_numpy(np.int64),
                                    pool["group"].astype(str).to_numpy(), gate["weights"], primary, values)
    after = stores_snapshot(paths)
    unchanged = before == after
    payload = {
        "pass": all(check["pass"] for check in checks) and unchanged,
        "rule": "report only (D4): the 87,114-row fit is primary; this changes no threshold, config or store",
        "pool": {"primary_rows": n, "removed_rows": int(len(removed)), "rows": int(len(z)), "group_sizes": facts["group_sizes"],
                 "removed_by_cell": {cell: int(k) for cell, k in removed["cell"].value_counts().sort_index().items()},
                 "k": {p: entry["k"] for p, entry in fitted["deferral"].items()}, "expected_k": big["budget"]["expected_k"]},
        "thresholds": {name: {"primary": primary[name], "removed_fit": values[name], "shift": values[name] - primary[name],
                              "primary_hex": primary[name].hex(), "removed_fit_hex": values[name].hex()} for name in SIX},
        "deferral_on_the_larger_pool": fitted["deferral"],
        "checks": checks, "search": details["search"], "hull": details["hull"],
        "on_the_primary_pool": comparison,
        "stores_unchanged": unchanged, "stores_before": before, "stores_after": after,
        "git": git, "reads": inputs.reads, "fit_order": fitted["order"],
    }
    write_json(report_path, payload)
    for check in checks:
        log(f"check {check['check']} {check['name']}: {'pass' if check['pass'] else 'FAIL ' + '; '.join(check['problems'][:3])}")
    log(f"stores unchanged: {unchanged}")
    if not payload["pass"]:
        raise RemovedError(f"the removed-items fit failed a check; see {report_path}")
    return payload
