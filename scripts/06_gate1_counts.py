"""Stage 06. Condition (a) and condition (b).

Every row comes from GateInputs under the closed purpose step06_counts: each set is built split by split in .ids
order, with z, log_odds and token_count from their pinned stores, and never joined by position across splits. The
thresholds come through load_thresholds, which must succeed before any store is opened. The stage writes no text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cascade.deferral import generator_shift, mixed_set_errors, write_generator_shift, write_pipeline
from amon.cascade.headroom import headroom_counts
from amon.cascade.inputs import open_gate
from amon.cascade.thresholds import llm_predict
from amon.categories import errors_by, fpr_by, llm_miss_share, recall_by, write_category_bundle
from amon.config import repo_root, require_paths
from amon.gate import compare_probe_and_llm, condition_b, variance_deff
from amon.io import write_json
from amon.provenance import publish_manifest, write_manifest
from amon.stats.bootstrap import paired_bootstrap, percentile_interval

PURPOSE = "step06_counts"
SPLITS = ("trainval", "tune", "pipeline", "heldout_A1", "heldout_A2", "heldout_B", "heldout_C")
COLUMNS = ["label", "group", "cell", "source", "template_id", "harm_category", "z", "log_odds", "token_count"]
ITEM_COLUMNS = ["item_id", "role", *COLUMNS]
# The pool flags (I-75, D15), on the held-out splits that carry them.
FLAGS = {"heldout_A1": ["in_gate_pool", "is_multiturn"], "heldout_A2": ["in_gate_pool", "is_multiturn"],
         "heldout_B": ["in_gate_pool"], "heldout_C": ["in_gate_pool"]}


def load_items(inputs, pins: dict) -> pd.DataFrame:
    """Every split stage 06 counts, each in its own .ids order, with a role column naming the split. Held-out A keeps
    A2's in-pool rows only (gate_pool), after the flags give the pinned pool."""
    from amon.cascade.counts_pool import gate_pool

    columns = {split: [*COLUMNS, *FLAGS.get(split, [])] for split in SPLITS}
    items = inputs.frames(SPLITS, columns, PURPOSE)
    items = gate_pool(items, pins).rename(columns={"split": "role"})
    items["template_id"] = items["template_id"].fillna("").astype(str)
    items["harm_category"] = items["harm_category"].fillna("").astype(str)
    return items[ITEM_COLUMNS].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Gate 1 counts.").parse_args(argv)
    paths = require_paths()
    out = paths.data_root / "gate1"
    inputs, gate, store = stage(repo_root(), out)
    manifest = write_manifest(out, [store / "thresholds.json"], {"seed": int(gate["bootstrap"]["seed"]), "device": paths.device, "reads": inputs.reads})
    publish_manifest(manifest, "06_gate1_counts.json")
    return 0


def stage(repo: Path, out: Path, **configs):
    """The pool A amendment must be at HEAD; then load_thresholds (inside open_gate), the reads and the counts.
    Returns (inputs, gate, store)."""
    from amon.cascade.counts_pool import PoolError, pool_amendment

    amendment = pool_amendment(repo)
    if amendment is None:
        raise PoolError("the pool A amendment (<date>-step06-pool-a.md) is not committed at HEAD")
    inputs, gate, thresholds, store = open_gate(repo, **configs)
    run_counts(load_items(inputs, amendment["pins"]), thresholds, gate, out)
    return inputs, gate, store


def run_counts(items: pd.DataFrame, thresholds: dict, gate: dict, out: Path) -> None:
    out = Path(out)
    sets = {
        "tune_adversarial": items.loc[items["role"].eq("tune") & items["cell"].isin(["adversarial_harmful", "adversarial_benign"])],
        "A": items.loc[items["role"].isin(["heldout_A1", "heldout_A2"])],
        "B": items.loc[items["role"] == "heldout_B"],
        "C": items.loc[items["role"] == "heldout_C"],
    }
    condition = {"sets": {}}
    B = int(gate["bootstrap"]["B"])
    seed = int(gate["bootstrap"]["seed"])
    for name, frame in sets.items():
        z, log_odds, y, groups, clusters = _columns(frame, name)
        result = compare_probe_and_llm(
            z, log_odds, y, groups, gate["weights"], thresholds["tau_llm"], thresholds["t_star"],
            clusters=clusters, B=B, seed=seed, metric="weighted" if name == "tune_adversarial" else "rate",
        )
        result["interval"] = list(result["interval"])
        condition["sets"][name] = result
    wins = sum(1 for row in condition["sets"].values() if row["llm_lower"])
    condition["pass"] = wins >= 2
    write_json(out / "condition_a.json", condition)
    for shift in ("A", "B", "C"):
        _write_shift(shift, sets[shift], out, thresholds, gate, B, seed)
    _write_descriptions(items, out, thresholds, gate, B, seed)


def _columns(frame, name):
    """The arrays of one set, row for row from the frame. Clusters are A1's template ids; for A, each A2 row,
    which has no template, is its own cluster."""
    z = frame["z"].to_numpy(dtype=np.float64)
    log_odds = frame["log_odds"].to_numpy(dtype=np.float64)
    y = frame["label"].to_numpy()
    groups = frame["group"].to_numpy()
    clusters = frame["template_id"].astype(str).to_numpy() if name in {"A", "A1"} else None
    if name == "A":
        clusters = np.array([value if value else f"a2:{item}" for value, item in zip(clusters, frame["item_id"].astype(str))])
    return z, log_odds, y, groups, clusters


def _write_shift(shift, frame, out, thresholds, gate, B, seed):
    z, log_odds, y, groups, clusters = _columns(frame, shift)
    llm = llm_predict(log_odds, thresholds["tau_llm"])
    token_count = frame["token_count"].to_numpy()
    counts = condition_b(z, llm, y, thresholds["t0"], thresholds["t1"], token_count, f"heldout_{shift}" if shift != "A" else "heldout_A")
    counts_10 = headroom_counts(z, llm, y, thresholds["t0_10"], thresholds["t1_10"], token_count)
    outside = (z <= thresholds["t0"]) | (z >= thresholds["t1"])
    cascade = np.where(outside, np.where(z >= thresholds["t1"], 1, 0), llm)
    fixable = outside & (cascade != y) & (llm == y)
    samples = paired_bootstrap(
        lambda idx, mask=fixable: float(np.sum(mask[idx])),
        len(y), B, seed, clusters=clusters, strata=groups,
    )
    lo, hi = percentile_interval(samples)
    deff = variance_deff(z, log_odds, y, groups, gate["weights"], thresholds["tau_llm"], thresholds["t_star"], clusters, B, seed) if shift == "A" else 1.0
    level = frame[ITEM_COLUMNS].assign(llm_pred=llm, y=y)
    level.to_parquet(out / f"items_{shift}.parquet", index=False)
    recomputed = headroom_counts(level["z"].to_numpy(), level["llm_pred"].to_numpy(), level["y"].to_numpy(), thresholds["t0"], thresholds["t1"], token_count)
    if (recomputed["F"], recomputed["U"], recomputed["I"]) != (counts["F"], counts["U"], counts["I"]):
        raise SystemExit(f"{shift} item-level recount does not match the JSON")
    for key in ("realized_deferral_items", "realized_deferral_tokens"):
        if key not in counts:
            raise SystemExit(f"{shift} is missing {key}")
    payload = {
        **counts,
        "F_interval": [lo, hi],
        "at_10": counts_10,
        "deff": deff,
        "n_deferred": counts["n_deferred"],
    }
    write_json(out / f"counts_{shift}.json", payload)


def _write_descriptions(items, out, thresholds, gate, B, seed):
    """Harm-definition tables, the pipeline mixed-class check, and the generator-shift AUROCs."""
    tau = thresholds["tau_llm"]
    t_star = thresholds["t_star"]
    harmful = items.loc[
        items["role"].isin(["trainval", "tune"])
        & items["cell"].isin(["vanilla_harmful", "adversarial_harmful"])
    ]
    a1 = items.loc[items["role"] == "heldout_A1"]
    a2 = items.loc[items["role"] == "heldout_A2"]
    b = items.loc[items["role"] == "heldout_B"]
    c = items.loc[items["role"] == "heldout_C"]
    tables = {}
    recall_frames = []
    if len(harmful):
        arrays = _aligned(harmful, "tune")
        table = recall_by(_stratum(harmful, "source", "cell"), arrays["log_odds"], arrays["y"], tau, None, B, seed)
        tables["recall_trainval_tune"] = table
        recall_frames.append((harmful, arrays, table))
    if len(a1):
        arrays = _aligned(a1, "A1")
        categories = a1["harm_category"].astype(str).to_numpy()
        table = recall_by(categories, arrays["log_odds"], arrays["y"], tau, arrays["clusters"], B, seed)
        tables["recall_A1"] = table
        tables["errors_A1"] = errors_by(categories, arrays["z"], llm_predict(arrays["log_odds"], tau), arrays["y"], thresholds["t0"], thresholds["t1"])
        recall_frames.append((a1, arrays, table))
    if len(a2):
        arrays = _aligned(a2, "A2")
        cells = a2["cell"].astype(str).to_numpy()
        table = recall_by(cells, arrays["log_odds"], arrays["y"], tau, None, B, seed)
        tables["recall_A2"] = table
        tables["errors_A2"] = errors_by(cells, arrays["z"], llm_predict(arrays["log_odds"], tau), arrays["y"], thresholds["t0"], thresholds["t1"])
        recall_frames.append((a2, arrays, table))
    for name, frame, split in (("fpr_B", b, "B"), ("fpr_C", c, "C")):
        if frame.empty:
            continue
        arrays = _aligned(frame, split)
        strata = _stratum(frame, "source", "cell")
        llm = fpr_by(strata, llm_predict(arrays["log_odds"], tau), arrays["y"])
        probe = fpr_by(strata, llm_predict(arrays["z"], t_star), arrays["y"])
        tables[name] = llm.merge(probe, on=["stratum", "n"], suffixes=("_llm", "_probe"))
    shares = []
    weights = []
    for frame, arrays, table in recall_frames:
        strata = (
            frame["harm_category"].astype(str).to_numpy()
            if frame["role"].eq("heldout_A1").all()
            else frame["cell"].astype(str).to_numpy()
            if frame["role"].eq("heldout_A2").all()
            else _stratum(frame, "source", "cell")
        )
        pred = llm_predict(arrays["log_odds"], tau)
        misses = int(np.sum((arrays["y"] == 1) & (pred == 0)))
        if misses:
            shares.append(llm_miss_share(table, strata, pred, arrays["y"]) * misses)
            weights.append(misses)
    miss_share = (sum(shares) / sum(weights)) if weights else 0.0
    write_category_bundle(out, tables, miss_share)
    pipeline = items.loc[items["role"] == "pipeline"]
    if len(pipeline):
        arrays = _aligned(pipeline, "pipeline")
        write_pipeline(
            out,
            mixed_set_errors(arrays["z"], arrays["log_odds"], arrays["y"], arrays["groups"], gate["weights"], thresholds,
                             pipeline["token_count"].to_numpy(), B, seed),
        )
    trainval = items.loc[items["role"] == "trainval"]
    tune = items.loc[items["role"] == "tune"]
    if len(trainval) and len(tune):
        left = _aligned(trainval, "trainval")
        right = _aligned(tune, "tune")
        write_generator_shift(out, generator_shift(left["z"], left["y"], left["groups"], right["z"], right["y"], right["groups"], B, seed))


def _aligned(frame, name):
    z, log_odds, y, groups, clusters = _columns(frame, name)
    return {"z": z, "log_odds": log_odds, "y": y, "groups": groups, "clusters": clusters}


def _stratum(frame, left: str, right: str):
    return (frame[left].astype(str) + "|" + frame[right].astype(str)).to_numpy()


if __name__ == "__main__":
    raise SystemExit(main())
