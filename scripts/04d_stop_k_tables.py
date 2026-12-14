"""STOP K's report-only tables, read from a finished, verified probe store. Fits nothing and reads no text.

    python scripts/04d_stop_k_tables.py

Writes to reports/step04/: i01_logits.csv (each I-01 matched row's z, out of fold for train) and
stop_k_tables.json (their summary, and the makeup of train's largest group as counts of users and clusters).
"""

from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from amon.cache.preflight import read_hash_list
from amon.config import repo_root
from amon.guard import guard_read
from amon.io import write_json
from amon.probe import checks
from amon.probe.config import load_probe_config, probe_paths
from amon.provenance import git_state, require_clean_tree, sha256_file

ERRATUM = "prereg/amendments/2026-12-14-step04-erratum.md"


def main() -> int:
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    require_clean_tree()
    cfg = load_probe_config()
    paths = probe_paths(cfg)
    store, processed = paths.store_dir, paths.data_root / "processed"
    if json.loads((store / "verify" / "report.json").read_text())["pass"] is not True:
        raise SystemExit("the store's verify report does not pass")
    listed = read_hash_list(store / "sha256.txt")
    chosen, cv = json.loads((store / "chosen.json").read_text()), json.loads((store / "cv" / "cv.json").read_text())
    record = next(r for r in cv["C_stage"]["candidates"] if r["C"] == chosen["C"])
    used = ["chosen.json", "cv/cv.json", "cv/folds.parquet", f"cv/{record['candidate']}.npz", "logits/tune.npy", "logits/trainval.npy"]
    if any(sha256_file(store / name) != listed[name] for name in used):
        raise SystemExit("a store file does not match sha256.txt")

    folds = pd.read_parquet(paths.folds)
    fold = folds["fold"].to_numpy()
    with np.load(store / "cv" / f"{record['candidate']}.npz") as stored:
        oof = checks.out_of_fold(stored["z"], stored["fold"].tolist(), fold)
    ids = {split: (processed / "splits" / f"{split}.ids").read_text().split() for split in ("train", "trainval", "tune")}
    z = {"train": oof, **{split: np.load(store / "logits" / f"{split}.npy") for split in ("trainval", "tune")}}
    cut_of = {entry["fold"]: entry["threshold"] for entry in record["folds"]}
    cuts = {"train": [cut_of[k] for k in fold.tolist()], **{split: [chosen["refit"]["threshold"]] * len(ids[split]) for split in ("trainval", "tune")}}

    matched = pd.read_csv(paths.reports_dir / "template_scan_ids.csv", dtype={"item_id": str})
    short = re.findall(r"`([0-9a-f]{64})`, in train", (repo_root() / ERRATUM).read_text())
    if len(short) != 1 or short[0] in set(matched["item_id"]):
        raise SystemExit("the erratum does not name one further row")
    matched = matched[["item_id", "split", "template_side", "row_side", "row_shingles", "reference_excluded_only"]].assign(short_template_only=False)
    extra = pd.DataFrame([{"item_id": short[0], "split": "train", "reference_excluded_only": False, "short_template_only": True}])
    out = checks.i01_view(pd.concat([matched, extra], ignore_index=True), z, ids, cuts)
    out.to_csv(paths.reports_dir / "i01_logits.csv", index=False)

    columns = ["item_id", "user_id", "cluster_id", "cell"]
    guard_read("train", columns)
    group = str(folds["group_id"].value_counts().index[0])
    members = set(folds.loc[folds["group_id"] == group, "item_id"])
    rows = pd.read_parquet(processed / "items.parquet", columns=columns, filters=[("item_id", "in", sorted(members))])
    if len(rows) != len(members):
        raise SystemExit("items.parquet does not hold every row of the group")

    ordinary = {}
    for split in ("train", "tune"):
        guard_read(split, ["item_id", "cell"])
    cells = pd.read_parquet(processed / "items.parquet", columns=["item_id", "cell"], filters=[("item_id", "in", ids["train"] + ids["tune"])])
    wildchat = set(cells.loc[cells["cell"] == "ordinary", "item_id"])
    for split in ("train", "tune"):
        mask = np.array([item in wildchat for item in ids[split]])
        ordinary[split] = {"rows": int(mask.sum()), "median_z": float(np.median(z[split][mask])), "above_threshold": int(np.sum(z[split][mask] > np.array(cuts[split])[mask]))}
    summary = {split: {"rows": len(part), "median_z": float(part["z"].median()), "above_threshold": int(part["above_threshold"].sum())} for split, part in out.groupby("split")}
    write_json(paths.reports_dir / "stop_k_tables.json", {
        "git": git_state(), "store_sha256_txt": sha256_file(store / "sha256.txt"), "candidate": record["candidate"],
        "i01": {"thresholds": "train: the row's own fold; trainval and tune: the refit's", "matched": summary, "all_wildchat_rows": ordinary},
        "largest_group": {"group_id": group, "cells": rows["cell"].value_counts().to_dict(), **checks.group_makeup(rows["user_id"], rows["cluster_id"])}})
    print((paths.reports_dir / "stop_k_tables.json").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
