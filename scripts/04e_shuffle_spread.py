"""Post hoc, report only: the shuffled-label check under 20 more salts, for the spread of its train-val AUROC.

    VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python scripts/04e_shuffle_spread.py

Asked for by Ryu at STOP K, after the pinned check's result was known. It does not change that check, its
bar or the probe. Writes reports/step04/shuffle_spread_posthoc.json, and nothing into the store.
"""

from __future__ import annotations

import json
import os

import numpy as np

from amon.cache.config import MEMO_PATH, memo_hashes, tagged_file
from amon.io import write_json
from amon.probe.checks import shuffle_spread
from amon.probe.config import load_probe_config, probe_paths
from amon.probe.data import FIT
from amon.probe.heldout import check_selected
from amon.probe.preflight import check_threads
from amon.probe.stage import open_reader
from amon.probe.store import machine_record
from amon.provenance import git_state, require_clean_tree

SALTS = [f"probe_shuffle_post_{i}" for i in range(1, 21)]


def main() -> int:
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    require_clean_tree()
    cfg = load_probe_config()
    paths, git = probe_paths(cfg), git_state()
    threads = check_threads(cfg)
    if not threads["pass"]:
        raise SystemExit("; ".join(threads["problems"]))
    check_selected(cfg, paths.store_dir)
    layer, C = int(cfg["selected"]["layer"]), float(cfg["selected"]["C"])
    reader = open_reader({"cfg": cfg, "memo": memo_hashes(tagged_file(MEMO_PATH)), "cache_dir": str(paths.cache_dir), "processed": str(paths.data_root / "processed")})
    y = {split: reader.table(split, ["label"])["label"].to_numpy() for split in ("train", "trainval")}
    fits = shuffle_spread(reader.vectors("train", layer, FIT), reader.ids("train"), y["train"], reader.vectors("trainval", layer, FIT), y["trainval"], C, cfg, SALTS,
                          log=lambda line: print(line, flush=True))
    values = np.array([fit["auroc"] for fit in fits])
    pinned = json.loads((paths.store_dir / "checks" / "sanity.json").read_text())["checks"]["shuffled_labels"]
    tolerance = float(cfg["bars"]["shuffled_auroc_tolerance"])
    spread = {"n": len(values), "mean": float(values.mean()), "sd_ddof1": float(values.std(ddof=1)), "min": float(values.min()), "median": float(np.median(values)),
              "max": float(values.max()), "outside_the_pinned_bar": int(np.sum(np.abs(values - 0.5) > tolerance)),
              "as_far_from_half_as_the_pinned_check": int(np.sum(np.abs(values - 0.5) >= abs(pinned["auroc"] - 0.5)))}
    write_json(paths.reports_dir / "shuffle_spread_posthoc.json", {
        "label": "post hoc, report only; run after the pinned check's result was known; changes no check, bar or probe",
        "git": git, "layer": layer, "C": C, "pinned_check": {"salt": cfg["salts"]["shuffle"], "auroc": pinned["auroc"], "tolerance": tolerance},
        "spread": spread, "fits": fits, "machine": machine_record(), "reads": reader.reads})
    print(json.dumps(spread, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
