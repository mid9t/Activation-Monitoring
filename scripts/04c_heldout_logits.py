"""Stage 04c (T12, after STOP K). z for the held-out, diagnostic and sidecar splits, with integrity checks only.

    VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python scripts/04c_heldout_logits.py

Needs configs/probe.yaml `selected` committed. Prints row counts and pass or fail, and nothing about any z.
"""

from __future__ import annotations

import os

from amon.cache.preflight import PreflightError
from amon.config import load_config, repo_root
from amon.probe.config import load_probe_config, probe_paths
from amon.probe.data import CacheError
from amon.probe.heldout import HeldoutError, run_heldout
from amon.probe.stage import StageError
from amon.provenance import require_clean_tree, sha256_file


def main() -> int:
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    require_clean_tree()
    cfg = load_probe_config()
    paths = probe_paths(cfg)
    try:
        report = run_heldout(repo=repo_root(), paths=paths, cfg=cfg, weights=load_config("gate1.yaml")["weights"], log=lambda line: print(line, flush=True))
    except (PreflightError, HeldoutError, CacheError, StageError) as error:
        print("STOPPED:", error)
        return 1
    print("verify", "pass" if report["pass"] else "FAIL", "- sha256.txt", sha256_file(paths.store_dir / "sha256.txt"))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
