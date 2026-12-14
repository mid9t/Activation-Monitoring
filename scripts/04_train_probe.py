"""Stage 04. Select, refit, check and score the probe (docs/Step 04 design probe training.md).

    VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python scripts/04_train_probe.py preflight
        Checks 1 to 8 for STOP J. Builds cv/folds.parquet in the probe store the first time, writes
        reports/step04/preflight.json and drafts amendment_draft.md. Opens no activation and fits nothing.
        Run scripts/04a_check_memo.py first.

    VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python scripts/04_train_probe.py run
        T11, after STOP J: preflight, timing check, selection, refit and its twin, sanity checks, z for train,
        train-val, tune and pipeline, and verify. Stops at the first failure. Edits no config, opens no
        held-out vector, and never overwrites a store.
"""

from __future__ import annotations

import argparse
import os

from amon.cache.preflight import PreflightError
from amon.config import load_config, repo_root
from amon.probe.amendment import write_amendment_draft
from amon.probe.config import load_probe_config, probe_paths
from amon.probe.preflight import run_preflight
from amon.probe.stage import StageError, run_stage
from amon.probe.train import ConvergenceError
from amon.provenance import require_clean_tree


def preflight() -> int:
    require_clean_tree()
    cfg = load_probe_config()
    paths = probe_paths(cfg)
    try:
        report = run_preflight(repo=repo_root(), paths=paths, cfg=cfg, stage="stop_j")
        draft = write_amendment_draft(repo_root(), paths.reports_dir, cfg)
    except PreflightError as error:
        print(error)
        return 1
    folds = next(check for check in report["checks"] if check["name"] == "folds")
    print("folds.parquet", folds["sha256"], "built now" if folds["built_now"] else "already stored")
    print("wrote", paths.reports_dir / "preflight.json")
    print("wrote", draft)
    return 0


def run() -> int:
    require_clean_tree()
    cfg = load_probe_config()
    paths = probe_paths(cfg)
    try:
        report = run_stage(repo=repo_root(), paths=paths, cfg=cfg, weights=load_config("gate1.yaml")["weights"], log=lambda line: print(line, flush=True))
    except (PreflightError, StageError, ConvergenceError) as error:
        print("STOPPED:", error)
        return 1
    print("verify", "pass" if report["pass"] else "FAIL", "-", paths.store_dir)
    return 0 if report["pass"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["preflight", "run"])
    args = parser.parse_args(argv)
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    return preflight() if args.mode == "preflight" else run()


if __name__ == "__main__":
    raise SystemExit(main())
