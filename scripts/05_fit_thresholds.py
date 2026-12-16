"""Stage 05. Fit the thresholds on the tune pool (docs/Step 05 design fit thresholds.md).

    python scripts/05_fit_thresholds.py preflight
        STOP M: preflight checks 1 to 6 on the real stores, the tune rows per length bin from token counts alone,
        and the first amendment's draft. Writes reports/step05/preflight.json, length_bins.json and
        amendment_rules_draft.md. Opens no z, log_odds or label, and fits nothing.

    python scripts/05_fit_thresholds.py run
        T11, after Ryu commits the first amendment: preflight, the four fits, the second process, the searches and
        verify, in that order, then the store under gate1/c9c2c6e/thresholds/. Stops at the first failure and
        leaves no store. Writes no config: Ryu commits the thresholds block after the second amendment.
"""

from __future__ import annotations

import argparse

from amon.cache.preflight import PreflightError
from amon.cascade.config import load_thresholds_config, threshold_paths
from amon.cascade.frontier import FrontierError
from amon.cascade.inputs import InputError
from amon.cascade.preflight import run_preflight, write_amendment_draft, write_length_bins
from amon.cascade.stage import StageError, run_stage
from amon.cascade.store import ThresholdsError
from amon.cascade.thresholds import BandError
from amon.config import load_config, repo_root
from amon.probe.config import load_probe_config
from amon.provenance import require_clean_tree


def _setup():
    require_clean_tree()
    cfg = load_thresholds_config()
    return cfg, threshold_paths(cfg), load_config("gate1.yaml"), load_probe_config()


def preflight() -> int:
    cfg, paths, gate, probe_cfg = _setup()
    try:
        report, inputs = run_preflight(repo=repo_root(), paths=paths, cfg=cfg, gate=gate, probe_cfg=probe_cfg, stage="stop_m")
        bins = write_length_bins(inputs, cfg, paths.reports_dir)
        draft = write_amendment_draft(repo_root(), cfg, paths)
    except (PreflightError, InputError) as error:
        print("STOPPED:", error)
        return 1
    print("wrote", paths.reports_dir / "preflight.json", "pass" if report["pass"] else "FAIL")
    print("wrote", paths.reports_dir / "length_bins.json", [entry["rows"] for entry in bins["bins"]])
    print("wrote", draft)
    return 0


def run() -> int:
    cfg, paths, gate, probe_cfg = _setup()
    try:
        report = run_stage(repo=repo_root(), paths=paths, cfg=cfg, gate=gate, probe_cfg=probe_cfg, log=lambda line: print(line, flush=True))
    except (PreflightError, InputError, StageError, BandError, FrontierError, ThresholdsError) as error:
        print("STOPPED:", error)
        return 1
    print("verify", "pass" if report["pass"] else "FAIL", "-", paths.store_dir)
    return 0 if report["pass"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["preflight", "run"])
    return {"preflight": preflight, "run": run}[parser.parse_args(argv).command]()


if __name__ == "__main__":
    raise SystemExit(main())
