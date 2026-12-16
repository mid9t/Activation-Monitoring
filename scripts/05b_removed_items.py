"""Stage 05b (T12, I-19). The four fits again with the 11,708 removed tune rows put back. Report only.

    python scripts/05b_removed_items.py
        Needs the second step 05 amendment at HEAD and configs/gate1.yaml's thresholds block. Writes
        reports/step05/removed_items.json once. Changes no threshold, config or store, and reads no held-out data.
"""

from __future__ import annotations

import argparse

from amon.cascade.config import load_thresholds_config, threshold_paths
from amon.cascade.frontier import FrontierError
from amon.cascade.inputs import InputError
from amon.cascade.removed import RemovedError, run_removed
from amon.cascade.store import ThresholdsError
from amon.cascade.thresholds import BandError
from amon.config import load_config, repo_root
from amon.probe.config import load_probe_config
from amon.provenance import require_clean_tree


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    require_clean_tree()
    cfg = load_thresholds_config()
    paths = threshold_paths(cfg)
    try:
        report = run_removed(repo=repo_root(), cfg=cfg, probe_cfg=load_probe_config(), gate=load_config("gate1.yaml"), paths=paths,
                             log=lambda line: print(line, flush=True))
    except (RemovedError, ThresholdsError, InputError, BandError, FrontierError) as error:
        print("STOPPED:", error)
        return 1
    print("wrote", paths.reports_dir / "removed_items.json", "pass" if report["pass"] else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
