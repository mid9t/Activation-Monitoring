"""Stage 05c (T13, D6). The per-layer tune report. Report only.

    VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python scripts/05c_layer_report.py
        Needs the second step 05 amendment at HEAD. Refits the selected layer as a control, which must equal the frozen
        probe bit for bit, then the other cached layers at the layer-search C on all train rows, and reports AUROC and
        recall at 1% FPR on tune. Writes reports/step05/layers/ once. Adds nothing to the probe store.
"""

from __future__ import annotations

import argparse

from amon.cascade.config import load_thresholds_config, threshold_paths
from amon.cascade.inputs import InputError
from amon.cascade.layers import LayerError, run_layers
from amon.cascade.store import ThresholdsError
from amon.config import load_config, repo_root
from amon.probe.config import load_probe_config
from amon.probe.train import ConvergenceError
from amon.provenance import require_clean_tree


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    require_clean_tree()
    cfg = load_thresholds_config()
    paths = threshold_paths(cfg)
    try:
        report = run_layers(repo=repo_root(), cfg=cfg, probe_cfg=load_probe_config(), gate=load_config("gate1.yaml"), paths=paths,
                            log=lambda line: print(line, flush=True))
    except (LayerError, ThresholdsError, InputError, ConvergenceError) as error:
        print("STOPPED:", error)
        return 1
    print("wrote", paths.reports_dir / "layers" / "layers.json", "pass" if report["pass"] else "FAIL")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
