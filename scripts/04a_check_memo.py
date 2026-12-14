"""Stage 04a. Check the tagged memo against the stage 01 build.

    python scripts/04a_check_memo.py

Writes $AMON_DATA/reports/step04/memo_check.json with both sides of every value. Exits 1 on any difference.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from amon.cache.config import forbidden_output
from amon.config import repo_root
from amon.io import write_json
from amon.memo import check_tagged_memo
from amon.probe.config import load_probe_config, probe_paths
from amon.provenance import git_state, require_clean_tree


def main() -> int:
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    require_clean_tree()
    paths = probe_paths(load_probe_config())
    hit = forbidden_output(paths.reports_dir, paths.data_root)
    if hit:
        raise SystemExit(f"output {paths.reports_dir} resolves under {hit}")
    report = check_tagged_memo(repo_root(), paths.data_root / "processed")
    report = {"git": git_state(), "timestamp": datetime.now(timezone.utc).isoformat(), **report}
    write_json(paths.reports_dir / "memo_check.json", report)
    print(f"memo check: {'pass' if report['pass'] else 'FAIL'}, {report['compared']} values")
    for problem in report["problems"]:
        print(problem)
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
