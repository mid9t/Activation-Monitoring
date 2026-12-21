"""Stage 09. The Gate 1 decision (design: docs/Step 09 design the Gate 1 decision.md).

Commands, none of which takes an input, a shift or a branch:
- preflight: the seven checks at STOP BB (3 waits for the step 09 rules amendment, 6 for the approved rehearsal);
  writes reports/step09/preflight.json.
- rehearse: after STOP BB. The real commands on synthetic studies in sandbox repos; it opens no real store; writes
  reports/step09/rehearsal.json.
- decide: after STOP CC, once, from a clean tree. Writes gate1/c9c2c6e/decision/ and reports/step09/decision_report.md.

A refusal names its check and exits 2.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from amon.cascade.decision_stage import COMMANDS, StageError09, run_command


def configs_for(repo: Path, data_root: Path) -> dict:
    from amon.cascade.decision_config import decision_paths, load_decision_config
    from amon.cascade.handcheck_config import handcheck_paths, load_handcheck_config
    from amon.config import load_config

    cfg, hand_cfg = load_decision_config(), load_handcheck_config()
    return {"cfg": cfg, "gate": load_config("gate1.yaml"), "hand_cfg": hand_cfg,
            "paths": decision_paths(cfg, data_root, repo, handcheck_paths(hand_cfg, data_root, repo))}


def main(argv: list[str] | None = None) -> int:
    from amon.config import repo_root, require_paths

    parser = argparse.ArgumentParser(description="Stage 09: the Gate 1 decision.")
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(argv)
    repo = repo_root()
    try:
        report = run_command(args.command, repo=repo, **configs_for(repo, require_paths().data_root))
    except StageError09 as error:
        print(error)
        return 2
    return 2 if args.command == "preflight" and report["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
