"""Stage 08. Score the hand check (design: docs/Step 08 design scoring the hand check.md).

Commands:
- preflight: every check at STOP X (check 3 waits for the step 08 rules amendment, check 6 for the approved
  rehearsal); writes reports/step08/preflight.json.
- rehearse: after STOP X. The synthetic study at full size in a sandbox repo; it opens no held-out split and no real
  store; writes reports/step08/rehearsal.json.
- blind: after STOP Y, from a clean tree. Covers every drawn round; writes handcheck/score/blind<k>/ once, and prints
  only pass or fail per check, hashes, the rounds covered and the two answers.
- report: once counts_unsealed() holds. Writes handcheck/score/final/ and reports/step08/handcheck_report.md once.

A refusal prints the check's name and at most a file, never a value, and exits 2.
"""

from __future__ import annotations

import argparse
from pathlib import Path

COMMANDS = ("preflight", "rehearse", "blind", "report")


def configs_for(repo: Path, data_root: Path) -> dict:
    from amon.cascade.handcheck_config import load_handcheck_config
    from amon.cascade.score_config import score_paths
    from amon.config import load_config

    cfg = load_handcheck_config()
    return {"cfg": cfg, "gate": load_config("gate1.yaml"), "paths": score_paths(cfg, data_root, repo)}


def stage(repo: Path, command: str, *, cfg: dict, gate: dict, paths, state: dict | None = None, sink=None, twin=None):
    """Script 08's commands, as main calls them. Tests call this with sandbox configs."""
    from amon.cascade.score_seal import Sink08
    from amon.cascade.score_stage import StageError08, guarded08, run_blind, run_preflight08

    if command == "preflight":
        sink = sink or Sink08(paths.reports_dir / "preflight.log")
        report, _ = guarded08("preflight", lambda paths, **kw: run_preflight08(paths=paths, **kw), paths=paths, repo=repo,
                              cfg=cfg, gate=gate, stage="stop_x", state=state, log=sink)
        sink("wrote preflight.json")
        return report
    if command == "rehearse":
        from amon.cascade.score_rehearsal import rehearse

        return rehearse(repo=repo, paths=paths, cfg=cfg, gate=gate, state=state,
                        sink=sink or Sink08(paths.reports_dir / "rehearse.log"))
    if command == "blind":
        return run_blind(repo=repo, paths=paths, cfg=cfg, gate=gate, state=state, sink=sink, twin=twin)
    if command == "report":
        from amon.cascade.score_report import run_report

        return run_report(repo=repo, paths=paths, cfg=cfg, gate=gate, state=state, sink=sink)
    raise StageError08("tree_and_outputs")


def main(argv: list[str] | None = None) -> int:
    from amon.cascade.handcheck_store import SealError
    from amon.cascade.score_stage import StageError08
    from amon.config import repo_root, require_paths

    parser = argparse.ArgumentParser(description="Stage 08: score the hand check.")
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(argv)
    repo = repo_root()
    try:
        stage(repo, args.command, **configs_for(repo, require_paths().data_root))
    except (StageError08, SealError) as error:
        print(str(error) if isinstance(error, StageError08) else "check seal failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
