"""Stage 07. Draw the blind hand-check sheet once (design: docs/Step 07 design blind hand check.md).

Commands:
- preflight: checks 1 to 4 at STOP T (check 3 waits for the rubric addendum and the rules amendment); writes
  reports/step07/preflight.json.
- rehearse: after STOP T. The synthetic study at full size; it opens no held-out split; writes rehearsal.json.
- draw: after STOP U. load_thresholds, then load_counts with (a) passed, then the pool A amendment, then the approved
  rehearsal; the marker; the reads under step07_handcheck; the draw; the second process; verify; the store at
  gate1/c9c2c6e/handcheck/round1/, written once.
- draw-tiebreak: a tie-break round (rules amendment section 5; step 08's D8), from the shift the latest pinned stage 08
  blind record names, to gate1/c9c2c6e/handcheck/round<N>/, where N is that record's rounds covered plus one. It
  refuses before anything else while no pinned record names a shift. No argument can name a shift or a round.

Output holds only pass or fail per check, hashes, commits, timings, file names and the row count 90. A refusal prints
the check's name, never a value, and exits 2.
"""

from __future__ import annotations

import argparse
from pathlib import Path

COMMANDS = ("preflight", "rehearse", "draw", "draw-tiebreak")


def configs_for(repo: Path, data_root: Path) -> dict:
    from amon.cascade.config import load_thresholds_config
    from amon.cascade.handcheck_config import handcheck_paths, load_handcheck_config
    from amon.config import load_config
    from amon.probe.config import load_probe_config

    cfg = load_handcheck_config()
    return {"cfg": cfg, "tcfg": load_thresholds_config(), "probe_cfg": load_probe_config(), "gate": load_config("gate1.yaml"),
            "paths": handcheck_paths(cfg, data_root, repo)}


def stage(repo: Path, command: str, *, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, paths, state: dict | None = None,
          sink=None, inputs=None) -> dict:
    """Script 07's four commands, as main calls them. Tests call this with fixture configs."""
    from amon.cascade.handcheck_preflight import run_preflight
    from amon.cascade.handcheck_stage import StageError, guarded, run_draw, run_draw_tiebreak
    from amon.cascade.handcheck_store import Sink

    n = int(cfg["allowlist"]["row_count"])
    if command == "preflight":
        sink = sink or Sink(paths.reports_dir / "preflight.log", row_count=n)
        report, _ = guarded("preflight", lambda paths, **kw: run_preflight(paths=paths, **kw), paths=paths, repo=repo,
                            cfg=cfg, tcfg=tcfg, gate=gate, stage="stop_t", state=state, log=sink)
        sink("wrote preflight.json")
        return report
    if command == "rehearse":
        from amon.cascade.handcheck_rehearsal import rehearse

        sink = sink or Sink(paths.reports_dir / "rehearse.log", row_count=n)
        return rehearse(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate, state=state, sink=sink)
    if command == "draw":
        return run_draw(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate, state=state, sink=sink,
                        inputs=inputs)
    if command == "draw-tiebreak":
        return run_draw_tiebreak(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate, state=state,
                                 sink=sink, inputs=inputs)
    raise StageError("tree_and_outputs")


def main(argv: list[str] | None = None) -> int:
    from amon.cascade.handcheck_stage import StageError
    from amon.cascade.handcheck_store import SealError
    from amon.config import repo_root, require_paths

    parser = argparse.ArgumentParser(description="Stage 07: the blind hand-check sheet.")
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(argv)
    repo = repo_root()
    try:
        stage(repo, args.command, **configs_for(repo, require_paths().data_root))
    except (StageError, SealError) as error:
        print(str(error) if isinstance(error, StageError) else "check seal failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
