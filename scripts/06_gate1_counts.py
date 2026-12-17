"""Stage 06: the Gate 1 counts (docs/Step 06 design Gate 1 counts.md).

Three commands, each from a clean tree:

- `preflight [--stage stop_p|rehearse|run]`: checks 1 to 7 as far as the stage goes; writes reports/step06/preflight*.json.
- `rehearse`: part 1 on a synthetic study at full size, part 2 on the real tune side; writes rehearsal.json and
  stop_q.json. Part 2's results go to the sealed scratch reports/step06/rehearsal/.
- `run`: the held-out run, once, after Ryu approves the rehearsal and its block is committed. It writes the marker
  before the first held-out count, and the store at gate1/c9c2c6e/counts/ only when verify passes; stop_r.json holds
  the allowlisted fields.

Every row comes through GateInputs under step06_counts, and the thresholds through load_thresholds, which runs first.
The stage prints only allowlisted lines, and writes no config.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COMMANDS = ("preflight", "rehearse", "run")


def load_configs(repo: Path) -> dict:
    """Every config the stage reads, and step 06's paths."""
    from amon.cascade.config import load_thresholds_config
    from amon.cascade.counts_config import counts_paths, load_counts_config
    from amon.config import load_config
    from amon.probe.config import load_probe_config

    cfg = load_counts_config(Path(repo) / "configs" / "gate1_counts.yaml")
    tcfg = load_thresholds_config()
    return {"cfg": cfg, "tcfg": tcfg, "probe_cfg": load_probe_config(), "gate": load_config("gate1.yaml"), "paths": counts_paths(cfg, tcfg)}


def stage(repo: Path, command: str, *, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, paths, state: dict | None = None,
          preflight_stage: str = "stop_p", sink=print) -> dict:
    """One command. load_thresholds runs before anything else is opened."""
    from amon.cascade.counts_preflight import run_preflight
    from amon.cascade.counts_stage import Log, rehearse, run_stage
    from amon.cascade.store import load_thresholds
    from amon.provenance import git_state

    if command not in COMMANDS:
        raise ValueError(f"unknown command {command!r}")
    load_thresholds(paths.thresholds_store, repo=repo, gate=gate)
    state = state or git_state(repo)
    if command == "preflight":
        report, _, _ = run_preflight(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate, stage=preflight_stage,
                                     state=state, log=Log(sink))
        return {"pass": report["pass"], "checks": [{"check": c["check"], "name": c["name"], "pass": c["pass"]} for c in report["checks"]]}
    if command == "rehearse":
        return rehearse(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate, state=state, sink=sink)
    return run_stage(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate, state=state, sink=sink)


def main(argv: list[str] | None = None) -> int:
    from amon.config import repo_root

    parser = argparse.ArgumentParser(description="Stage 06: the Gate 1 counts.")
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("preflight", help="checks 1 to 7 as far as the stage goes")
    pre.add_argument("--stage", choices=("stop_p", "rehearse", "run"), default="stop_p")
    sub.add_parser("rehearse", help="both parts of the rehearsal")
    sub.add_parser("run", help="the held-out run, once")
    args = parser.parse_args(argv)
    repo = repo_root()
    from amon.cache.preflight import PreflightError
    from amon.cascade.counts_stage import StageError

    try:
        result = stage(repo, args.command, preflight_stage=getattr(args, "stage", "stop_p"), **load_configs(repo))
    except (StageError, PreflightError) as error:     # their messages name a step, a check or a file, never a value
        print(f"stage 06 stopped: {error}", file=sys.stderr)
        return 2
    print(json.dumps({"pass": result["pass"]}))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
