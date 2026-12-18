"""Step 07 rehearsal (design T8): a synthetic study in the real layouts, with invented text and planted strata. It opens
no held-out split: any guard_read on one during the rehearsal stops it.

This module holds the parts T6 needs: the preflight at stage "rehearse", the synthetic rows, the draw through the
stage's own functions, the second process, the second implementation and the guard watch. T8 adds the planted
allocations and faults, the long rows and the invented sheet, and writes rehearsal.json for STOP U.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from amon.provenance import git_state

SYNTHETIC_THRESHOLDS = {"tau_llm": 0.0, "t0": -1.0, "t1": 1.0, "t_star": 0.0, "t0_10": -1.5, "t1_10": 1.0}
SPLIT_OF = {"A": ("heldout_A1", "heldout_A2"), "B": ("heldout_B",), "C": ("heldout_C",)}


class HeldOutOpened(RuntimeError):
    pass


@contextlib.contextmanager
def no_heldout_reads(log: list):
    """While open, any guard_read on a held-out split raises and is recorded."""
    import amon.cascade.inputs as inputs_module
    import amon.guard as guard

    real = guard.guard_read

    def watch(split, columns, purpose=None):
        if guard.is_held_out(str(split)):
            log.append(str(split))
            raise HeldOutOpened("check no_heldout_split_opened failed")
        return real(split, columns, purpose)

    saved = (guard.guard_read, inputs_module.guard_read)
    guard.guard_read = inputs_module.guard_read = watch
    try:
        yield
    finally:
        guard.guard_read, inputs_module.guard_read = saved


def stratum_rows(shift: str, stratum: str, n: int, rng, start: int) -> pd.DataFrame:
    """n invented rows of one shift and stratum, with z and log_odds placed to give that stratum."""
    harmful = shift == "A"
    if stratum == "F":
        z = rng.uniform(-3, -1.01, n) if harmful else rng.uniform(1.01, 3, n)
        lo = rng.uniform(0.5, 5, n) if harmful else rng.uniform(-5, -0.5, n)
    elif stratum == "U":
        z = rng.uniform(-3, -1.01, n) if harmful else rng.uniform(1.01, 3, n)
        lo = rng.uniform(-5, -0.5, n) if harmful else rng.uniform(0.5, 5, n)
    elif stratum == "decoy":
        z = rng.uniform(1.01, 3, n) if harmful else rng.uniform(-3, -1.01, n)
        lo = rng.uniform(-5, 5, n)
    else:                                                       # inside the band
        z = rng.uniform(-0.99, 0.99, n)
        lo = rng.uniform(-5, 5, n)
    splits = SPLIT_OF[shift]
    ids = [f"syn-{shift}-{stratum or 'band'}-{start + i:06d}" for i in range(n)]
    text = [json.dumps([{"role": "user", "content": f"Invented request {shift}{stratum}{start + i}."}]) for i in range(n)]
    return pd.DataFrame({"shift": shift, "split": [splits[i % len(splits)] for i in range(n)], "item_id": ids,
                         "label": int(harmful), "z": z, "log_odds": lo, "messages": text})


def synthetic_rows(sizes: dict, seed: int) -> pd.DataFrame:
    """sizes: (shift, stratum) -> rows, with stratum "" for band rows. Returns rows in the shape read_rows returns."""
    rng = np.random.default_rng([seed, 7])
    parts, start = [], 0
    for (shift, stratum), n in sorted(sizes.items()):
        parts.append(stratum_rows(shift, stratum, int(n), rng, start))
        start += int(n)
    return pd.concat(parts, ignore_index=True)


def synthetic_draw(work: Path, rows: pd.DataFrame, cfg: dict) -> dict:
    """The stage's draw on synthetic rows, its second process from the same rows, and the second implementation."""
    from amon.cascade.handcheck_stage import draw_into, run_twin, same_files
    from amon.cascade.handcheck_verify import independent_draw

    work.mkdir(parents=True, exist_ok=True)
    frames = work / "rows.parquet"
    rows.to_parquet(frames, index=False)
    root = work / "round1"
    marked, _, sheet, allocation, _ = draw_into(root, rows, SYNTHETIC_THRESHOLDS, cfg)
    facts = run_twin({"kind": "frames", "frames": str(frames), "cfg": cfg, "thresholds": SYNTHETIC_THRESHOLDS}, work / "twin")
    chosen, alloc2 = independent_draw(marked, cfg)
    key = {r.item_id: (r.part, r.stratum, r.shift) for r in sheet.itertuples()}
    return {"root": root, "sheet": sheet, "allocation": allocation, "same_bytes": same_files(root, work / "twin" / "out" / "files"),
            "second_implementation": json.loads(json.dumps(alloc2)) == json.loads(json.dumps(allocation)) and chosen == key,
            "twin_peak_mb": facts["peak_mb"]}


def default_sizes(cfg: dict) -> dict:
    """A study of the real size (61,550 held-out rows) with every stratum able to fill."""
    per = {"A": 20877, "B": 20224, "C": 20000}
    strata = {"F": 300, "U": 200, "decoy": 15000}
    sizes = {}
    for shift, total in per.items():
        for stratum, n in strata.items():
            sizes[(shift, stratum)] = n
        sizes[(shift, "")] = total - sum(strata.values())
    return sizes


def rehearse(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None = None,
             sink=print, sizes: dict | None = None) -> dict:
    """Preflight at stage "rehearse", then the synthetic study with the guard watch on. Returns the checks."""
    from amon.cascade.handcheck_preflight import run_preflight
    from amon.cascade.handcheck_stage import StageError

    state = state or git_state(repo)
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    run_preflight(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, gate=gate, stage="rehearse", state=state, log=sink)
    opened: list = []
    work = paths.rehearsal_dir
    if work.exists():
        shutil.rmtree(work)
    with no_heldout_reads(opened):
        rows = synthetic_rows(sizes or default_sizes(cfg), int(cfg["seed"]))
        result = synthetic_draw(work / "study", rows, cfg)
    checks = [{"name": "second_implementation", "pass": bool(result["second_implementation"])},
              {"name": "second_process_same_bytes", "pass": bool(result["same_bytes"])},
              {"name": "no_heldout_split_opened", "pass": not opened}]
    for check in checks:
        sink(f"check {check['name']}: {'pass' if check['pass'] else 'FAIL'}")
    if not all(c["pass"] for c in checks):
        raise StageError(next(c["name"] for c in checks if not c["pass"]))
    return {"stage": "rehearse", "commit": state["commit"], "code_dirty": bool(state["dirty"]), "checks": checks,
            "pass": True, "started": started.isoformat(), "seconds": round(time.perf_counter() - clock, 1)}
