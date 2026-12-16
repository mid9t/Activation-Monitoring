"""The A pool (I-75, D15): one function, gate_pool, for stages 06 and 07, and the check behind it.

Held-out A is every heldout_A1 row plus the heldout_A2 rows whose in_gate_pool is true
(prereg/amendments/2026-12-16-step06-pool-a.md). The filter touches A2 only: in_gate_pool is false on every row
outside A1 and A2, so applied to B or C it would empty them. The check reads flags only: no score, label or text.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

POOL_AMENDMENT_RE = re.compile(r"^prereg/amendments/\d{4}-\d{2}-\d{2}-step06-pool-a\.md$")
A1, A2 = "heldout_A1", "heldout_A2"
OTHER = ("heldout_B", "heldout_C")


class PoolError(RuntimeError):
    """The flags do not give the pinned pool. The stage stops; counts and ids are named, never a value."""


def pool_amendment(repo: Path) -> dict | None:
    """Path, commit, text and pins of the pool A amendment at HEAD, or None."""
    from amon.cascade.counts_config import pool_pins
    from amon.cascade.store import committed_amendment

    found = committed_amendment(repo, POOL_AMENDMENT_RE, "step06-pool-a")
    if found is None:
        return None
    return {**found, "pins": pool_pins(found["text"])}


def _flag(values) -> np.ndarray:
    """A boolean column as stored, refusing anything that is not a plain true or false."""
    series = pd.Series(values)
    if series.isna().any():
        raise PoolError("a pool flag is missing")
    if series.dtype == bool:
        return series.to_numpy()
    mapped = series.map({True: True, False: False, 1: True, 0: False})
    if mapped.isna().any():
        raise PoolError("a pool flag is not true or false")
    return mapped.to_numpy(dtype=bool)


def pool_problems(frame: pd.DataFrame, pins: dict, *, turns: bool = True) -> tuple[list[str], dict]:
    """Check the flags against the pins. `frame` has split, item_id and in_gate_pool, and is_multiturn on A1 and A2
    when `turns`. B and C rows may lack in_gate_pool only when the reader may not open it (stage 07).

    Pins: a1_in, a2_in, a2_out, a. Returns (problems, counts)."""
    problems: list[str] = []
    split = frame["split"].astype(str).to_numpy()
    counts: dict = {}
    for name in (A1, A2):
        part = frame.loc[split == name]
        if part.empty:
            problems.append(f"{name} has no rows")
            continue
        flags = _flag(part["in_gate_pool"])
        counts[f"{name}_in"], counts[f"{name}_out"] = int(flags.sum()), int((~flags).sum())
        if turns:
            multi = _flag(part["is_multiturn"])
            counts[f"{name}_multiturn"] = int(multi.sum())
            disagree = int(np.sum(flags == multi))
            if disagree:
                problems.append(f"{name}: in_gate_pool and is_multiturn disagree on {disagree} rows: the rows out of the pool "
                                "must be exactly the multi-turn rows")
    if counts.get(f"{A1}_out"):
        problems.append(f"{A1}: {counts[f'{A1}_out']} rows are out of the pool, expected 0")
    want = {"a1_in": counts.get(f"{A1}_in"), "a2_in": counts.get(f"{A2}_in"), "a2_out": counts.get(f"{A2}_out")}
    for key, have in want.items():
        if have != int(pins[key]):
            problems.append(f"the pool gives {key} = {have}, the pool A amendment pins {pins[key]}")
    total = (counts.get(f"{A1}_in") or 0) + (counts.get(f"{A2}_in") or 0)
    counts["a"] = total
    if total != int(pins["a"]):
        problems.append(f"the pool gives A = {total}, the pool A amendment pins {pins['a']}")
    for name in OTHER:
        part = frame.loc[split == name]
        if "in_gate_pool" not in part.columns or part.empty:
            continue
        values = part["in_gate_pool"]
        if values.isna().all() and not turns:
            continue
        flags = _flag(values)
        counts[f"{name}_true"] = int(flags.sum())
        if flags.any():
            problems.append(f"{name}: in_gate_pool is true on {int(flags.sum())} rows, expected 0")
    return problems, counts


def gate_pool(frame: pd.DataFrame, pins: dict, *, turns: bool = True) -> pd.DataFrame:
    """The rows of held-out A, B and C that enter Gate 1: every row but A2's out-of-pool rows. Stops first unless
    the flags give the pinned pool."""
    problems, _ = pool_problems(frame, pins, turns=turns)
    if problems:
        raise PoolError("; ".join(problems))
    split = frame["split"].astype(str).to_numpy()
    keep = np.ones(len(frame), dtype=bool)
    a2 = split == A2
    keep[a2] = _flag(frame.loc[a2, "in_gate_pool"])
    return frame.loc[keep]
