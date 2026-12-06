"""Per-cell id diff between two stage 01 builds. Reasons come from the fate tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def refuse_fa173b0_baseline(path: Path) -> None:
    """Refuse fa173b0, a failed archive, and a superseded archive."""
    path = Path(path)
    superseded = path.name.endswith("_superseded") or (path / "SUPERSEDED").is_file()
    failed = path.name.endswith("_failed") or (path / "FAILED").is_file()
    if "fa173b0" in str(path) or failed or superseded:
        raise SystemExit("per-cell diffs use a successful keyed-hash rebuild, not fa173b0, a failed archive, or a superseded one")


def fate_diff(current: Path, baseline: Path) -> dict:
    """Ids kept in one build and not the other, with the fate reason on each side."""
    current_tables = _tables(Path(current) / "pools")
    baseline_tables = _tables(Path(baseline) / "pools")
    if not baseline_tables:
        raise FileNotFoundError(f"no fate tables under {baseline}")
    cells = {}
    for cell in sorted(set(current_tables) | set(baseline_tables)):
        here = current_tables.get(cell)
        there = baseline_tables.get(cell)
        here_kept = _kept(here)
        there_kept = _kept(there)
        cells[cell] = {
            "added": [_entry(item, here, there) for item in sorted(here_kept - there_kept)],
            "removed": [_entry(item, here, there) for item in sorted(there_kept - here_kept)],
        }
    return {"baseline": str(baseline), "cells": cells}


def _entry(item: str, current: pd.DataFrame | None, baseline: pd.DataFrame | None) -> dict:
    return {
        "item_id": item,
        "reason": _reason(current, item),
        "baseline_reason": _reason(baseline, item),
    }


def _reason(table: pd.DataFrame | None, item: str) -> str:
    if table is None or table.empty or "item_id" not in table.columns:
        return "absent"
    rows = table.loc[table["item_id"].astype(str).eq(item)]
    if rows.empty:
        return "absent"
    fate = str(rows.iloc[0]["fate"])
    if fate == "kept":
        return "kept"
    return str(rows.iloc[0].get("reason") or "")


def _kept(table: pd.DataFrame | None) -> set[str]:
    if table is None or table.empty or "fate" not in table.columns:
        return set()
    return set(table.loc[table["fate"].astype(str).eq("kept"), "item_id"].astype(str))


def _tables(pools: Path) -> dict[str, pd.DataFrame]:
    found = {}
    if not pools.is_dir():
        return found
    for path in sorted(pools.rglob("*_fate.parquet")):
        cell = str(path.relative_to(pools).with_suffix("")).removesuffix("_fate")
        found[cell] = pd.read_parquet(path)
    return found
