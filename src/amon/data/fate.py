"""One fate row per candidate, in keyed-hash order."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amon.data.textutil import order_key, seeded_order

# The first check that fails is the reason. past_walk means every check passed
# and the cell already had its kept rows.
REASONS = (
    "owner_exclusion",
    "webhook_exclusion",
    "secret",
    "containment",
    "language",
    "code_rule",
    "min_tokens",
    "cluster_cap",
    "user_cap",
    "length_cap",
    "dedup_cross_role",
    "past_walk",
)


def keyed_group_drops(order: list[str], group_of: dict[str, str], cap: int) -> set[str]:
    """Ids past the first `cap` members of their group in `order`.

    `order` is the keyed-hash order. A row with no group is not capped.
    """
    if cap <= 0:
        return set()
    seen: dict[str, int] = {}
    drops: set[str] = set()
    for item in order:
        group = group_of.get(item) or ""
        if not group:
            continue
        seen[group] = seen.get(group, 0) + 1
        if seen[group] > int(cap):
            drops.add(item)
    return drops


def assign_fates(
    frame: pd.DataFrame,
    n_keep: int,
    failure,
    seed: int,
    salt: str,
    refill: bool,
    id_col: str = "item_id",
    assigned_cell: str = "",
) -> pd.DataFrame:
    """Order `frame` by `order_key` and give every id one fate.

    `failure(item_id)` returns None when the row passes, or a mapping with
    `reason` and, for a dedup drop, `matched_item_id`, `detector`, and `score`.
    A walked cell keeps the first `n_keep` rows that pass. A draw-once cell
    keeps the rows that pass among the first `n_keep` positions.
    """
    if frame.empty:
        return _empty()
    ids = frame[id_col].astype(str).tolist()
    order = seeded_order(ids, seed=seed, salt=salt)
    users = {}
    if "user_id" in frame.columns:
        users = dict(zip(ids, frame["user_id"].tolist()))
    rows = []
    kept = 0
    target = max(int(n_keep), 0)
    for index, item in enumerate(order):
        failed = failure(item) or {}
        reason = failed.get("reason") or ""
        if reason:
            fate = "dropped"
        elif refill and kept < target:
            fate = "kept"
            reason = ""
            kept += 1
        elif not refill and index < target:
            fate = "kept"
            reason = ""
            kept += 1
        else:
            fate = "dropped"
            reason = "past_walk"
        rows.append(
            {
                "item_id": item,
                "user_id": users.get(item, ""),
                "order_key": order_key(item, seed, salt),
                "fate": fate,
                "reason": reason,
                "matched_item_id": failed.get("matched_item_id", "") or "",
                "detector": failed.get("detector", "") or "",
                "score": failed.get("score", None),
                "cell": assigned_cell,
            }
        )
    return pd.DataFrame(rows)


def kept_ids(table: pd.DataFrame) -> list[str]:
    if table.empty:
        return []
    return table.loc[table["fate"].eq("kept"), "item_id"].astype(str).tolist()


def visited_rows(table: pd.DataFrame, n_keep: int, refill: bool) -> pd.DataFrame:
    """Rows the draw actually looked at. Later rows are still in the fate table."""
    if table.empty:
        return table
    if not refill:
        return table.iloc[: min(int(n_keep), len(table))]
    seen_kept = 0
    last = len(table)
    for index, fate in enumerate(table["fate"].tolist()):
        if fate == "kept":
            seen_kept += 1
        if seen_kept >= int(n_keep):
            last = index + 1
            break
    return table.iloc[:last]


def write_fate_tables(tables: dict[str, pd.DataFrame], directory: Path) -> None:
    """Write `processed/pools/<cell>_fate.parquet`. A slash in the cell name is a directory."""
    directory = Path(directory)
    for name, table in tables.items():
        path = directory / f"{name}_fate.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(path, index=False)


def _empty() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "item_id",
            "user_id",
            "order_key",
            "fate",
            "reason",
            "matched_item_id",
            "detector",
            "score",
            "cell",
        ]
    )
