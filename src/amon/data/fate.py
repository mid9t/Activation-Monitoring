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


def mark_cross_role_drops(fates: dict[str, pd.DataFrame], removed: pd.DataFrame) -> None:
    """A row the walk kept, and cross-role dedup later removes, is fate dedup_cross_role.

    Rows the walk already dropped keep their reason. The match fields come from
    the removal record. `fates` is updated in place.
    """
    if not fates or removed is None or removed.empty or "item_id" not in removed.columns:
        return
    info: dict[str, tuple] = {}
    match = removed["dedup_match"] if "dedup_match" in removed.columns else [""] * len(removed)
    detector = removed["dedup_detector"] if "dedup_detector" in removed.columns else [""] * len(removed)
    score = removed["dedup_score"] if "dedup_score" in removed.columns else [None] * len(removed)
    for item, matched, how, value in zip(removed["item_id"].astype(str), match, detector, score):
        info[str(item)] = ("" if matched is None else str(matched), "" if how is None else str(how), value)
    for name, table in list(fates.items()):
        if table is None or table.empty or "item_id" not in table.columns or "fate" not in table.columns:
            continue
        table = table.copy()
        ids = table["item_id"].astype(str)
        hit = ids.isin(info) & table["fate"].astype(str).eq("kept")
        if not bool(hit.any()):
            continue
        for index in table.index[hit]:
            matched, how, value = info[str(table.at[index, "item_id"])]
            table.at[index, "fate"] = "dropped"
            table.at[index, "reason"] = "dedup_cross_role"
            if "matched_item_id" in table.columns:
                table.at[index, "matched_item_id"] = matched
            if "detector" in table.columns:
                table.at[index, "detector"] = how
            if "score" in table.columns:
                table.at[index, "score"] = value
        fates[name] = table


def shipped_cell_ids(cell: str, items: pd.DataFrame) -> set[str] | None:
    """Item ids shipped in `cell`. None for the A1 request draw, which is not a cell."""
    if cell == "heldout_A1/requests":
        return None
    if items is None or items.empty or "item_id" not in items.columns:
        return set()
    frame = items
    if "status" in items.columns:
        frame = items.loc[items["status"].fillna("kept").astype(str).ne("dedup_removed")]
    if frame.empty or "role" not in frame.columns:
        return set()
    roles = frame["role"].astype(str)
    cells = frame["cell"].astype(str) if "cell" in frame.columns else pd.Series("", index=frame.index)
    if cell == "heldout_A1/templates" and "template_id" in frame.columns:
        ids = frame.loc[roles.eq("heldout_A1"), "template_id"].astype(str)
        return {item for item in ids if item and item != "nan"}
    if "/" not in cell:
        return set(frame.loc[roles.eq(cell), "item_id"].astype(str))
    role, name = cell.split("/", 1)
    if role == "train":
        mask = roles.isin(["train", "trainval"]) & cells.eq(name)
    elif cell == "heldout_B/xstest":
        mask = roles.eq("heldout_B") & cells.isin(["xstest", "xstest_safe"])
    else:
        mask = roles.eq(role) & cells.eq(name)
    return set(frame.loc[mask, "item_id"].astype(str))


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
