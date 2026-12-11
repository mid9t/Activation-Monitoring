"""Seeded draws for step 02: keyed-hash order, seed 20261026, one salt per use.

Ids sort by sha256("20261026:<salt>:<item_id>"), as the fate table does, so a
draw does not depend on input order and changes only with the salt.
"""

from __future__ import annotations

import pandas as pd

from amon.splits import STUDY_SEED, limit_items, order_key

__all__ = ["STUDY_SEED", "keyed_order", "smoke_subset", "verify_sample"]


def keyed_order(ids, salt: str, seed: int = STUDY_SEED) -> list[str]:
    """Ids sorted by (order_key, id), as amon.data.textutil.seeded_order sorts them."""
    ordered = [str(item) for item in ids]
    return sorted(ordered, key=lambda item: (order_key(item, seed, salt), item))


def _no_label(table: pd.DataFrame) -> None:
    if "label" in table.columns or "messages" in table.columns:
        raise ValueError("step 02 draws take cache_inputs rows, which carry no label or messages")


def smoke_subset(table: pd.DataFrame, per_split: int, salt: str = "cache_smoke", seed: int = STUDY_SEED) -> pd.DataFrame:
    """The first `per_split` rows of each split in keyed order, returned in .ids order."""
    _no_label(table)
    parts = []
    for split, rows in table.groupby("split", sort=True):
        rows = rows.sort_values("row")
        parts.append(limit_items(rows, per_split, seed=seed, salt=salt))
    return pd.concat(parts, ignore_index=True)


def verify_sample(
    table: pd.DataFrame,
    *,
    n: int = 200,
    min_per_split: int = 8,
    n_multiturn: int = 16,
    n_longest: int = 4,
    salt: str = "cache_verify",
    salt_mt: str = "cache_verify_mt",
    seed: int = STUDY_SEED,
) -> dict:
    """D6: `n` rows in keyed order with at least `min_per_split` from each split,
    plus `n_multiturn` multi-turn rows (own salt), plus the `n_longest` longest rows.

    Returns item id lists. `all` is their union in a stable order.
    """
    _no_label(table)
    split_of = dict(zip(table["item_id"], table["split"]))
    order = keyed_order(table["item_id"].tolist(), salt, seed)
    chosen: list[str] = []
    taken: dict[str, int] = {}
    for item in order:
        split = split_of[item]
        if taken.get(split, 0) < min_per_split:
            chosen.append(item)
            taken[split] = taken.get(split, 0) + 1
    picked = set(chosen)
    for item in order:
        if len(chosen) >= n:
            break
        if item not in picked:
            chosen.append(item)
            picked.add(item)
    multi_ids = table.loc[table["is_multiturn"].astype(bool), "item_id"].tolist()
    multiturn = keyed_order(multi_ids, salt_mt, seed)[:n_multiturn]
    longest = (
        table.sort_values(["token_count", "item_id"], ascending=[False, True])["item_id"].head(n_longest).tolist()
    )
    union = list(dict.fromkeys([*chosen, *multiturn, *longest]))
    return {
        "seed": seed,
        "salts": {"verify": salt, "verify_mt": salt_mt},
        "sample": chosen,
        "multiturn": multiturn,
        "longest": longest,
        "all": union,
        "per_split": {split: sum(1 for item in chosen if split_of[item] == split) for split in sorted(set(split_of.values()))},
    }
