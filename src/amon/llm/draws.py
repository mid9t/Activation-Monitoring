"""Seeded draws for step 03: keyed-hash order, seed 20261026, one salt per use. No label is read."""

from __future__ import annotations

from amon.cache.draws import keyed_order
from amon.cache.draws import smoke_subset as _smoke_subset
from amon.llm.config import generate_salt

__all__ = ["generate_sample", "keyed_order", "smoke_rows"]


def generate_sample(item_ids, split: str, cfg: dict) -> list[str]:
    """D6: the first `generate_check_n` ids of a split in keyed-hash order, salt llm_generate/<split>."""
    return keyed_order(item_ids, generate_salt(cfg, split), int(cfg["seed"]))[: int(cfg["generate_check_n"])]


def smoke_rows(table, cfg: dict, per_split: int | None = None):
    """The first 500 rows per split in keyed-hash order (salt llm_smoke), in .ids order.
    `table` comes from the guard inputs; a table with a label or messages column is refused."""
    limit = int(per_split or cfg["smoke_rows_per_split"])
    return _smoke_subset(table, limit, salt=cfg["salts"]["smoke"], seed=int(cfg["seed"]))
