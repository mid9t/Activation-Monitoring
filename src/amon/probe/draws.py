"""Step 04's draws: keyed-hash order, the study seed and one salt per use. No fit draws anything."""

from __future__ import annotations

import numpy as np

from amon.cache.draws import keyed_order
from amon.splits import STUDY_SEED


def shuffled_labels(item_ids, y, salt: str, seed: int = STUDY_SEED) -> np.ndarray:
    """Row i takes the label of the row at position i in keyed-hash order."""
    ids = [str(item) for item in item_ids]
    row_of = {item: row for row, item in enumerate(ids)}
    if len(row_of) != len(ids) or len(ids) != len(y):
        raise ValueError("shuffled labels need one unique id per label")
    return np.asarray(y)[[row_of[item] for item in keyed_order(ids, salt, seed)]]


def verify_rows(item_ids, n: int, salt: str, seed: int = STUDY_SEED) -> list[int]:
    """Row numbers of the first n ids in keyed-hash order, ascending."""
    ids = [str(item) for item in item_ids]
    row_of = {item: row for row, item in enumerate(ids)}
    return sorted(row_of[item] for item in keyed_order(ids, salt, seed)[:n])


def draws_record(cfg: dict) -> dict:
    """The seed and every salt, as the store's manifest records them."""
    if int(cfg["seed"]) != STUDY_SEED:
        raise ValueError(f"configs/probe.yaml has seed {cfg['seed']}, the study's is {STUDY_SEED}")
    return {"seed": STUDY_SEED, "order": 'sha256("<seed>:<salt>:<id>")', "salts": dict(cfg["salts"])}
