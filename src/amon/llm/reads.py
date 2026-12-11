"""Every parquet column step 03 reads for a split, routed through guard_read (purpose step03_guard).

`messages` is not listed: only amon.llm.inputs.encode_guard reads it.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amon.guard import guard_read

PURPOSE = "step03_guard"

BRANCH_COLUMNS = ("split", "row", "item_id", "turn", "n_turns", "offset", "kind", "long_context", "reading_row")
STEP03_READS: dict[str, tuple[str, ...]] = {
    "structure": ("item_id", "cell", "source", "is_multiturn", "turn_read_positions"),  # items.parquet
    "language": ("item_id", "cell", "lang", "lang_lid", "lang_agree", "is_code", "code_lang"),  # items.parquet
    "turns": ("reading_row", "item_id", "ids_row", "turn", "n_turns", "kind", "long_context"),  # step 02's turns.parquet
    "branches": BRANCH_COLUMNS,  # branches.parquet
}


def read_step03(path: Path, use: str, splits, ids: list[str] | None = None) -> pd.DataFrame:
    """Read the fixed columns for `use` after guard_read passes for every split.
    With `ids`, only those rows, in that order."""
    columns = list(STEP03_READS[use])
    for split in sorted(set(splits)):
        guard_read(split, columns, purpose=PURPOSE)
    if ids is None:
        return pd.read_parquet(path, columns=columns)
    frame = pd.read_parquet(path, columns=columns, filters=[("item_id", "in", list(ids))])
    return in_order(frame, ids)


def in_order(frame: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """One row per id, in the given order. A missing or repeated id stops the stage."""
    if frame["item_id"].duplicated().any():
        raise ValueError("items.parquet holds an item id more than once")
    missing = set(ids) - set(frame["item_id"])
    if missing:
        raise ValueError(f"{len(missing)} ids are missing from items.parquet, first {sorted(missing)[0]}")
    return frame.set_index("item_id").loc[list(ids)].reset_index()


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def study_tokens(processed: Path, split: str):
    """The study's token ids and offsets for one split. Read only; step 03 never writes them."""
    import numpy as np

    guard_read(split, ["item_id", "turn_read_positions"], purpose=PURPOSE)
    folder = Path(processed) / "input_ids"
    return np.load(folder / f"{split}.npy", mmap_mode="r"), np.load(folder / f"{split}.offsets.npy")
