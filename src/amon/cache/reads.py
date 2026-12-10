"""Every parquet read step 02 makes, routed through guard_read for each held-out split.

The columns per file are fixed here, so a test can pin exactly what step 02 reads.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amon.guard import guard_read, is_held_out

PURPOSE = "step02_cache"

STEP02_READS: dict[str, tuple[str, ...]] = {
    "items.parquet": ("item_id", "cell", "is_multiturn", "turn_read_positions"),
    "tokens.parquet": ("item_id", "token_count", "last5_ids"),
    "cache_inputs.parquet": (
        "split",
        "row",
        "item_id",
        "offset",
        "token_count",
        "last5",
        "is_multiturn",
        "read_positions",
        "prefix_lengths",
        "reading_kinds",
        "long_context",
    ),
    "meta.parquet": ("item_id", "token_count"),
    "turns.parquet": (
        "reading_row",
        "item_id",
        "ids_row",
        "turn",
        "n_turns",
        "position",
        "prefix_len",
        "kind",
        "long_context",
    ),
}


def read_step02(path: Path, splits) -> pd.DataFrame:
    """Read the fixed columns of `path` after guard_read passes for every held-out split it covers."""
    path = Path(path)
    columns = list(STEP02_READS[path.name])
    for split in sorted(set(splits)):
        if is_held_out(split):
            guard_read(split, columns, purpose=PURPOSE)
    return pd.read_parquet(path, columns=columns)
