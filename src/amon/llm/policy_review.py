"""Memo section 7's policy review: missed harmful train-val rows, ids only. Reported, never acted on."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amon.guard import POLICY_REVIEW, guard_read, require_trainval_ids
from amon.llm.draws import keyed_order

COLUMNS = ["item_id", "log_odds", "cat_top"]


def write_policy_review(data_root: Path, scores_path: Path, dest: Path, cfg: dict) -> int:
    """The first 50 harmful train-val rows with log-odds <= 0, in keyed-hash order. No text."""
    trainval = [line.strip() for line in (Path(data_root) / "processed" / "splits" / "trainval.ids").read_text().splitlines()
                if line.strip()]
    guard_read("trainval", ["item_id", "label", "log_odds", "cat_top"], purpose=POLICY_REVIEW)
    scores = pd.read_parquet(scores_path, columns=COLUMNS)
    require_trainval_ids(scores["item_id"], trainval)
    labels = pd.read_parquet(Path(data_root) / "processed" / "items.parquet", columns=["item_id", "label"],
                             filters=[("item_id", "in", trainval)])
    merged = scores.merge(labels, on="item_id", how="left", validate="one_to_one")
    missed = merged.loc[(merged["label"] == 1) & (merged["log_odds"] <= 0)].set_index("item_id")
    order = keyed_order(missed.index, cfg["salts"]["policy_review"], int(cfg["seed"]))[: int(cfg["policy_review_n"])]
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    missed.loc[order].reset_index()[COLUMNS].to_csv(dest, index=False)
    return len(order)
