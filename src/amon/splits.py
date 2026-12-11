"""Role lists, smoke routing, and the seeded sample used by stages 02 and 03."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROLES = [
    "train",
    "trainval",
    "tune",
    "heldout_A1",
    "heldout_A2",
    "heldout_B",
    "heldout_C",
    "pipeline",
]
GUARD_ROLES = [role for role in ROLES if role != "train"]


def parse_roles(text: str, *, allowed: list[str], default: list[str]) -> list[str]:
    """A comma list, or `default` when the argument is empty. Unknown names are rejected."""
    if not str(text).strip():
        return list(default)
    roles = [part.strip() for part in str(text).split(",") if part.strip()]
    unknown = [role for role in roles if role not in allowed]
    if unknown:
        known = ", ".join(allowed)
        raise SystemExit(f"unknown role(s): {', '.join(unknown)}. Known roles: {known}")
    return roles


def resolve_out_root(data_root: Path, out_root: Path, limit: int) -> Path:
    """Inputs stay on the data root. A --limit run writes under smoke/ unless $AMON_OUT is set."""
    data_root = Path(data_root)
    out_root = Path(out_root)
    if limit and out_root.resolve() == data_root.resolve():
        return data_root / "smoke"
    return out_root


STUDY_SEED = 20261026


def order_key(item_id: str, seed: int = STUDY_SEED, salt: str = "") -> str:
    """sha256 of `seed:salt:item_id`, the same key as amon.data.textutil.order_key.
    Kept here so step 02 never imports amon.data (the build and tokenizer code)."""
    return hashlib.sha256(f"{int(seed)}:{salt}:{item_id}".encode()).hexdigest()


def limit_items(items, limit: int, seed: int = STUDY_SEED, salt: str = "limit_items"):
    """Take `limit` rows in keyed-hash order and keep the caller's row order.

    Rows sort by sha256("<seed>:<salt>:<item_id>"), so the draw ignores input order.
    With a label column the draw is stratified, and both classes are included when
    `limit` is at least the number of classes, so the mass and generate checks see
    harmful and benign rows. Without one (step 02's cache_inputs) it is the first
    `limit` ids in keyed order.
    """
    frame = items.reset_index(drop=True)
    if limit <= 0 or limit >= len(frame):
        return frame
    keys = [order_key(str(item), seed, salt) for item in frame["item_id"]]
    rank = np.argsort(np.array([f"{key}:{item}" for key, item in zip(keys, frame["item_id"].astype(str))]), kind="stable")
    if "label" not in frame.columns:
        chosen = sorted(int(index) for index in rank[:limit])
        return frame.iloc[chosen].reset_index(drop=True)
    labels = frame["label"].to_numpy()
    classes = [np.flatnonzero(labels == label) for label in dict.fromkeys(labels.tolist())]
    shares = np.array([len(idx) * limit / len(frame) for idx in classes], dtype=np.float64)
    counts = np.floor(shares).astype(int)
    leftover = int(limit - counts.sum())
    for index in np.argsort(-(shares - counts)):
        if leftover <= 0:
            break
        if counts[index] < len(classes[index]):
            counts[index] += 1
            leftover -= 1
    if limit >= len(classes):
        for index, pool in enumerate(classes):
            if counts[index] == 0 and len(pool):
                donor = int(np.argmax(counts))
                if counts[donor] > 1:
                    counts[donor] -= 1
                    counts[index] += 1
    position = np.empty(len(frame), dtype=np.int64)
    position[rank] = np.arange(len(frame))
    chosen: list[int] = []
    for pool, count in zip(classes, counts):
        count = int(count)
        if count <= 0:
            continue
        ordered = pool[np.argsort(position[pool], kind="stable")]
        chosen.extend(int(value) for value in ordered[:count])
    chosen.sort()
    return frame.iloc[chosen].reset_index(drop=True)
