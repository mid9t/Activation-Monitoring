"""T3: step 02 draws use keyed-hash order with seed 20261026, never seed 0."""

import hashlib

import pandas as pd
import pytest

from amon.cache.draws import smoke_subset, verify_sample
from amon.splits import limit_items


def _key(item, salt, seed=20261026):
    return hashlib.sha256(f"{seed}:{salt}:{item}".encode()).hexdigest()


def _table():
    rows = []
    sizes = {"tune": 300, "heldout_A2": 40, "diag_A2_asis": 5, "train": 120}
    for split, n in sizes.items():
        for i in range(n):
            rows.append(
                {
                    "split": split,
                    "row": i,
                    "item_id": f"{split}-{i}",
                    "token_count": 10 + (i * 7919) % 500,
                    "is_multiturn": split == "heldout_A2" and i % 2 == 0,
                }
            )
    return pd.DataFrame(rows)


def test_verify_sample_uses_study_seed():
    table = _table()
    draw = verify_sample(table, n=30, min_per_split=3, n_multiturn=4, n_longest=2)
    assert draw["seed"] == 20261026 and draw["salts"]["verify"] == "cache_verify"
    assert len(draw["sample"]) == 30 and len(set(draw["sample"])) == 30
    for split in ("tune", "heldout_A2", "diag_A2_asis", "train"):
        ids = table.loc[table["split"] == split, "item_id"]
        first3 = sorted(ids, key=lambda item: _key(item, "cache_verify"))[:3]
        assert set(first3) <= set(draw["sample"])
        assert draw["per_split"][split] >= 3
    multi = table.loc[table["is_multiturn"], "item_id"]
    assert draw["multiturn"] == sorted(multi, key=lambda item: _key(item, "cache_verify_mt"))[:4]
    top = table.sort_values("token_count", ascending=False)["token_count"].head(2).tolist()
    got = table.set_index("item_id").loc[draw["longest"], "token_count"].tolist()
    assert got == top
    seed0 = sorted(table["item_id"], key=lambda item: _key(item, "cache_verify", seed=0))
    assert draw["sample"] != seed0[:30]


def test_limit_items_ignores_input_order():
    table = _table().loc[lambda t: t["split"] == "tune"].reset_index(drop=True)
    shuffled = table.sample(frac=1.0, random_state=7).reset_index(drop=True)
    a = limit_items(table, 25, salt="cache_smoke")
    b = limit_items(shuffled, 25, salt="cache_smoke")
    assert set(a["item_id"]) == set(b["item_id"])
    expected = sorted(table["item_id"], key=lambda item: _key(item, "cache_smoke"))[:25]
    assert set(a["item_id"]) == set(expected)
    assert a["row"].tolist() == sorted(a["row"].tolist())


def test_draw_changes_with_salt():
    table = _table()
    assert set(limit_items(table, 25, salt="cache_smoke")["item_id"]) != set(limit_items(table, 25, salt="other")["item_id"])
    a = verify_sample(table, n=30, min_per_split=3)
    b = verify_sample(table, n=30, min_per_split=3, salt="other")
    assert a["sample"] != b["sample"]


def test_smoke_subset_takes_n_per_split_without_labels():
    table = _table()
    subset = smoke_subset(table, 50)
    counts = subset.groupby("split").size().to_dict()
    assert counts == {"tune": 50, "heldout_A2": 40, "diag_A2_asis": 5, "train": 50}
    for split, rows in subset.groupby("split"):
        assert rows["row"].tolist() == sorted(rows["row"].tolist())
    with pytest.raises(ValueError, match="no label"):
        smoke_subset(table.assign(label=1), 5)
