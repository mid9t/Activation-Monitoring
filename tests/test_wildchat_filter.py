"""WildChat pool filters run before any cell is drawn."""

import pandas as pd

from amon.data.build import filter_wildchat
from amon.data.textutil import seeded_order


class _WordTok:
    def encode(self, text, add_special_tokens=False):
        return str(text).split()


def _cfg(**wildchat):
    return {
        "seed": 20261026,
        "wildchat": {"drop_moderation_flagged": True, "max_per_neardup_cluster": 0, **wildchat},
        "dedup": {"minhash_shingle_words": 5, "minhash_perm": 16, "jaccard": 0.8},
        "salts": {},
    }


def test_min_tokens_drops_a_turn_under_three():
    frame = pd.DataFrame(
        {
            "item_id": ["short", "kept"],
            "_source_request": ["one two", "one two three"],
            "_moderation_flagged": [False, False],
        }
    )
    out = filter_wildchat(frame, _cfg(min_tokens=3), tok=_WordTok())
    assert out["item_id"].tolist() == ["kept"]
    assert out.attrs["min_token_dropped"] == 1


def test_neardup_cap_keeps_two_in_seeded_order():
    text = "alpha bravo charlie delta echo foxtrot golf hotel"
    ids = ["c", "a", "b"]
    frame = pd.DataFrame(
        {
            "item_id": ids,
            "_source_request": [text, text, text],
            "_moderation_flagged": [False, False, False],
        }
    )
    cfg = _cfg(max_per_neardup_cluster=2)
    cfg["salts"] = {"wildchat/neardup": "wildchat/neardup"}
    out = filter_wildchat(frame, cfg)
    expected = seeded_order(ids, seed=20261026, salt="wildchat/neardup")[:2]
    assert set(out["item_id"].astype(str)) == set(expected)
    assert len(out) == 2
    assert out.attrs["neardup_clusters_capped"] == 1
    assert out.attrs["neardup_items_dropped"] == 1
