"""WildChat pool filters run before any cell is drawn."""

import pandas as pd

from amon.data.build import filter_wildchat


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
