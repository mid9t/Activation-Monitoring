"""WildChat pool filters run before any cell is drawn."""

import pandas as pd

from amon.data.build import dedup_language_rows, filter_wildchat, language_agreement_report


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
    assert set(out["item_id"]) == {"short", "kept"}
    assert bool(out.loc[out["item_id"].eq("short"), "_below_min_tokens"].iloc[0]) is True
    assert bool(out.loc[out["item_id"].eq("kept"), "_below_min_tokens"].iloc[0]) is False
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
    assert set(out["item_id"].astype(str)) == set(ids)
    assert out["cluster_id"].nunique() == 1
    assert out.attrs["neardup_clusters_capped"] == 1
    assert out.attrs["neardup_items_dropped"] == 1
    report = out.attrs["neardup_cluster_report"]
    assert report["largest"][0]["size"] == 3
    assert report["sizes"]["3"] == 1
    assert len(report["chaining"][0]["sample"]) == 3
    assert report["chaining"][0]["min_jaccard_in_sample"] == 1.0
    assert report["chaining"][0]["chained"] is False


def test_language_agreement_report_is_filled_after_the_model():
    frame = pd.DataFrame({"lang_agree": [True, False, True]})
    report = language_agreement_report(frame, used_model=True)
    assert report["pool"] == 3
    assert report["agree"] == 2
    assert report["disagree"] == 1
    assert report["lid"] == "fastText lid.176"


def test_dedup_by_language_counts_every_removal_by_detector():
    kept = pd.DataFrame({"lang": ["English", "English", "Chinese"]})
    removed = pd.DataFrame(
        {
            "lang": ["en", "en", "Chinese"],
            "dedup_detector": ["embed", "minhash", "embed"],
        }
    )
    rows = dedup_language_rows(kept, removed)
    removed_total = sum(row["removed"] for row in rows)
    assert removed_total == 3
    assert all(row["lang"] != "English" for row in rows)
    english = [row for row in rows if row["lang"] == "en"]
    assert sum(row["removed"] for row in english) == 2
    assert {row["kept"] for row in english} == {2}
    assert {row["detector"] for row in english if row["removed"]} == {"embed", "minhash"}
    assert all(row["english_rate"] > 0 for row in rows)
