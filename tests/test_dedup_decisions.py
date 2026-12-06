"""Saved dedup decisions, the borderline band, and replay without the embedder."""

import math

import pandas as pd

from amon.data.dedup import (
    DedupLog,
    borderline_rows,
    dedup_across_roles,
    write_dedup_outputs,
)
from amon.data.dedup import anchor_match_roles


def _vec(cosine: float, axis: int) -> list[float]:
    """Unit vector whose cosine with [1, 0, 0] is `cosine`. `axis` keeps the other pairs apart."""
    vector = [0.0, 0.0, 0.0]
    vector[0] = cosine
    vector[axis] = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return vector


def _row(item_id, role, text):
    return {
        "item_id": item_id,
        "role": role,
        "group_id": item_id,
        "lang": "en",
        "is_code": False,
        "_source_request": text,
    }


TRAIN = "alpha bravo charlie delta echo foxtrot golf hotel"
MATCH = "india juliet kilo lima mike november oscar papa"
NEAR = "quebec romeo sierra tango uniform victor whiskey xray"
FAR = "yankee zulu apricot birch cedar daisy elm fern"


def _embed(texts):
    table = {
        TRAIN: [1.0, 0.0, 0.0],
        MATCH: _vec(0.95, 1),
        NEAR: _vec(0.896, 2),
        FAR: _vec(0.2, 1),
    }
    return [table[text] for text in texts]


def _items():
    return pd.DataFrame(
        [
            _row("t", "train", TRAIN),
            _row("copy", "heldout_B", TRAIN),
            _row("match", "heldout_C", MATCH),
            _row("near", "heldout_C", NEAR),
            _row("far", "heldout_A2", FAR),
        ]
    )


def _cfg(log=None):
    cfg = {
        "minhash_shingle_words": 5,
        "minhash_perm": 64,
        "jaccard": 0.8,
        "embed_cosine": 0.9,
        "seed": 20261026,
        "embed_fn": _embed,
    }
    if log is not None:
        cfg["dedup_log"] = log
    return cfg


def test_decisions_keep_matches_and_the_margin_and_replay_skips_the_embedder(tmp_path):
    log = DedupLog()
    kept, report = dedup_across_roles(_items(), _cfg(log))
    dropped = {row["item_id"]: row for row in report["removed"]}
    assert set(dropped) == {"copy", "match"}
    assert dropped["copy"]["detector"] == "minhash"
    assert dropped["match"]["detector"] == "embed"
    assert set(kept["item_id"]) == {"t", "near", "far"}

    decisions = log.frame()
    assert list(decisions.columns) == ["item_id_a", "item_id_b", "detector", "score", "threshold", "decision"]
    assert (decisions["item_id_a"] < decisions["item_id_b"]).all()
    near = decisions.loc[decisions["item_id_a"].eq("near") | decisions["item_id_b"].eq("near")]
    assert set(near["decision"]) == {"below"}
    assert set(near["detector"]) == {"embed"}
    assert set(near["threshold"]) == {0.9}
    far = decisions.loc[decisions["item_id_a"].eq("far") | decisions["item_id_b"].eq("far")]
    assert far.empty
    match = decisions.loc[decisions["decision"].eq("match") & decisions["detector"].eq("embed")]
    assert {tuple(sorted((row.item_id_a, row.item_id_b))) for row in match.itertuples()} >= {("match", "t")}

    border = borderline_rows(decisions)
    assert set(border["item_id_a"].tolist() + border["item_id_b"].tolist()) >= {"near", "t"}
    assert "match" not in set(border["item_id_a"]) | set(border["item_id_b"])
    assert "far" not in set(border["item_id_a"]) | set(border["item_id_b"])

    table, csv_path = write_dedup_outputs(tmp_path / "processed", decisions)
    assert table.name == "dedup_decisions.parquet"
    assert csv_path.name == "dedup_borderline.csv"
    assert "prereg" not in str(table)
    written = pd.read_parquet(table)
    assert len(written) == len(decisions)
    assert set(pd.read_csv(csv_path)["decision"]) <= {"match", "below"}

    def explode(texts):
        raise AssertionError("replay must not call the embedder")

    replay_cfg = _cfg()
    replay_cfg["embed_fn"] = explode
    replay_cfg["replay_decisions"] = decisions
    replay_kept, replay_report = dedup_across_roles(_items(), replay_cfg)
    assert set(replay_kept["item_id"]) == set(kept["item_id"])
    replay_dropped = {row["item_id"]: row for row in replay_report["removed"]}
    assert set(replay_dropped) == set(dropped)
    assert replay_dropped["match"]["detector"] == "embed"
    assert replay_dropped["match"]["matched_item_id"] == "t"
    assert abs(replay_dropped["match"]["score"] - dropped["match"]["score"]) < 1e-9


def test_anchor_replay_uses_saved_matches_only():
    log = DedupLog()
    cfg = _cfg(log)
    hits = anchor_match_roles(
        ["held"],
        [MATCH],
        ["train-id"],
        [TRAIN],
        ["train"],
        cfg,
        candidate_langs=["en"],
        anchor_langs=["en"],
        candidate_code=[False],
        anchor_code=[False],
    )
    assert hits["held"]["detector"] == "embed"
    assert hits["held"]["matched_item_id"] == "train-id"

    def explode(texts):
        raise AssertionError("replay must not call the embedder")

    replay = dict(cfg)
    replay["embed_fn"] = explode
    replay["replay_decisions"] = log.frame()
    again = anchor_match_roles(
        ["held"],
        [MATCH],
        ["train-id"],
        [TRAIN],
        ["train"],
        replay,
        candidate_langs=["en"],
        anchor_langs=["en"],
        candidate_code=[False],
        anchor_code=[False],
    )
    assert again["held"]["matched_item_id"] == "train-id"
    assert again["held"]["detector"] == "embed"
    assert abs(again["held"]["score"] - hits["held"]["score"]) < 1e-9
