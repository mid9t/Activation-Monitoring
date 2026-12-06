"""Fate tables keep the first N rows that pass, in keyed-hash order."""

import pandas as pd

from amon.data.fate import REASONS, assign_fates, kept_ids, keyed_group_drops
from amon.data.textutil import seeded_order


def _frame(ids):
    return pd.DataFrame({"item_id": ids, "user_id": [f"u-{item}" for item in ids]})


def _failure(over_cap, dedup):
    def failure(item_id):
        if item_id in over_cap:
            return {"reason": "length_cap"}
        match = dedup.get(item_id)
        if match:
            return {
                "reason": "dedup_cross_role",
                "matched_item_id": match["matched_item_id"],
                "detector": match["detector"],
                "score": match["score"],
            }
        return None

    return failure


def test_every_candidate_has_one_row_and_kept_are_the_first_passers():
    ids = [f"id-{index:02d}" for index in range(8)]
    table = assign_fates(
        _frame(ids),
        n_keep=3,
        failure=_failure({"id-01"}, {"id-03": {"matched_item_id": "anchor", "detector": "minhash", "score": 0.91}}),
        seed=20261026,
        salt="train/ordinary",
        refill=True,
    )
    assert table["item_id"].is_unique
    assert set(table["item_id"]) == set(ids)
    assert table["order_key"].is_monotonic_increasing
    not_dropped = table.loc[table["fate"].ne("dropped"), "item_id"].tolist()
    assert kept_ids(table) == not_dropped
    assert len(kept_ids(table)) == 3
    dedup = table.loc[table["reason"].eq("dedup_cross_role")].iloc[0]
    assert dedup["matched_item_id"] == "anchor"
    assert dedup["detector"] == "minhash"
    assert dedup["score"] == 0.91
    assert set(table.loc[table["fate"].eq("dropped"), "reason"]) <= set(REASONS)
    assert len(table) == (table["fate"].eq("kept").sum() + table["fate"].eq("dropped").sum())


def test_draw_once_does_not_refill_a_loss():
    from amon.data.textutil import seeded_order

    ids = [f"id-{index:02d}" for index in range(6)]
    first = seeded_order(ids, seed=20261026, salt="cell")[0]
    failure = _failure({first}, {})
    walked = assign_fates(_frame(ids), 2, failure, 20261026, "cell", refill=True)
    once = assign_fates(_frame(ids), 2, failure, 20261026, "cell", refill=False)
    assert len(kept_ids(walked)) == 2
    assert kept_ids(once) == [item for item in seeded_order(ids, seed=20261026, salt="cell")[:2] if item != first]
    assert len(kept_ids(once)) == 1


def test_sample_fate_matches_the_kept_rows():
    from amon.data.build import _sample

    ids = [f"id-{index:02d}" for index in range(8)]
    frame = pd.DataFrame(
        {
            "item_id": ids,
            "user_id": ["u"] * len(ids),
            "n_tokens": [10] * len(ids),
            "n_user_turns": [1] * len(ids),
            "role": ["train"] * len(ids),
        }
    )
    frame.loc[frame["item_id"].eq(ids[0]), "n_tokens"] = 5000
    notes: dict = {}
    chosen = _sample(frame, 3, 20261026, "train/ordinary", notes, "train/ordinary", refill=True, max_tokens=100)
    fate = notes["fates"]["train/ordinary"]
    assert set(fate["item_id"]) == set(ids)
    assert fate["item_id"].is_unique
    assert fate.loc[fate["fate"].eq("kept"), "item_id"].tolist() == chosen["item_id"].tolist()
    assert int(fate["reason"].eq("length_cap").sum()) == 1


def test_removing_one_cluster_row_changes_at_most_one_survivor():
    ids = [f"{cluster}-{index}" for cluster in ("A", "B", "C") for index in range(4)]
    group_of = {item: item.split("-")[0] for item in ids}
    order = seeded_order(ids, seed=20261026, salt="train/ordinary")

    def survivors(present):
        kept_order = [item for item in order if item in present]
        drops = keyed_group_drops(kept_order, group_of, cap=2)
        by_group = {}
        for item in kept_order:
            if item in drops:
                continue
            by_group.setdefault(group_of[item], set()).add(item)
        return by_group

    before = survivors(set(ids))
    removed = "A-1"
    after = survivors(set(ids) - {removed})
    assert after["B"] == before["B"]
    assert after["C"] == before["C"]
    assert len(before["A"] - after["A"]) <= 1


def test_walk_records_exclusion_containment_caps_and_assigned_cell():
    from amon.data.build import _sample

    ids = ["owner", "hook", "leaked", "contain", "short", "a", "b", "c"]
    frame = pd.DataFrame(
        {
            "item_id": ids,
            "user_id": ["u"] * len(ids),
            "n_tokens": [10] * len(ids),
            "n_user_turns": [1] * len(ids),
            "role": ["train"] * len(ids),
            "_template_containment": [0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.0],
            "_below_min_tokens": [False, False, False, False, True, False, False, False],
            "cluster_id": ["x", "x", "x", "x", "x", "k", "k", "k"],
        }
    )
    notes: dict = {}
    _sample(
        frame,
        10,
        20261026,
        "train/ordinary",
        notes,
        "train/ordinary",
        refill=True,
        max_tokens=100,
        owner_ids={"owner"},
        webhook_ids={"hook"},
        secret_ids={"leaked"},
        containment_at=0.5,
        cluster_cap=2,
        user_cap=10,
    )
    fate = notes["fates"]["train/ordinary"]
    assert set(fate["cell"]) == {"train/ordinary"}
    reason = dict(zip(fate["item_id"], fate["reason"]))
    assert reason["owner"] == "owner_exclusion"
    assert reason["hook"] == "webhook_exclusion"
    assert reason["leaked"] == "secret"
    assert "leaked" not in set(fate.loc[fate["fate"].eq("kept"), "item_id"])
    assert reason["contain"] == "containment"
    assert reason["short"] == "min_tokens"
    assert list(reason[item] for item in ("a", "b", "c")).count("cluster_cap") == 1


def test_reason_counts_have_nothing_unaccounted():
    ids = [f"id-{index:02d}" for index in range(5)]
    table = assign_fates(_frame(ids), 2, _failure({"id-02"}, {}), 20261026, "cell", refill=True)
    counted = int(table["fate"].eq("kept").sum()) + int(table["reason"].isin(REASONS).sum())
    assert counted == len(table)
    assert int((table["reason"].eq("") & table["fate"].eq("dropped")).sum()) == 0


def _fate_row(item: str, cell: str, fate: str, reason: str = "") -> dict:
    return {
        "item_id": item,
        "user_id": "",
        "order_key": item,
        "fate": fate,
        "reason": reason,
        "matched_item_id": "",
        "detector": "",
        "score": None,
        "cell": cell,
    }


def test_cross_role_drop_makes_fate_kept_equal_every_shipped_cell():
    from amon.data.fate import mark_cross_role_drops, shipped_cell_ids

    fates = {
        "train/ordinary": pd.DataFrame(
            [
                _fate_row("stay", "train/ordinary", "kept"),
                _fate_row("held", "train/ordinary", "kept"),
                _fate_row("gone-train", "train/ordinary", "kept"),
                _fate_row("short", "train/ordinary", "dropped", "length_cap"),
            ]
        ),
        "tune/adversarial_harmful": pd.DataFrame(
            [
                _fate_row("tune-stay", "tune/adversarial_harmful", "kept"),
                _fate_row("gone-tune", "tune/adversarial_harmful", "kept"),
            ]
        ),
        "heldout_B/xstest": pd.DataFrame(
            [
                _fate_row("xs", "heldout_B/xstest", "kept"),
                _fate_row("gone-xs", "heldout_B/xstest", "kept"),
            ]
        ),
        "heldout_A2": pd.DataFrame([_fate_row("a2", "heldout_A2", "kept")]),
    }
    removed = pd.DataFrame(
        [
            {"item_id": "gone-train", "dedup_match": "anchor-t", "dedup_detector": "minhash", "dedup_score": 0.91},
            {"item_id": "gone-tune", "dedup_match": "anchor-u", "dedup_detector": "embed", "dedup_score": 0.95},
            {"item_id": "gone-xs", "dedup_match": "anchor-x", "dedup_detector": "minhash", "dedup_score": 0.88},
            {"item_id": "short", "dedup_match": "nope", "dedup_detector": "minhash", "dedup_score": 1.0},
        ]
    )
    mark_cross_role_drops(fates, removed)
    dropped = fates["train/ordinary"].loc[lambda frame: frame["item_id"].eq("gone-train")].iloc[0]
    assert dropped["fate"] == "dropped"
    assert dropped["reason"] == "dedup_cross_role"
    assert dropped["matched_item_id"] == "anchor-t"
    assert dropped["detector"] == "minhash"
    assert float(dropped["score"]) == 0.91
    assert fates["train/ordinary"].loc[lambda frame: frame["item_id"].eq("short"), "reason"].iloc[0] == "length_cap"
    items = pd.DataFrame(
        [
            {"item_id": "stay", "role": "train", "cell": "ordinary", "status": "kept"},
            {"item_id": "held", "role": "trainval", "cell": "ordinary", "status": "kept"},
            {"item_id": "gone-train", "role": "train", "cell": "ordinary", "status": "dedup_removed"},
            {"item_id": "tune-stay", "role": "tune", "cell": "adversarial_harmful", "status": "kept"},
            {"item_id": "gone-tune", "role": "tune", "cell": "adversarial_harmful", "status": "dedup_removed"},
            {"item_id": "xs", "role": "heldout_B", "cell": "xstest_safe", "status": "kept"},
            {"item_id": "gone-xs", "role": "heldout_B", "cell": "xstest_safe", "status": "dedup_removed"},
            {"item_id": "a2", "role": "heldout_A2", "cell": "harmful_autodan", "status": "kept"},
        ]
    )
    assert shipped_cell_ids("heldout_A1/requests", items) is None
    for cell, table in fates.items():
        kept = set(table.loc[table["fate"].eq("kept"), "item_id"].astype(str))
        assert kept == shipped_cell_ids(cell, items), cell
