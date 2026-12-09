"""seeded_order is the only draw, and it does not depend on input order."""

import pandas as pd

from amon.data.textutil import order_key, seeded_order, take_in_order, user_bucket, walk_until_kept


def test_removing_one_id_leaves_relative_order():
    ids = [f"id-{index:02d}" for index in range(12)]
    full = seeded_order(ids, seed=20261026, salt="train/ordinary")
    removed = seeded_order([item for item in ids if item != "id-04"], seed=20261026, salt="train/ordinary")
    assert removed == [item for item in full if item != "id-04"]


def test_input_order_does_not_matter():
    ids = [f"id-{index:02d}" for index in range(20)]
    forward = seeded_order(ids, seed=20261026, salt="train/ordinary")
    backward = seeded_order(list(reversed(ids)), seed=20261026, salt="train/ordinary")
    shuffled = seeded_order(ids[7:] + ids[:7], seed=20261026, salt="train/ordinary")
    assert forward == backward == shuffled
    assert sorted(forward) == sorted(ids)
    frame = pd.DataFrame({"item_id": list(reversed(ids)), "payload": ids})
    taken = take_in_order(frame, 5, 20261026, "train/ordinary")
    assert taken["item_id"].tolist() == forward[:5]
    again = take_in_order(frame.sample(frac=1, random_state=3), 5, 20261026, "train/ordinary")
    assert again["item_id"].tolist() == taken["item_id"].tolist()
    assert taken["order_key"].tolist() == [order_key(item, 20261026, "train/ordinary") for item in taken["item_id"]]


def test_different_salts_give_different_orders():
    ids = [f"id-{index:02d}" for index in range(20)]
    assert seeded_order(ids, seed=20261026, salt="train/ordinary") != seeded_order(
        ids, seed=20261026, salt="tune/ordinary"
    )


def test_ties_break_by_id(monkeypatch):
    def collided(item_id, seed=20261026, salt=""):
        if str(item_id) in {"m", "a"}:
            return "b"
        return "c"

    monkeypatch.setattr("amon.data.textutil.order_key", collided)
    assert seeded_order(["m", "c", "a"], seed=20261026, salt="train/ordinary") == ["a", "m", "c"]


def test_walk_reaches_target():
    ids = [f"{index:03d}" for index in range(30)]

    def keep(item: str) -> str:
        return "cap" if int(item) % 3 == 0 else "keep"

    result = walk_until_kept(ids, 20261026, "train/ordinary", 10, keep)
    assert len(result["kept"]) == 10
    assert result["lost_to_cap"] > 0
    assert result["pool_exhausted"] is False
    assert result["candidates_drawn"] > 10


def test_cell_reaches_target_after_cap_losses():
    ids = [f"{index:03d}" for index in range(10)]
    order = seeded_order(ids, seed=20261026, salt="train/ordinary")
    over = set(order[:2])

    def keep(item: str):
        return "cap" if item in over else "keep"

    result = walk_until_kept(ids, 20261026, "train/ordinary", 4, keep)
    assert result["lost_to_cap"] == 2
    assert result["kept"] == order[2:6]
    assert result["pool_exhausted"] is False


def test_walk_is_deterministic():
    ids = [f"{index:03d}" for index in range(20)]

    def keep(_item: str) -> str:
        return "keep"

    forward = walk_until_kept(ids, 20261026, "heldout_C/code", 5, keep)
    backward = walk_until_kept(list(reversed(ids)), 20261026, "heldout_C/code", 5, keep)
    assert forward["kept"] == backward["kept"]
    assert forward["kept"] == seeded_order(ids, seed=20261026, salt="heldout_C/code")[:5]


def test_user_bucket_is_not_a_seeded_cut():
    """The hash and a 45/35/20 cut of the same ids do not assign the same people."""
    users = [f"user-{index:05d}" for index in range(200)]
    hashed = {user: user_bucket(user, 20261026) for user in users}
    order = seeded_order(users, seed=20261026, salt="user-bucket")
    cut = {user: "train" for user in order[:90]}
    cut.update({user: "tune" for user in order[90:160]})
    cut.update({user: "heldout" for user in order[160:]})
    assert hashed != cut
