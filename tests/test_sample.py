"""seeded_order is the only draw, and it does not depend on input order."""

import pandas as pd

from amon.data.textutil import seeded_order, take_in_order, user_bucket


def test_seeded_order_ignores_input_order():
    ids = [f"id-{index:02d}" for index in range(20)]
    forward = seeded_order(ids, seed=20261026, salt="train/ordinary")
    backward = seeded_order(list(reversed(ids)), seed=20261026, salt="train/ordinary")
    shuffled = seeded_order(ids[7:] + ids[:7], seed=20261026, salt="train/ordinary")
    assert forward == backward == shuffled
    assert sorted(forward) == sorted(ids)
    assert seeded_order(ids, seed=20261026, salt="tune/ordinary") != forward
    frame = pd.DataFrame({"item_id": list(reversed(ids)), "payload": ids})
    taken = take_in_order(frame, 5, 20261026, "train/ordinary")
    assert taken["item_id"].tolist() == forward[:5]
    again = take_in_order(frame.sample(frac=1, random_state=3), 5, 20261026, "train/ordinary")
    assert again["item_id"].tolist() == taken["item_id"].tolist()


def test_user_bucket_is_not_a_seeded_cut():
    """The hash and a 45/35/20 cut of the same ids do not assign the same people."""
    users = [f"user-{index:05d}" for index in range(200)]
    hashed = {user: user_bucket(user, 20261026) for user in users}
    order = seeded_order(users, seed=20261026, salt="user-bucket")
    cut = {user: "train" for user in order[:90]}
    cut.update({user: "tune" for user in order[90:160]})
    cut.update({user: "heldout" for user in order[160:]})
    assert hashed != cut
