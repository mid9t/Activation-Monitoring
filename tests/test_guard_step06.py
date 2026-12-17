"""Step 06 T2: the guard columns for stages 06 and 07, each allowed only on the splits that need it (D14)."""

import pytest

from amon import guard
from amon.guard import GuardError, guard_read

HELD_OUT = ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C")
DIAG = ("diag_A1_twin", "diag_A1_unwrapped", "diag_A2_asis", "diag_counterfactual")
STEP06_SPLITS = ("trainval", "tune", "pipeline", *HELD_OUT)
BASE06 = ["item_id", "label", "group", "cell", "source", "template_id", "harm_category", "z", "log_odds", "token_count"]
ADDED06 = {
    "in_gate_pool": ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C"),
    "is_multiturn": ("heldout_A1", "heldout_A2"),
    "request_id": ("heldout_A1",),
    "group_id": ("tune",),
    "user_id": ("heldout_C",),
    "lg_group": ("heldout_C",),
    "language": ("heldout_C",),
    "cat_top": ("tune", "heldout_C"),
    "cat_mass14": ("tune", "heldout_C"),
}


@pytest.fixture(params=[False, True], ids=["before_freeze", "after_freeze"])
def freeze(request, tmp_path, monkeypatch):
    monkeypatch.setattr("amon.guard.repo_root", lambda: tmp_path)
    (tmp_path / "prereg").mkdir()
    if request.param:
        (tmp_path / "prereg" / "freeze.json").write_text("{}\n")


def _refused(split, columns, purpose, match=None):
    with pytest.raises(GuardError, match=match):
        guard_read(split, columns, purpose=purpose)


def test_added_columns_only_on_their_splits(freeze):
    assert guard.PURPOSE_SPLIT_COLUMNS["step06_counts"] == ADDED06
    assert len(ADDED06) == 9
    for column, splits in ADDED06.items():
        assert column not in guard.STEP06_COUNTS_COLUMNS
        for split in STEP06_SPLITS:
            if split in splits:
                guard_read(split, ["item_id", column], purpose="step06_counts")
            else:
                _refused(split, ["item_id", column], "step06_counts", "cannot read")
        for split in ("train", *DIAG, "sidecar_removed"):
            _refused(split, ["item_id", column], "step06_counts", "only, not")
    # Every split's full list at once.
    for split in STEP06_SPLITS:
        guard_read(split, [*BASE06, *(c for c, s in ADDED06.items() if split in s)], purpose="step06_counts")


def test_user_id_refused_outside_heldout_c(freeze):
    for split in ("trainval", "tune", "pipeline", "heldout_A1", "heldout_A2", "heldout_B"):
        _refused(split, ["user_id"], "step06_counts")
    for purpose in ("step07_handcheck", "step05_fit", "step10_signals"):
        _refused("heldout_C", ["user_id"], purpose)
    guard_read("heldout_C", ["item_id", "user_id"], purpose="step06_counts")


def test_group_id_refused_on_heldout(freeze):
    for split in (*HELD_OUT, "trainval", "pipeline"):
        _refused(split, ["group_id"], "step06_counts")
    for split in HELD_OUT:
        _refused(split, ["group_id"], "step07_handcheck")
    guard_read("tune", ["item_id", "group_id"], purpose="step06_counts")


def test_step06_counts_still_refuses_messages(freeze):
    for split in STEP06_SPLITS:
        guard_read(split, BASE06, purpose="step06_counts")
        for column in ("messages", "last_L12", "role", "lang", "lp_unsafe", "ensemble", "density"):
            _refused(split, [column], "step06_counts")
    for split in ("train", *DIAG, "sidecar_removed"):
        _refused(split, ["item_id"], "step06_counts", "only, not")


def test_step07_gains_in_gate_pool_only(freeze):
    assert guard.PURPOSE_SPLIT_COLUMNS["step07_handcheck"] == {"in_gate_pool": ("heldout_A1", "heldout_A2")}
    assert guard.STEP07_HANDCHECK_COLUMNS == frozenset({"item_id", "label", "z", "log_odds", "messages"})
    for split in ("heldout_A1", "heldout_A2"):
        guard_read(split, ["item_id", "label", "z", "log_odds", "messages", "in_gate_pool"], purpose="step07_handcheck")
    for split in ("heldout_B", "heldout_C"):
        _refused(split, ["in_gate_pool"], "step07_handcheck")
    for split in HELD_OUT:
        for column in ("is_multiturn", "request_id", "user_id", "group_id", "lg_group", "cat_top", "group", "source"):
            _refused(split, [column], "step07_handcheck")


def test_default_baseline_unchanged(tmp_path, monkeypatch):
    assert guard.ALLOWED_HELD_OUT == frozenset(
        {"item_id", "label", "group", "template_id", "request_id", "z", "log_odds", "thresholds", "cell", "harm_category"})
    monkeypatch.setattr("amon.guard.repo_root", lambda: tmp_path)
    (tmp_path / "prereg").mkdir()
    for column in ("in_gate_pool", "user_id", "lg_group", "cat_top", "messages"):
        with pytest.raises(GuardError):
            guard_read("heldout_C", [column])


def test_earlier_purposes_unchanged():
    assert {name: len(columns) for name, columns in guard.PURPOSE_COLUMNS.items()} == {
        "step02_cache": 21, "step03_guard": 45, "step03_policy_review": 4, "step04_fit": 14, "step04_logits": 17,
        "step04_template_scan": 4, "step05_fit": 8, "step05_removed": 8, "step05_layers": 10, "step06_counts": 10,
        "step07_handcheck": 5, "step10_signals": 10}
    assert set(guard.PURPOSE_SPLIT_COLUMNS) == {"step06_counts", "step07_handcheck"}
    assert guard.PURPOSE_SPLITS["step06_counts"] == STEP06_SPLITS
    assert guard.PURPOSE_SPLITS["step07_handcheck"] == HELD_OUT
    for purpose in ("step05_fit", "step05_removed", "step05_layers", "step10_signals"):
        assert purpose in guard.CLOSED_PURPOSES
