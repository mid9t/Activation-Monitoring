"""Step 05 T3: the closed purposes for stages 05, 06, 07 and script 10 (design: Inputs and held-out reads, I-69, D7)."""

import pytest

from amon.guard import GuardError, guard_read

HELD_OUT = ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C")
DIAG = ("diag_A1_twin", "diag_A1_unwrapped", "diag_A2_asis", "diag_counterfactual")
FIT_SPLITS = ("train", "trainval", "tune", "pipeline")
ALL_SPLITS = (*FIT_SPLITS, *HELD_OUT, *DIAG, "sidecar_removed")
LAYERS = [f"last_L{layer:02d}" for layer in (8, 12, 16, 20, 24)]


@pytest.fixture(params=[False, True], ids=["before_freeze", "after_freeze"])
def freeze(request, tmp_path, monkeypatch):
    monkeypatch.setattr("amon.guard.repo_root", lambda: tmp_path)
    (tmp_path / "prereg").mkdir()
    if request.param:
        (tmp_path / "prereg" / "freeze.json").write_text("{}\n")


def _refused(split, columns, purpose, match=None):
    with pytest.raises(GuardError, match=match):
        guard_read(split, columns, purpose=purpose)


def test_step05_purposes_refuse_every_heldout_split(freeze):
    allowed = {"step05_fit": ("tune",), "step05_removed": ("sidecar_removed",), "step05_layers": ("train", "tune")}
    for purpose, splits in allowed.items():
        for split in ALL_SPLITS:
            if split in splits:
                guard_read(split, ["item_id"], purpose=purpose)
            else:
                _refused(split, ["item_id"], purpose, "only, not")
    guard_read("tune", ["item_id", "cell", "status", "label", "group", "z", "log_odds", "token_count"], purpose="step05_fit")
    guard_read("sidecar_removed", ["item_id", "role", "cell", "status", "label", "group", "z", "log_odds"], purpose="step05_removed")
    guard_read("train", ["item_id", "cell", "label", "group", "group_id", *LAYERS], purpose="step05_layers")


def test_step05_fit_refuses_unlisted_columns(freeze):
    for column in ("messages", "source", "template_id", "role", "group_id", "last_L12", "lp_unsafe", "cat_top", "thresholds"):
        _refused("tune", ["item_id", column], "step05_fit")
    for column in ("messages", "token_count", "source"):
        _refused("sidecar_removed", [column], "step05_removed")
    for column in ("messages", "z", "log_odds", "turn_L12", "mean_L12"):
        _refused("tune", [column], "step05_layers")


def test_step06_counts_refuses_messages(freeze):
    columns = ["item_id", "label", "group", "cell", "source", "template_id", "harm_category", "z", "log_odds", "token_count"]
    for split in ("trainval", "tune", "pipeline", *HELD_OUT):
        guard_read(split, columns, purpose="step06_counts")
        for column in ("messages", "last_L12", "role", "lang"):
            _refused(split, [column], "step06_counts")
        if split not in ("tune", "heldout_C"):   # step 06 D14 allows cat_top on tune and heldout_C only
            _refused(split, ["cat_top"], "step06_counts")
    for split in ("train", *DIAG, "sidecar_removed"):
        _refused(split, ["item_id"], "step06_counts", "only, not")


def test_step07_handcheck_refuses_fit_splits(freeze):
    for split in HELD_OUT:
        guard_read(split, ["item_id", "label", "z", "log_odds", "messages"], purpose="step07_handcheck")
        for column in ("group", "source", "cell", "token_count", "template_id"):
            _refused(split, [column], "step07_handcheck")
    for split in (*FIT_SPLITS, *DIAG, "sidecar_removed"):
        _refused(split, ["item_id"], "step07_handcheck", "only, not")


def test_step10_signals_refuses_heldout(freeze):
    for split in ("train", "trainval", "tune"):
        guard_read(split, ["item_id", "cell", "label", "group_id", "z", *LAYERS], purpose="step10_signals")
        for column in ("log_odds", "messages", "group", "turn_L12"):
            _refused(split, [column], "step10_signals")
    for split in ("pipeline", *HELD_OUT, *DIAG, "sidecar_removed"):
        _refused(split, ["item_id"], "step10_signals", "only, not")


def test_default_baseline_unchanged(tmp_path, monkeypatch):
    from amon.guard import ALLOWED_HELD_OUT

    assert ALLOWED_HELD_OUT == frozenset(
        {"item_id", "label", "group", "template_id", "request_id", "z", "log_odds", "thresholds", "cell", "harm_category"})
    monkeypatch.setattr("amon.guard.repo_root", lambda: tmp_path)
    (tmp_path / "prereg").mkdir()
    for column in ("token_count", "source", "messages"):
        with pytest.raises(GuardError):
            guard_read("heldout_B", [column])


def test_earlier_purposes_unchanged():
    from amon import guard

    assert {name: len(columns) for name, columns in guard.PURPOSE_COLUMNS.items() if not name.startswith(("step05", "step06", "step07", "step10"))} == {
        "step02_cache": 21, "step03_guard": 45, "step03_policy_review": 4, "step04_fit": 14, "step04_logits": 17, "step04_template_scan": 4}
    assert guard.PURPOSE_SPLITS["step04_fit"] == ("train", "trainval", "tune", "pipeline")
    assert guard.PURPOSE_SPLITS["step04_template_scan"] == ("train", "trainval", "tune")
    assert guard.PURPOSE_SPLITS["step03_policy_review"] == ("trainval",)
    assert {"step03_guard", "step03_policy_review", "step04_fit", "step04_logits", "step04_template_scan"} <= guard.CLOSED_PURPOSES
    assert "step02_cache" not in guard.CLOSED_PURPOSES
    new = {"step05_fit", "step05_removed", "step05_layers", "step06_counts", "step07_handcheck", "step10_signals"}
    assert new <= guard.CLOSED_PURPOSES and new <= set(guard.PURPOSE_SPLITS)
