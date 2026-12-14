"""Held-out reads stay inside the baseline column set until the Freeze."""

import pytest

from amon.guard import GuardError, guard_read


def test_guard_read_blocks_non_baseline_heldout_columns(tmp_path, monkeypatch):
    monkeypatch.setattr("amon.guard.repo_root", lambda: tmp_path)
    (tmp_path / "prereg").mkdir()
    guard_read("train", ["density", "activation"])
    guard_read("heldout_A1", ["item_id", "label", "group", "template_id", "request_id", "z", "log_odds", "thresholds"])
    with pytest.raises(GuardError):
        guard_read("heldout_A1", ["z", "density"])
    with pytest.raises(GuardError):
        guard_read("heldout_B", ["activation_norm"])
    (tmp_path / "prereg" / "freeze.json").write_text("{}\n")
    guard_read("heldout_C", ["density"])


# --- step 04's closed purposes ------------------------------------------------------

FIT_SPLITS = ("train", "trainval", "tune", "pipeline")
OTHER_SPLITS = ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C", "diag_A1_twin", "diag_A1_unwrapped", "diag_A2_asis",
                "diag_counterfactual", "sidecar_removed")


@pytest.fixture(params=[False, True], ids=["before_freeze", "after_freeze"])
def freeze(request, tmp_path, monkeypatch):
    monkeypatch.setattr("amon.guard.repo_root", lambda: tmp_path)
    (tmp_path / "prereg").mkdir()
    if request.param:
        (tmp_path / "prereg" / "freeze.json").write_text("{}\n")


def test_step04_logits_refuses_label(freeze):
    for split in (*FIT_SPLITS, *OTHER_SPLITS):
        guard_read(split, ["item_id", "last_L16"], purpose="step04_logits")
        for column in ("label", "cell", "messages", "log_odds", "z"):
            with pytest.raises(GuardError):
                guard_read(split, ["item_id", column], purpose="step04_logits")
    guard_read("heldout_A2", ["turn_L16", "reading_row", "ids_row", "turn", "n_turns", "kind", "long_context"], purpose="step04_logits")


def test_step04_logits_refuses_error_group(freeze):
    for split in (*FIT_SPLITS, *OTHER_SPLITS):
        with pytest.raises(GuardError, match="group"):
            guard_read(split, ["group"], purpose="step04_logits")


def test_step04_fit_refuses_heldout_diag_and_sidecar(freeze):
    for split in FIT_SPLITS:
        guard_read(split, ["item_id", "label", "group", "group_id", "status", "token_count", "last_L08"], purpose="step04_fit")
        for column in ("messages", "log_odds", "mean_L16", "turn_L16"):
            with pytest.raises(GuardError):
                guard_read(split, [column], purpose="step04_fit")
    for split in OTHER_SPLITS:
        with pytest.raises(GuardError, match="only, not"):
            guard_read(split, ["item_id"], purpose="step04_fit")


def test_template_scan_refuses_heldout(freeze):
    for split in ("train", "trainval", "tune"):
        guard_read(split, ["item_id", "cell", "source", "messages"], purpose="step04_template_scan")
        with pytest.raises(GuardError):
            guard_read(split, ["label"], purpose="step04_template_scan")
    for split in ("pipeline", *OTHER_SPLITS):
        with pytest.raises(GuardError, match="only, not"):
            guard_read(split, ["item_id"], purpose="step04_template_scan")


def test_step03_purposes_unchanged(freeze):
    guard_read("heldout_C", ["item_id", "messages", "log_odds", "cat_lp_S14"], purpose="step03_guard")
    for column in ("label", "group", "z", "last_L16"):
        with pytest.raises(GuardError):
            guard_read("heldout_C", [column], purpose="step03_guard")
        with pytest.raises(GuardError):
            guard_read("diag_A1_twin", [column], purpose="step03_guard")
    guard_read("trainval", ["item_id", "label", "log_odds", "cat_top"], purpose="step03_policy_review")
    with pytest.raises(GuardError, match="step03_policy_review reads trainval only, not 'train'"):
        guard_read("train", ["item_id"], purpose="step03_policy_review")
    from amon.guard import ALLOWED_HELD_OUT, STEP02_CACHE_COLUMNS, STEP03_GUARD_COLUMNS

    assert (len(ALLOWED_HELD_OUT), len(STEP02_CACHE_COLUMNS), len(STEP03_GUARD_COLUMNS)) == (10, 21, 45)
