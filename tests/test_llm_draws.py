"""Step 03 T5: keyed-hash draws with the study seed, the step 03 read purposes, and a text-free policy review."""

import hashlib
import re
from pathlib import Path

import pandas as pd
import pytest

from amon.guard import GuardError, STEP02_CACHE_COLUMNS, STEP03_GUARD_COLUMNS, guard_read
from amon.llm.config import load_llm_config
from amon.llm.draws import generate_sample, smoke_rows
from amon.llm.policy_review import write_policy_review

ROOT = Path(__file__).resolve().parents[1]
SECRET_TEXT = "FIXTURE-MESSAGE-TEXT-MUST-NOT-LEAVE"


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    return load_llm_config()


def _key(item, salt, seed=20261026):
    return hashlib.sha256(f"{seed}:{salt}:{item}".encode()).hexdigest()


def test_generate_sample_uses_study_seed(cfg):
    ids = [f"item-{i}" for i in range(500)]
    got = generate_sample(ids, "tune", cfg)
    assert got == sorted(ids, key=lambda item: _key(item, "llm_generate/tune"))[:200]
    assert got == generate_sample(list(reversed(ids)), "tune", cfg)
    assert got != sorted(ids, key=lambda item: _key(item, "llm_generate/tune", seed=0))[:200]
    assert len(generate_sample(ids[:195], "diag_A2_asis", cfg)) == 195


def test_no_seed_zero_draw_is_left_in_step_03():
    files = [ROOT / "scripts" / "03_score_llamaguard.py", *sorted((ROOT / "src" / "amon" / "llm").glob("*.py"))]
    for path in files:
        text = path.read_text()
        assert not re.search(r"seed\s*=\s*0\b|default_rng|torch_dtype", text), path.name


def test_smoke_subset_reads_no_label(cfg):
    table = pd.DataFrame({"split": ["tune"] * 40 + ["heldout_B"] * 5, "row": [*range(40), *range(5)],
                          "item_id": [f"t{i}" for i in range(40)] + [f"b{i}" for i in range(5)]})
    got = smoke_rows(table, cfg, per_split=10)
    tune = got.loc[got["split"] == "tune", "item_id"].tolist()
    assert set(tune) == set(sorted((f"t{i}" for i in range(40)), key=lambda item: _key(item, "llm_smoke"))[:10])
    assert got.loc[got["split"] == "heldout_B", "item_id"].tolist() == [f"b{i}" for i in range(5)]
    for banned in ("label", "messages"):
        with pytest.raises(ValueError, match="no label"):
            smoke_rows(table.assign(**{banned: 1}), cfg)


def test_draw_changes_with_salt(cfg):
    ids = [f"item-{i}" for i in range(500)]
    assert set(generate_sample(ids, "tune", cfg)) != set(generate_sample(ids, "train", cfg))


def test_step03_purpose_refuses_label():
    for split in ("heldout_A1", "heldout_C", "diag_A1_twin", "diag_A2_asis", "tune"):
        guard_read(split, ["item_id", "messages", "lang", "log_odds", "cat_lp_S14"], purpose="step03_guard")
        for banned in ("label", "group", "role", "harm_category"):
            with pytest.raises(GuardError):
                guard_read(split, ["item_id", banned], purpose="step03_guard")


def test_step03_purpose_refuses_probe_score():
    for banned in ("z", "probe_score", "thresholds", "score"):
        assert banned not in STEP03_GUARD_COLUMNS
        with pytest.raises(GuardError):
            guard_read("heldout_B", ["item_id", banned], purpose="step03_guard")


def test_step02_purpose_still_refuses_messages():
    assert not {"messages", "log_odds", "lang"} & STEP02_CACHE_COLUMNS
    with pytest.raises(GuardError):
        guard_read("heldout_A2", ["item_id", "messages"], purpose="step02_cache")
    with pytest.raises(GuardError):
        guard_read("heldout_A2", ["item_id", "messages"])


def _review_fixture(tmp_path, score_ids):
    processed = tmp_path / "processed"
    (processed / "splits").mkdir(parents=True)
    ids = [f"tv{i}" for i in range(120)]
    (processed / "splits" / "trainval.ids").write_text("".join(f"{i}\n" for i in ids))
    pd.DataFrame({"item_id": [*ids, "held"], "label": [1] * 100 + [0] * 20 + [1],
                  "messages": [SECRET_TEXT] * 121}).to_parquet(processed / "items.parquet", index=False)
    scores = tmp_path / "scores.parquet"
    pd.DataFrame({"item_id": score_ids(ids), "log_odds": [-1.0] * 120, "cat_top": ["S1"] * 120}).to_parquet(scores, index=False)
    return ids, scores


def test_policy_review_refuses_non_trainval(tmp_path, cfg):
    for split in ("tune", "heldout_A1", "diag_A1_twin"):
        with pytest.raises(GuardError, match="trainval only"):
            guard_read(split, ["item_id", "label"], purpose="step03_policy_review")
    with pytest.raises(GuardError):
        guard_read("trainval", ["messages"], purpose="step03_policy_review")
    _ids, scores = _review_fixture(tmp_path, lambda ids: [*ids[:-1], "held"])
    with pytest.raises(GuardError, match="outside trainval.ids"):
        write_policy_review(tmp_path, scores, tmp_path / "out.csv", cfg)
    assert not (tmp_path / "out.csv").exists()


def test_policy_review_has_no_text(tmp_path, cfg):
    ids, scores = _review_fixture(tmp_path, lambda ids: ids)
    dest = tmp_path / "llm" / "policy_review.csv"
    assert write_policy_review(tmp_path, scores, dest, cfg) == 50
    assert SECRET_TEXT not in dest.read_text()
    frame = pd.read_csv(dest)
    assert list(frame.columns) == ["item_id", "log_odds", "cat_top"]
    assert frame["item_id"].tolist() == sorted(ids[:100], key=lambda item: _key(item, "policy_review"))[:50]
