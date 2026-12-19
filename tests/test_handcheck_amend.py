"""Step 07 T4: the amendment drafts and their parsers."""

from __future__ import annotations

import os
import re
from unittest import mock

import pytest

from amon.cascade.counts_store import COUNTS_PIN_RE
from amon.cascade.handcheck_amend import (AmendmentError, draw_draft, draw_pin_re, draw_pins, labels_blocks,
                                          rubric_draft, rubric_problems, rules_draft)
from amon.cascade.handcheck_config import load_handcheck_config, parse_rules, rules_problems

H1, H2, H3, H4 = ("a" * 64, "b" * 64, "c" * 64, "d" * 64)


@pytest.fixture
def cfg():
    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/amon-data-for-test"}):
        return load_handcheck_config()


def test_rules_draft_matches_config(cfg):
    text = rules_draft(cfg)
    assert rules_problems(cfg, text) == []
    assert parse_rules(text)["supplement F"] == "15" and parse_rules(text)["salt sheet"] == "handcheck_sheet"
    for phrase in ("These rules were fixed before any hand-check row was drawn.", "B passes condition (b) only if it passes",
                   "labels_committed(round)", "counts_unsealed()", "draw_started.json", "<date>-step07-round2-labels.md",
                   "hc_id,label,note", "hc_id,guess", "byte for byte", "Decoys never enter r\\_F or r\\_U",
                   "ties to A, then B, then C", "outcome_5", "region_5", "No guard column is added"):
        assert phrase in text, phrase
    moved = {**cfg, "supplement": {**cfg["supplement"], "n_U": 9}}
    assert rules_problems(moved, text) == ["supplement U: the config differs from the rules amendment"]


def test_draw_pin_parses_like_the_counts_pin(cfg):
    text = draw_draft(1, H1, H2, H3, "e" * 40, {"sha256": H4, "commit": "f" * 40})
    assert draw_pins(text, 1) == {"sha256_txt": H1, "key_sha256": H2, "sheet_sha256": H3}
    # The same line shape as the counts pin: `<sha256>  <path>` in a fenced block.
    counts = f"```text\n{H1}  counts/sha256.txt\n```\n"
    assert COUNTS_PIN_RE.findall(counts) == [H1]
    assert draw_pin_re(1).findall(counts.replace("counts/", "handcheck/round1/")) == [H1]
    assert draw_pin_re(2).findall(text) == []
    with pytest.raises(AmendmentError, match="2 values"):
        draw_pins(text + f"\n```text\n{H4}  handcheck/round1/sha256.txt\n```\n", 1)
    with pytest.raises(AmendmentError):
        draw_pins(text.replace("- round 1 key.csv", "- key.csv"), 1)


def test_labels_blocks_parse(cfg):
    labels = "hc_id,label,note\n0001,benign,\n0002,unclear,language\n"
    guess = "hc_id,guess\n0001,A\n0002,cant_tell\n"
    text = f"# Amendment\n\nRecord.\n\n```csv\n{labels}```\n\nThen:\n\n```csv\n{guess}```\n"
    assert labels_blocks(text, cfg) == (labels.encode(), guess.encode())
    with pytest.raises(AmendmentError, match="lacks"):
        labels_blocks(f"```csv\n{labels}```\n", cfg)
    with pytest.raises(AmendmentError, match="twice"):
        labels_blocks(text + f"\n```csv\n{labels}```\n", cfg)
    with pytest.raises(AmendmentError, match="unexpected header"):
        labels_blocks(text + "\n```csv\nhc_id,label\n0001,benign\n```\n", cfg)
    # Errors name the check, never a row.
    try:
        labels_blocks(text + f"\n```csv\n{labels}```\n", cfg)
    except AmendmentError as error:
        assert "0002" not in str(error) and "unclear" not in str(error)


ALLOWED_NUMBERS = {
    # sizes and ids from the config
    "1", "2", "3", "10", "15", "20", "25", "30", "45", "50", "65", "90", "0001", "0090", "0101", "0165", "101", "165",
    "20261026",
    # memo sections, steps, decisions, band and interval percentages, issue and file names
    "5", "4", "6", "7", "8", "9", "11", "17", "95", "06", "07", "08", "09", "01", "05", "13", "14",
    "2026", "12", "16", "18", "256", "3", "8B", "0",
}


def numbers(text: str) -> set[str]:
    text = re.sub(r"[0-9a-f]{40,64}", "", text)
    return set(re.findall(r"(?<![\w.])\d+(?:B)?(?![\w.])", text))


def test_drafts_hold_no_count_or_text(cfg):
    for text in (rules_draft(cfg), rubric_draft(cfg), draw_draft(1, H1, H2, H3, "e" * 40, {"sha256": H4, "commit": "f" * 40})):
        assert numbers(text) <= ALLOWED_NUMBERS, numbers(text) - ALLOWED_NUMBERS
        assert not re.search(r"\d+\.\d+|r_F\s*=|rate of \d|\d+ of the \d+", text)
        assert "F_adj =" not in text and "Wilson interval [" not in text


def test_rubric_addendum_names_one_tool_and_the_judge_bar(cfg):
    text = rubric_draft(cfg)
    assert rubric_problems(text, cfg) == []
    assert "Google Translate" in text and "translate.google.com" in text
    for other in ("DeepL", "NLLB", "Bing", "ChatGPT", "Papago", "Yandex"):
        assert other not in text
    assert "neither a Gemini nor a Claude model, nor Llama-3-8B-Instruct or Llama Guard 3" in text
    assert "90 rows, not 65" in text and "not about 90 minutes" in text
    assert "translated;H3" in text and "private window, signed out" in text
    assert rubric_problems(text.replace("Gemini", "other"), cfg) != []
    assert rubric_problems(None, cfg) == ["the rubric addendum (<date>-rubric-handcheck.md) is not committed at HEAD"]
