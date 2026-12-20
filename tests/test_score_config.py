"""Step 08 T1: the score section of configs/handcheck.yaml against the memo and the step 08 rules amendment, its roots,
and the rules draft. Synthetic only: no file under $AMON_DATA is opened."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from amon.cache.config import MEMO_PATH, tagged_file
from amon.cascade.handcheck_config import load_handcheck_config
from amon.cascade.score_amend import RULES08_MUST, rules08_draft, rules08_text_problems
from amon.cascade.score_config import (memo_score_values, parse_rules08, round_spec, rules08_block, rules08_problems,
                                       score_config_problems, score_path_problems, score_paths)
from amon.config import load_config

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/tmp/amon-data-for-test")


def step08_code() -> list[Path]:
    """Every file of step 08's code: scripts 08 and 06b, src/amon/cascade/score_*.py and the counts report writer."""
    cascade = ROOT / "src" / "amon" / "cascade"
    return sorted([*(ROOT / "scripts").glob("08*.py"), *(ROOT / "scripts").glob("06b*.py"), *cascade.glob("score_*.py"),
                   *cascade.glob("counts_report*.py")])


@pytest.fixture
def cfg():
    with mock.patch.dict(os.environ, {"AMON_DATA": str(DATA)}):
        return load_handcheck_config()


def test_score_config_matches_memo(cfg):
    memo = tagged_file(MEMO_PATH, ROOT)
    gate = load_config("gate1.yaml")
    assert score_config_problems(cfg, gate, memo) == []
    want = memo_score_values(memo)
    assert (want["n_F"], want["n_U"], want["kill_over"]) == (30, 20, 15)
    assert (want["min_F_adj"], want["min_frac"], want["deciding_band"]) == (200, 0.25, 5)
    s = cfg["score"]
    assert (s["kill2_over"], s["pass_b"]["min_F_adj"], s["pass_b"]["min_frac"], s["deciding_band"]) == (15, 200, 0.25, 5)
    for moved, name in (({**s, "kill2_over": 16}, "kill2_over"), ({**s, "pass_b": {"min_F_adj": 199, "min_frac": 0.25}}, "min_F_adj"),
                        ({**s, "pass_b": {"min_F_adj": 200, "min_frac": 0.2}}, "min_frac"), ({**s, "deciding_band": 10}, "deciding_band"),
                        ({**s, "wilson_z": 1.959964}, "wilson_z"), ({**s, "tiebreak_order": ["A", "C", "B"]}, "tiebreak_order")):
        assert any(name in p for p in score_config_problems({**cfg, "score": moved}, gate, memo)), name
    bad_gate = {**gate, "pass_b": {"min_F_adj": 150, "min_frac": 0.25}}
    assert any("gate1.yaml pass_b" in p for p in score_config_problems(cfg, bad_gate, memo))


def test_score_config_matches_rules_amendment(cfg):
    assert [round_spec(cfg, n)["hc_first"] for n in (1, 2, 3, 4)] == [1, 101, 201, 301]
    assert [round_spec(cfg, n)["hc_last"] for n in (1, 2, 3, 4)] == [90, 165, 265, 365]
    assert [round_spec(cfg, n)["salt"] for n in (2, 3, 4)] == [f"handcheck_sheet_round{n}" for n in (2, 3, 4)]
    assert [cfg["amendments"]["draw"][n] for n in (3, 4)] == ["step07-round3-draw", "step07-round4-draw"]
    block = rules08_block(cfg)
    assert block == ("```text\nkill criterion 2 = more than 15\nkill criterion 2 rows = round 1 memo F and U\nwilson z = 1.96\n"
                     "pass b F_adj = 200\npass b ratio = 0.25\ndeciding band = 5\ntie-break order = A, B, C\n"
                     "round 3 first hc_id = 0201\nround 3 last hc_id = 0265\nround 4 first hc_id = 0301\n"
                     "round 4 last hc_id = 0365\nsalt sheet round 3 = handcheck_sheet_round3\n"
                     "salt sheet round 4 = handcheck_sheet_round4\n```\n")
    assert rules08_problems(cfg, block) == []
    assert parse_rules08(block)["kill criterion 2"] == "more than 15"
    assert rules08_problems(cfg, block.replace("pass b ratio = 0.25", "pass b ratio = 0.2")) == [
        "pass b ratio: the config differs from the step 08 rules amendment"]
    assert rules08_problems(cfg, block + "wilson z = 1.96\n") != []          # stated twice
    assert rules08_problems(cfg, None) == ["the step 08 rules amendment is not committed at HEAD"]
    draft = rules08_draft(cfg)
    assert rules08_problems(cfg, draft) == [] and rules08_text_problems(draft) == []
    assert all(phrase in draft for phrase in RULES08_MUST)
    # Once Ryu commits the step 08 rules amendment, the config must match it.
    listed = subprocess.run(["git", "ls-tree", "-r", "--name-only", "HEAD", "--", "prereg/amendments"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.split()
    rules = [p for p in listed if re.fullmatch(r"prereg/amendments/\d{4}-\d{2}-\d{2}-step08\.md", p)]
    if rules:
        text = subprocess.run(["git", "show", f"HEAD:{rules[0]}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        assert rules08_problems(cfg, text) == [] and rules08_text_problems(text) == []


def test_score_paths_outside_processed_and_repo(cfg):
    paths = score_paths(cfg, DATA, ROOT)
    assert score_path_problems(paths, ROOT) == []
    for path in (*paths.outputs(), paths.blind_dir(1), paths.scratch(1), paths.final, paths.marker(1), paths.failures):
        assert not path.resolve().is_relative_to((DATA / "processed").resolve())
        assert not path.resolve().is_relative_to(ROOT.resolve())
    assert paths.root == DATA / "gate1" / "c9c2c6e" / "handcheck" / "score"
    assert paths.blind_dir(1) == paths.root / "blind1" and paths.final == paths.root / "final"
    assert paths.reports_dir == DATA / "reports" / "step08"
    assert paths.marker(2) == paths.reports_dir / "blind_started_2.json"
    assert paths.counts_report == DATA / "reports" / "step06" / "counts_report.md"
    assert paths.failures == DATA / "gate1" / "c9c2c6e" / "handcheck" / "failures"
    # The score store is not a round: drawn_rounds never counts it.
    assert not re.match(r"^(scratch_)?round\d+$", paths.root.name) and not re.match(r"^scratch_round\d+$", paths.scratch(1).name)
    for bad in (DATA / "processed" / "score", ROOT / "out", DATA / "raw" / "x"):
        moved = score_paths({**cfg, "score": {**cfg["score"], "output_root": str(bad)}}, DATA, ROOT)
        assert score_path_problems(moved, ROOT)


def test_step08_code_writes_no_config():
    from amon.cascade.counts_preflight import WRITES_CONFIG

    code = step08_code()
    assert any(p.name == "score_config.py" for p in code)
    assert [p.name for p in code if WRITES_CONFIG.search(p.read_text())] == []
    for path in code:
        text = path.read_text()
        assert "configs/handcheck.yaml\").write" not in text and "fill_tbd" not in text


def numbers(text: str) -> set[str]:
    text = re.sub(r"[0-9a-f]{40,64}", "", text)
    return set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", text))


# Rule numbers only: memo sections, step numbers, the labels 0 and 1, SHA-256, the sheet's sizes and ids, the bars, the band,
# the z and the dates' digits.
ALLOWED = {"0", "07", "08", "09", "18", "256", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "17", "20", "30", "50",
           "65", "90", "95", "200", "0.25", "1.96", "1.959964", "0101", "0165", "0201", "0265", "0301", "0365", "2026", "19"}


def test_rules_draft_holds_no_count(cfg):
    text = rules08_draft(cfg)
    assert numbers(text) <= ALLOWED, numbers(text) - ALLOWED
    assert not re.search(r"r\\?_F\s*=\s*\d|rate of \d|\d+ of the \d+ (rows|errors) (are|were) mislabelled|(?<!pass b )F_adj = \d", text)
    assert "Wilson interval [" not in text and "item_id," not in text
    assert "YYYY-MM-DD" in text and "prereg/" not in text.split("\n", 1)[0]
    dated = rules08_draft(cfg, "2026-12-20")
    assert dated.startswith("# Amendment 2026-12-20: step 08 rules") and dated.replace("2026-12-20", "YYYY-MM-DD", 1) == text
    assert numbers(dated) <= ALLOWED and rules08_text_problems(dated) == [] and rules08_problems(cfg, dated) == []
    with pytest.raises(Exception):
        rules08_draft(cfg, "20 December")
    # Ryu's STOP X rulings on the guess pass and the unclears are written into section 11.
    section = text[text.index("## 11."):text.index("## 12.")]
    for phrase in ("decoys included", "counted once, under the combined reason", "marked as overlapping",
                   "Newcombe's hybrid score interval", "misattributed minus recognized"):
        assert phrase in section
