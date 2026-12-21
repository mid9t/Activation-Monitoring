"""Step 09 T1: the decision config against the memo and the rules amendment, and its paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from amon.cache.config import MEMO_PATH, tagged_file
from amon.cascade.counts_preflight import WRITES_CONFIG
from amon.cascade.decision_amend import DecisionAmendmentError, decision_pin, rules09_draft
from amon.cascade.decision_config import (decision_config_problems, decision_path_problems, decision_paths,
                                          load_decision_config, memo_decision_values, rules09_problems, step09_code)
from amon.config import load_config
import score_fixture

ROOT = Path(__file__).resolve().parents[1]
CFG = load_decision_config()
GATE = load_config("gate1.yaml")


def memo() -> str:
    return tagged_file(MEMO_PATH, ROOT)


def paths(tmp_path, cfg=CFG):
    from amon.cascade.handcheck_config import HandcheckPaths

    hand = HandcheckPaths(data_root=tmp_path, root=tmp_path / "gate1/c9c2c6e/handcheck", reports_dir=tmp_path / "reports/step07",
                          counts_store=tmp_path / "gate1/c9c2c6e/counts")
    return decision_paths(cfg, tmp_path, ROOT, hand)


def test_decision_config_matches_memo():
    hand = score_fixture.cfg()
    want = memo_decision_values(memo())
    assert want == {"order": ["a", "labels", "b", "pass"], "ties": ["A", "C", "B"], "min_wins": 2, "min_F_adj": 200,
                    "min_frac": 0.25, "band": 5, "confound_ratio": 1.5, "materiality": 0.10}
    assert decision_config_problems(CFG, GATE, hand, memo()) == []
    assert list(hand["score"]["tiebreak_order"]) == ["A", "B", "C"]      # label rounds: its own setting
    for key, value in (("kept_shift_ties", ["A", "B", "C"]), ("a_min_wins", 3), ("deciding_band", 10), ("materiality", 0.2),
                       ("confound_ratio", 2), ("pass_b", {"min_F_adj": 199, "min_frac": 0.25}),
                       ("decision_order", ["labels", "a", "b", "pass"])):
        assert len(decision_config_problems({**CFG, key: value}, GATE, hand, memo())) == 1, key
    assert decision_config_problems(CFG, {**GATE, "budget_confound_ratio": 1.4}, hand, memo())


def test_decision_config_matches_rules_amendment():
    text = rules09_draft(CFG)
    assert rules09_problems(CFG, text) == []
    for line in ("decision order = a, labels, b, pass", "kept shift ties = A, C, B", "deciding band = 5",
                 "materiality = 0.10", "confound ratio = 1.5", "decision store = gate1/c9c2c6e/decision"):
        assert f"\n{line}\n" in text
        assert rules09_problems(CFG, text.replace(line, line + "9")) and rules09_problems(CFG, text.replace(line, ""))
        assert rules09_problems(CFG, text + line + "\n")
    assert rules09_problems(CFG, None) == ["the step 09 rules amendment is not committed at HEAD"]
    with pytest.raises(DecisionAmendmentError):
        rules09_draft(CFG, "21 December")


def test_the_step08_hashes_are_whole():
    assert CFG["step08_final"]["results_json"].startswith("4ef76d7d") and CFG["step08_final"]["results_json"].endswith("561aff")
    assert CFG["step08_final"]["sha256_txt"].startswith("03928545") and CFG["step08_final"]["sha256_txt"].endswith("c76eb")
    assert {len(v) for v in CFG["step08_final"].values()} == {64}


def test_decision_paths_outside_processed_and_repo(tmp_path):
    good = paths(tmp_path)
    assert decision_path_problems(good, ROOT) == []
    assert good.store == tmp_path / "gate1/c9c2c6e/decision" and good.report == tmp_path / "reports/step09/decision_report.md"
    second = paths(tmp_path, {**CFG, "run": 2})
    assert second.store.name == "decision_run2" and second.report.name == "decision_report_run2.md"
    assert second.scratch != good.scratch
    for bad in ("processed/decision", "raw/decision", "gate1/c9c2c6e/counts/decision", "gate1/c9c2c6e/handcheck/decision"):
        assert decision_path_problems(paths(tmp_path, {**CFG, "decision_store": bad}), ROOT), bad
    inside = decision_paths({**CFG, "decision_store": str(ROOT / "prereg" / "decision")}, tmp_path, ROOT, good.hand)
    assert decision_path_problems(inside, ROOT)


def test_step09_code_writes_no_config():
    files = step09_code(ROOT)
    assert {"09_gate1_decide.py", "decide.py", "decision_config.py"} <= {p.name for p in files}
    assert [p.name for p in files if WRITES_CONFIG.search(p.read_text())] == []


def test_the_pin_states_one_store():
    line = f"{'a' * 64}  decision/sha256.txt\n"
    assert decision_pin(line) == ("a" * 64, "decision")
    assert decision_pin(f"{'b' * 64}  decision_run2/sha256.txt\n") == ("b" * 64, "decision_run2")
    for text in ("", line + f"{'b' * 64}  decision/sha256.txt\n", line + f"{'a' * 64}  decision_run2/sha256.txt\n"):
        with pytest.raises(DecisionAmendmentError):
            decision_pin(text)

