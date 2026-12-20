"""Step 08 T8: stage 06b's writer (D15). Every store is a synthetic sandbox store pinned by its own amendment."""

from __future__ import annotations

import csv
import importlib.util
import io
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from amon.cascade.counts_report import (CountsReportError, citation_problems, csv_table, flatten, item_rows_problems,
                                        render, write_counts_report)
from amon.cascade.counts_store import load_counts
from score_study import QUIET, study_with, unsealed

EXTRA = {"counts_A_parts.json": {"A1": {"F": 7, "R": 11, "rate": 0.25}, "A2": {"F": 3, "R": [1, 2, {"x": None}]}},
         "sensitivity_A_all.json": {"n": 1326, "note": "pipe | and\\back"}}
DISTINCT = {"A": (1000, 0, 1000), "B": (1200, 0, 1000), "C": (1100, 0, 900)}   # all pass; no two shifts alike
CONDITION = {"sets": {"heldout_A": {"probe_error": 0.12, "llm_error": 0.08, "difference_probe_minus_llm": 0.04,
                                    "whole_numbers": {"llm_lower": True}, "n": 900, "metric": "unweighted",
                                    "decides_scheme": "templates", "intervals": {"templates": {
                                        "difference_probe_minus_llm": [0.01, 0.07]}, "items": {
                                        "difference_probe_minus_llm": [0.02, 0.06]}}},
                      "heldout_B": {"probe_error": 0.05, "llm_error": 0.09, "difference_probe_minus_llm": -0.04,
                                    "whole_numbers": {"llm_lower": False}, "n": 400, "metric": "unweighted",
                                    "decides_scheme": "items", "intervals": {"items": {
                                        "difference_probe_minus_llm": [-0.07, -0.01]}}}},
             "verdict": {"wins": ["heldout_A"], "n_wins": 1, "min_wins": 2, "pass": True}, "pass": True}


def report_for(study):
    counts = load_counts(study.hand.counts_store, repo=study.repo)
    return counts, render(counts)


@pytest.fixture
def opened(tmp_path):
    return unsealed(tmp_path, counts=DISTINCT, extra_counts={**EXTRA, "condition_a.json": CONDITION})


def test_counts_report_refuses_while_sealed(tmp_path):
    study = study_with(tmp_path, QUIET, wrong=2)
    with pytest.raises(CountsReportError, match="^check seal_open failed$"):
        write_counts_report(repo=study.repo, cfg=study.cfg, paths=study.hand)
    assert not Path(study.cfg["score"]["counts_report"]).exists()


def test_every_counts_number_parses_back_to_its_file(opened):
    counts, text = report_for(opened)
    assert citation_problems(text, counts) == []
    assert "Source: `counts_A_parts.json`." in text and "| A2.R[2].x | null |" in text
    assert "| note | pipe \\| and\\\\back |" in text
    # Every leaf of every JSON file is in the report.
    for name in ("condition_a.json", "counts_A.json", "counts_B.json", "counts_C.json", *EXTRA):
        for key, cell in flatten(json.loads((opened.hand.counts_store / name).read_text())):
            assert f"| {key} | {cell} |" in text
    # A changed number, a number outside a table, or a table under the wrong file each fail.
    line = next(l for l in text.splitlines() if l.startswith("| budgets.5.F |"))
    assert citation_problems(text.replace(line, line.replace("| 1000 |", "| 1001 |"), 1), counts)
    assert citation_problems(text + "\nThe deferral is 5 percent.\n", counts) == ["a number sits outside a cited table"]
    assert citation_problems(text.replace("Source: `counts_B.json`.", "Source: `counts_C.json`."), counts) == [
        "a table cites no file"]
    assert citation_problems(text.replace("Source: `counts_B.json`.", "Source: `items/items_B.parquet`."), counts)


def test_counts_report_has_no_b_verdict_or_item_rows(opened):
    counts, text = report_for(opened)
    assert item_rows_problems(text, counts) == []
    assert "items/items_A.parquet" in text                     # by hash only
    assert not re.search(r"syn-[ABC]-", text)
    some_id = str(counts.items("B")["item_id"].iloc[0])
    assert item_rows_problems(text + f"\n| {some_id} | 1 |\n", counts) == ["an item id appears"]
    assert item_rows_problems(text + "\n(b) passes on A.\n", counts) == ["a (b) verdict is stated"]


def test_counts_report_is_written_once(opened):
    target = write_counts_report(repo=opened.repo, cfg=opened.cfg, paths=opened.hand, log=lambda line: None)
    before = target.read_bytes()
    counts, text = report_for(opened)
    assert before.decode() == text
    with pytest.raises(CountsReportError, match="^check fresh_report failed; see counts_report.md$"):
        write_counts_report(repo=opened.repo, cfg=opened.cfg, paths=opened.hand, log=lambda line: None)
    assert target.read_bytes() == before


def test_csv_tables_read_back(tmp_path):
    root = tmp_path / "store"
    (root / "categories").mkdir(parents=True)
    rows = [["stratum", "n", "share"], ["F", "12", "0.5"], ["U", "3", "a|b"]]
    with open(root / "categories" / "by_category.csv", "w", newline="") as handle:
        csv.writer(handle).writerows(rows)
    (root / "sha256.txt").write_text("ab" * 32 + "  categories/by_category.csv\n")
    counts = SimpleNamespace(root=root, amendment={"sha256": "cd" * 32, "commit": "1234567"})
    text = render(counts)
    assert "| F | 12 | 0.5 |" in text and "| U | 3 | a\\|b |" in text
    assert citation_problems(text, counts) == []
    assert csv_table(io.StringIO("").getvalue()) == ["| (empty) |", "| --- |"]


def test_script_06b_writes_through_the_writer(opened, monkeypatch):
    spec = importlib.util.spec_from_file_location("s06b", Path(__file__).resolve().parents[1] / "scripts" / "06b_counts_report.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import amon.cascade.handcheck_config as hc_config
    import amon.guard

    monkeypatch.setattr(module, "counts_unsealed", lambda: True)
    monkeypatch.setattr(amon.guard, "repo_root", lambda: opened.repo)
    monkeypatch.setattr(hc_config, "load_handcheck_config", lambda *a, **k: opened.cfg)
    import amon.cascade.counts_report as writer

    real = writer.write_counts_report
    monkeypatch.setattr(writer, "write_counts_report", lambda **kw: real(**kw, paths=opened.hand))
    assert module.main([]) == 0
    assert Path(opened.cfg["score"]["counts_report"]).is_file()


def test_summary_comes_first_and_reads_back(opened):
    counts, text = report_for(opened)
    lines = text.splitlines()
    first_json = lines.index("## `condition_a.json`")
    summary = lines[:first_json]
    assert "## Summary: condition (a) per set" in summary and "## Summary: shift C at both bands" in summary
    assert "| heldout_A | 0.12 | 0.08 | 0.04 | true | 900 | unweighted | templates | [0.01, 0.07] |" in summary
    assert "| heldout_B | 0.05 | 0.09 | -0.04 | false | 400 | unweighted | items | [-0.07, -0.01] |" in summary
    assert '| ["heldout_A"] | 1 | 2 | true |' in summary
    shift_a = summary[summary.index("## Summary: shift A at both bands"):]
    header = next(l for l in shift_a if l.startswith("| band"))
    assert header == ("| band | budgets.<band>.F | budgets.<band>.U | budgets.<band>.I | budgets.<band>.R | "
                      "budgets.<band>.F_over_R | budgets.<band>.deferral_items | budgets.<band>.deferral_tokens | "
                      "deff | m | gain | delta |")
    payload = json.loads((opened.hand.counts_store / "counts_A.json").read_text())
    five = payload["budgets"]["5"]
    assert any(l.startswith(f"| 5 | {five['F']} | {five['U']} | {five['I']} | {five['R']} |") for l in shift_a)
    assert any(l.startswith("| 10 |") for l in shift_a)
    assert citation_problems(text, counts) == []
    # A changed summary cell, or a summary table under the wrong file, fails the check.
    row = next(l for l in shift_a if l.startswith("| 5 |"))
    assert citation_problems(text.replace(row, row.replace(f"| {five['F']} |", "| 999 |", 1), 1), counts)
    swapped = text.replace("Summary source: `counts_A.json`, shift.", "Summary source: `counts_B.json`, shift.", 1)
    assert citation_problems(swapped, counts) == ["counts_B.json: the table does not read back to the file"]
    assert citation_problems(text.replace("Summary source: `condition_a.json`, sets.",
                                          "Summary source: `condition_a.json`, verdict.", 1), counts)


def test_summary_marks_a_missing_key():
    from amon.cascade.counts_report import summary_table

    lines = summary_table("shift", {"budgets": {"5": {"F": 1}}, "deff": 1.0})
    assert lines[2] == "| 5 | 1 | missing | missing | missing | missing | missing | missing | 1.0 | missing | missing | missing |"
