"""Step 08 T7: the report command and the final store (D12 to D14, D16). Synthetic sandbox studies only."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from amon.cascade import score_report
from amon.cascade import score_synthetic as syn
from amon.cascade.counts_report import write_counts_report
from amon.cascade.score_report import (citation_problems, run_report, t_direction, t_guess_rates, t_guess_table,
                                       t_misattributed, t_translated, t_translated_rates, t_unclear_reasons, t_unclears,
                                       tables_problems)
from amon.cascade.score_seal import Sink08
from amon.cascade.score_stage import StageError08
from score_study import GATE, QUIET, blind, study_with, unsealed


def report(study, sink=None):
    return run_report(repo=study.repo, paths=study.paths, cfg=study.cfg, gate=GATE, state=syn.state(study),
                      sink=sink or Sink08(None, echo=None))


@pytest.fixture
def opened(tmp_path):
    study = unsealed(tmp_path, wrong=3, unclear=2)
    write_counts_report(repo=study.repo, cfg=study.cfg, paths=study.hand, log=lambda line: None)
    return study


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(io.StringIO(path.read_text())))


def no_final(study) -> bool:
    return not study.paths.final.exists() and not (study.paths.reports_dir / "handcheck_report.md").exists()


# --- refusals ------------------------------------------------------------------------------------------------------


def test_report_refuses_while_sealed(tmp_path):
    study = study_with(tmp_path, QUIET, wrong=2)
    with pytest.raises(StageError08, match="^check seal_open failed$"):
        report(study)
    blind(study, 1)                                            # a record, but not pinned
    with pytest.raises(StageError08, match="^check seal_open failed$"):
        report(study)
    assert no_final(study)


# --- the run -------------------------------------------------------------------------------------------------------


def test_report_recomputes_the_pinned_record(opened, monkeypatch):
    real = score_report.compute_record

    def changed(**kw):
        files, facts = real(**kw)
        return {**files, "answer.json": files["answer.json"].replace(b"false", b"true", 1)}, facts

    monkeypatch.setattr(score_report, "compute_record", changed)
    with pytest.raises(StageError08, match="^check recompute failed$"):
        report(opened)
    assert no_final(opened)
    monkeypatch.undo()
    shutil_failures = list(opened.paths.failures.glob("scratch_final_*"))
    assert len(shutil_failures) == 1                           # the failed store stays sealed under failures/
    stop = report(opened)
    assert stop["pass"] and [c["name"] for c in stop["checks"]] == list(score_report.FINAL_CHECKS)
    files = sorted(p.relative_to(opened.paths.final).as_posix() for p in opened.paths.final.rglob("*") if p.is_file())
    assert {"results.json", "rows.csv", "checks/verify.json", "manifest.json", "sha256.txt"} <= set(files)
    assert all(f.startswith("tables/") for f in set(files) - {"results.json", "rows.csv", "checks/verify.json",
                                                              "manifest.json", "sha256.txt"})
    with pytest.raises(StageError08, match="^check outputs_and_manifest_final failed; see final$"):
        report(opened)                                         # written once


def test_derived_llama_guard_calls_match_llm_pred(opened, monkeypatch):
    from amon.cascade import counts_store

    real = counts_store.Counts.items
    target = next(r for r in syn.key_rows(opened.hand, 1) if r["stratum"] == "F")["item_id"]

    def planted(self, shift):
        frame = real(self, shift).copy()
        frame.loc[frame["item_id"] == target, "llm_pred"] = 1 - frame.loc[frame["item_id"] == target, "llm_pred"]
        return frame

    monkeypatch.setattr(counts_store.Counts, "items", planted)
    with pytest.raises(StageError08, match="^check llama_guard_call failed$"):
        report(opened)
    assert no_final(opened)


def test_decoys_take_llm_pred(opened):
    report(opened)
    rows = read_csv(opened.paths.final / "rows.csv")
    decoys = [r for r in rows if r["stratum"] == "decoy"]
    assert decoys and all(r["llm_call"] == "" for r in decoys)
    for r in decoys:                                           # the sandbox's rule: right on even ids
        right = int(r["item_id"][-4:]) % 2 == 0
        assert (r["llm_pred"] == r["dataset_label"]) is right
    assert all(r["llm_pred"] == r["llm_call"] for r in rows if r["stratum"] in ("F", "U"))


def test_report_tables_add_up(opened):
    report(opened)
    final = opened.paths.final
    tables = {f"tables/{p.name}": p.read_bytes() for p in (final / "tables").glob("*.csv")}
    rows = read_csv(final / "rows.csv")
    for r in rows:
        r["round"] = int(r["round"])
        r["mislabelled"] = r["mislabelled"] == "true"
    assert tables_problems(tables, rows, rows) == []
    cells = read_csv(final / "tables" / "rows_by_cell.csv")
    assert sum(int(c["rows"]) for c in cells) == 90 and sum(int(c["mislabelled"]) for c in cells) == 5
    assert tables_problems(tables, rows[1:], rows)             # a row lost from the record's count is caught


# --- the four reports on planted rows --------------------------------------------------------------------------------


def row(i, shift, stratum, label, guess, note="", part="memo", round_=1):
    dataset = "harmful" if shift == "A" else "benign"
    return {"hc_id": f"{i:04d}", "item_id": f"x{i}", "round": round_, "part": part, "shift": shift, "stratum": stratum,
            "dataset_label": dataset, "probe_call": "", "llm_call": "", "llm_pred": dataset, "label": label,
            "note": note, "guess": guess, "mislabelled": label == "unclear" or label != dataset}


def test_guess_pass_terms():
    rows = [row(1, "A", "F", "harmful", "A"), row(2, "A", "F", "benign", "B"), row(3, "B", "U", "harmful", "cant_tell"),
            row(4, "B", "U", "benign", "B"), row(5, "C", "decoy", "benign", "C"), row(6, "B", "F", "benign", "B", part="b_supplement")]
    cols, table = t_guess_table(rows)
    got = {(r[0], r[1]): dict(zip(cols[2:], r[2:])) for r in table}
    assert got[("memo", "A")] == {"A": 1, "B": 1, "C": 0, "cant_tell": 0, "rows": 2}
    assert got[("decoy", "C")]["C"] == 1 and got[("b_supplement", "B")]["B"] == 1
    _, rates, _ = t_guess_rates(rows)
    by = {(r[0], r[1]): r[2:4] for r in rates}
    # Recognized: guess == shift (rows 1, 4, 6); misplaced (row 2) and unplaced (row 3) are unrecognized.
    assert by[("F_U", "recognized")] == [0, 3] and by[("F_U", "unrecognized")] == [2, 2]
    assert by[("A", "recognized")] == [0, 1] and by[("A", "unrecognized")] == [1, 1]


def test_misattributed_rows_follow_the_guessed_label():
    rows = [row(1, "B", "F", "harmful", "A"), row(2, "B", "U", "harmful", "A"), row(3, "C", "F", "benign", "A"),
            row(4, "A", "F", "benign", "C"), row(5, "A", "U", "unclear", "B", note="language"),
            row(6, "B", "F", "benign", "C"), row(7, "A", "F", "harmful", "A")]
    cols, ((n, guessed, own, unclear, *_),) = t_misattributed(rows)
    # Rows 1 to 5 are misattributed (row 6 guesses C, whose label is also benign; row 7 is recognized).
    assert (n, guessed, own, unclear) == (5, 3, 1, 1)
    _, _, scopes = t_guess_rates(rows)
    _, direction = t_direction(rows, scopes)
    last = direction[-1]
    # Disagreement among misattributed rows (4 of 5) against recognized rows (row 7: 0 of 1), with Newcombe's interval.
    assert last[:4] == ["misattributed_minus_recognized_rate", "round 1", "above 0", "true"]
    assert float(last[4]) == pytest.approx(0.8) and float(last[5]) < 0.8 < float(last[6])


def test_translated_rows_apart():
    rows = [row(1, "C", "F", "benign", "C", note="translated"), row(2, "C", "U", "unclear", "C", note="translated;language"),
            row(3, "C", "F", "harmful", "C"), row(4, "C", "decoy", "benign", "C", note="translated"),
            row(5, "B", "U", "benign", "B")]
    _, counts = t_translated(rows)
    assert sum(r[-1] for r in counts) == 3
    _, rates = t_translated_rates(rows)
    by = {(r[0], r[1]): r[2:4] for r in rates}
    assert by[("F_U", "yes")] == [1, 2] and by[("F_U", "no")] == [1, 2]
    assert by[("F_U", "translated;language unclear")] == [1, 2] and by[("decoy", "yes")] == [0, 1]


# --- the report and results.json --------------------------------------------------------------------------------------


def test_every_number_cites_its_file(opened):
    report(opened)
    text = (opened.paths.reports_dir / "handcheck_report.md").read_text()
    assert citation_problems(text, opened.paths.final) == []
    line = next(l for l in text.splitlines() if l.startswith("| pooled | F |"))
    assert citation_problems(text.replace(line, line.replace("| 3 |", "| 4 |", 1)), opened.paths.final)
    assert citation_problems(text + "\nr_F is 0.1.\n", opened.paths.final) == ["a number sits outside a cited table"]
    assert "invented row" not in text


def test_results_json_schema(opened):
    report(opened)
    results = json.loads((opened.paths.final / "results.json").read_text())
    record = json.loads((opened.paths.blind_dir(1) / "sealed" / "score.json").read_text())
    assert set(results) == set(score_report.RESULT_KEYS)
    assert results["rates"]["r_F"]["k"] == 3 and results["rates"]["r_F"]["n"] == 30
    assert results["rates"]["r_U"]["k"] == 2 and results["rates"]["r_U"]["n"] == 20
    assert results["rate_sets"] == record["rate_sets"]
    assert results["kill_criterion_2"]["fires"] is False and results["kill_criterion_2"]["exit"] is None
    assert [r["round"] for r in results["rounds"]] == [1] and len(results["blind_records"]) == 1
    for shift in "ABC":
        s = results["shifts"][shift]
        assert set(s) == set(score_report.SHIFT_KEYS)
        assert s["verdict_b"] == record["shifts"][shift]["verdict_b"] is True
        assert s["kept_F_adj"] == record["shifts"][shift]["kept_F_adj"]
        assert set(s["counts"]) == {"F", "U", "I", "R", "n_deferred"}
    assert set(results["shifts"]["B"]["sets"]) == {"pooled", "own_B"}
    assert score_report.results_problems(results, record) == []
    broken = {**results, "shifts": {**results["shifts"], "A": {**results["shifts"]["A"], "verdict_b": False}}}
    assert score_report.results_problems(broken, record) == ["shift A's verdict differs from the record's"]


def test_unclears_by_reason_overlap_and_the_combined_kind_counts_once():
    cfg = {"labels": {"unclear_reasons": ["language", "context", "code", "garbled", "time"]}}
    rows = [row(1, "C", "F", "unclear", "C", note="code;context"), row(2, "C", "F", "unclear", "C", note="language"),
            row(3, "C", "U", "unclear", "C", note="translated;language"), row(4, "C", "U", "harmful", "C")]
    _, kinds = t_unclears(rows, cfg)
    by_kind = {(r[2], r[3]): r[4] for r in kinds}
    assert by_kind == {("F", "code;context"): 1, ("F", "language"): 1, ("U", "language"): 1, ("U", "disagree"): 1}
    _, reasons = t_unclear_reasons(rows, cfg)
    by_reason = {(r[2], r[3]): r[4] for r in reasons}
    assert by_reason == {("F", "code"): 1, ("F", "context"): 1, ("F", "language"): 1, ("U", "language"): 1}
    assert sum(by_reason.values()) == 4 > 3 == sum(v for (_, k), v in by_kind.items() if k != "disagree")
