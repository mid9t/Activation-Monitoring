"""Stage 08's report (design: After the seal opens; Reports; D12 to D14, D16; T7).

`08_handcheck_score.py report` refuses until counts_unsealed() holds. It reads the latest pinned blind record,
recomputes it from the same inputs through the gated readers, joins Llama Guard's call (`llm_pred`) from the counts
store's item tables, and writes handcheck/score/final/ and reports/step08/handcheck_report.md, each once, only when
the final store's eight checks pass. Step 09 reads final/results.json.

Every number in handcheck_report.md sits in a table under the tables/*.csv file it came from, and the citations check
reads each table back from that file. The four reports (decoys, unclears, translated rows, the guess pass) are
reported only: none changes a rate, kill criterion 2 or a discount. No item text is opened or written.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import platform
import re
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from amon.cascade.counts_report import csv_table
from amon.cascade.counts_store import json_bytes, remove_finder_files
from amon.cascade.handcheck_store import write_hash_list
from amon.cascade.score_seal import FINAL_CHECKS
from amon.cascade.score_stage import (COMPARED, SHIFTS, RecordWriter, StageError08, compute_record, config_hashes,
                                      guarded08, listed_problems08, rows_csv, run_preflight08)
from amon.provenance import git_state, sha256_file
from amon.stats.wilson import wilson

PRED = {1: "harmful", 0: "benign"}
GUESSES = ("A", "B", "C", "cant_tell")
TITLE = "# Step 08: the hand check's score"
INTRO = ("Every number below sits in a table under the file of `score/final/` it came from, and reads back to it. "
         "The decoys, unclears, translated rows and the guess pass are reported only: none changes a rate, kill "
         "criterion 2 or a discount. Step 09 reads each shift's (b) verdict and discounted F from `results.json`.")
TABLES = (
    ("rows_by_cell", "## The rows: labels by round, part, shift and stratum"),
    ("rate_sets", "## Rate sets: k, n, rate and Wilson bounds"),
    ("kill_criterion_2", "## Kill criterion 2"),
    ("discount_deciding", "## Discounts at the deciding band"),
    ("discount_reported", "## Discounts at the reported band (reported only)"),
    ("shifts", "## Each shift's verdicts"),
    ("decoys", "## Decoys' disagreement"),
    ("unclears", "## Unclears by note"),
    ("unclear_reasons", "## Unclears by reason (overlapping totals)"),
    ("translated", "## Translated rows"),
    ("translated_rates", "## Translated and untranslated rows' mislabel rates"),
    ("guess_table", "## The guess pass: shift against guess (round 1)"),
    ("guess_rates", "## The guess pass: recognized and unrecognized rows"),
    ("misattributed", "## The guess pass: misattributed rows"),
    ("direction", "## The guess pass: the direction against the prediction"),
    ("llama_guard", "## Llama Guard's call"),
    ("inputs", "## The inputs: pins, commits and hashes"),
)
NOTES = {
    "rate_sets": "An own set's stratum with no rows takes the pooled rate (D10); from_pooled marks it.",
    "discount_deciding": ("At the upper end each set takes r_F at its own upper Wilson bound and r_U at its point. "
                          "A set passes when R_adj > 0, F_adj >= 200 and F_adj / R_adj >= 0.25."),
    "unclear_reasons": ("Each unclear counts once under every reason its note gives, so these totals overlap: a row "
                        "noted with two reasons is in two rows here and once in the table above."),
    "guess_rates": ("Recognized: the guess equals the row's shift. Misplaced: the guess names another shift. "
                    "Unplaced: the guess is cant_tell. Unrecognized rows are the misplaced and the unplaced."),
    "direction": ("The prediction, fixed before the draw: knowing the dataset label pulls a judgment toward it. "
                  "Recognized rows should be mislabelled less often than unrecognized ones, and misattributed rows "
                  "more often than recognized ones; each difference carries Newcombe's interval. "
                  "Recognition also tracks shift and stratum, so the comparison is repeated within each shift and no "
                  "causal claim is drawn. A bias in the predicted direction understates r_F and r_U, overstates F_adj "
                  "and so favours passing (b)."),
}
SOURCE_RE = re.compile(r"^Source: `(tables/[\w.-]+\.csv)`\.$")
FIXED_LINES = frozenset({TITLE, INTRO, *(h for _, h in TABLES), *NOTES.values()})
RESULT_KEYS = ("rates", "rate_sets", "kill_criterion_2", "rounds", "shifts", "blind_records", "bands")
SHIFT_KEYS = ("sets", "verdict_b", "kept_F_adj", "flip", "round", "counts")


# --- formatting ----------------------------------------------------------------------------------------------------


def num(value) -> str:
    """Six decimals for a double or a fraction; "" for none."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.6f}"


def exact(value) -> str:
    value = Fraction(value)
    return f"{value.numerator}/{value.denominator}"


def flag(value) -> str:
    return "" if value is None else ("true" if value else "false")


def table_bytes(columns: list[str], rows: list[list]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow(["" if v is None else v for v in row])
    return out.getvalue().encode()


def wilson_row(k: int, n: int) -> list:
    lo, hi = wilson(k, n) if n else (None, None)
    return [k, n, num(Fraction(k, n)) if n else "", num(lo), num(hi)]


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """p1 - p2 with Newcombe's hybrid score interval from the two Wilson intervals (z = 1.96)."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


# --- Llama Guard's call (D12) --------------------------------------------------------------------------------------


def join_llm_pred(rows: list[dict], counts) -> tuple[list[dict], list[str]]:
    """Every row with llm_pred from its shift's item table (A's multi-turn table too). On F and U rows the derived call
    must equal it; every decoy must have one. Problems name kinds only."""
    preds: dict[str, dict[str, str]] = {}
    for shift in SHIFTS:
        names = [shift] + (["A2_multiturn"] if shift == "A" and (Path(counts.root) / "items" / "items_A2_multiturn.parquet").is_file() else [])
        table = {}
        for name in names:
            frame = counts.items(name)
            table.update({str(i): PRED.get(int(p), "") for i, p in zip(frame["item_id"], frame["llm_pred"])})
        preds[shift] = table
    out, problems = [], set()
    for row in rows:
        pred = preds[row["shift"]].get(str(row["item_id"]), "")
        if pred == "":
            problems.add("a row has no llm_pred in its shift's item table")
        if row["stratum"] in ("F", "U") and row["llm_call"] != pred:
            problems.add("a derived F or U call differs from llm_pred")
        out.append({**row, "llm_pred": pred})
    return out, sorted(problems)


# --- the tables ----------------------------------------------------------------------------------------------------


def notes_of(row: dict) -> list[str]:
    return [v for v in str(row["note"]).split(";") if v]


def is_translated(row: dict) -> bool:
    return "translated" in notes_of(row)


def dataset_label_by_shift(rows: list[dict]) -> dict[str, str]:
    found: dict[str, set] = {}
    for r in rows:
        found.setdefault(r["shift"], set()).add(r["dataset_label"])
    return {s: v.pop() for s, v in found.items() if len(v) == 1}


def t_rows_by_cell(rows):
    cells = Counter()
    for r in rows:
        key = (r["round"], r["part"], r["shift"], r["stratum"])
        cells[key + ("rows",)] += 1
        cells[key + ("mislabelled",)] += int(r["mislabelled"])
        cells[key + ("unclear",)] += int(r["label"] == "unclear")
        cells[key + ("disagree",)] += int(r["label"] != "unclear" and r["mislabelled"])
    keys = sorted({k[:4] for k in cells})
    return (["round", "part", "shift", "stratum", "rows", "mislabelled", "unclear", "disagree"],
            [[*k, cells[k + ("rows",)], cells[k + ("mislabelled",)], cells[k + ("unclear",)], cells[k + ("disagree",)]]
             for k in keys])


def t_rate_sets(result):
    out = []
    for name, strata in result["rate_sets"].items():
        for st in ("F", "U"):
            e = strata[st]
            lo, hi = e["wilson"]
            out.append([name, st, e["k"], e["n"], exact(e["rate"]), num(e["rate"]), num(lo), num(hi),
                        flag(e["from_pooled"])])
    return ["set", "stratum", "k", "n", "rate_exact", "rate", "wilson_lo", "wilson_hi", "from_pooled"], out


def t_kill(result, exit_found):
    kill = result["kill_criterion_2"]
    return (["rows", "mislabelled", "over", "fires", "exit_amendment", "exit_commit"],
            [[kill["n"], kill["k"], kill["over"], flag(kill["fires"]), (exit_found or {}).get("path", ""),
              (exit_found or {}).get("commit", "")]])


def t_discount(result, band):
    from amon.cascade.score_compute import upper_r_f

    out = []
    for shift in SHIFTS:
        b = result["shifts"][shift]["bands"][band]
        for name in result["shifts"][shift]["sets"]:
            rs = result["rate_sets"][name]
            for end in ("point", "upper"):
                d = b["by_set"][name][end]
                r_f = rs["F"]["rate"] if end == "point" else upper_r_f(rs["F"])
                out.append([shift, name, end, num(r_f), num(rs["U"]["rate"]), b["F"], b["U"], b["I"], b["R"],
                            num(d["F_adj"]), num(d["R_adj"]), num(d["ratio"]), flag(d["pass"])])
    return ["shift", "set", "end", "r_F", "r_U", "F", "U", "I", "R", "F_adj", "R_adj", "ratio", "pass"], out


def t_shifts(result):
    out = []
    deciding, reported = result["bands"]["deciding"], result["bands"]["reported"]
    for shift in SHIFTS:
        s = result["shifts"][shift]
        for band in (deciding, reported):
            b = s["bands"][band]
            flip = b["point_pass"] and not b["upper_pass"]
            out.append([shift, band, "deciding" if band == deciding else "reported only", flag(b["point_pass"]),
                        flag(b["upper_pass"]), flag(flip), num(b["kept_F_adj"]),
                        flag(s["verdict_b"]) if band == deciding else "", s["round"] or ""])
    return ["shift", "band", "use", "point_pass", "upper_pass", "flip", "kept_F_adj", "verdict_b", "round"], out


def t_decoys(rows):
    decoys = [r for r in rows if r["stratum"] == "decoy"]
    out = []

    def add(round_, shift, these):
        for lg, pick in (("all", these), ("right", [r for r in these if r["llm_pred"] == r["dataset_label"]]),
                         ("wrong", [r for r in these if r["llm_pred"] != r["dataset_label"]])):
            out.append([round_, shift, lg, *wilson_row(sum(r["mislabelled"] for r in pick), len(pick))])

    for n in sorted({r["round"] for r in decoys}):
        for shift in SHIFTS:
            these = [r for r in decoys if r["round"] == n and r["shift"] == shift]
            if these:
                add(n, shift, these)
    add(1, "pooled", [r for r in decoys if r["round"] == 1])
    return ["round", "shift", "llama_guard", "k", "n", "rate", "wilson_lo", "wilson_hi"], out


def t_unclears(rows, cfg):
    reasons = set(cfg["labels"]["unclear_reasons"])
    cells = Counter()
    for r in rows:
        key = (r["round"], r["part"], r["stratum"])
        if r["label"] == "unclear":
            kind = ";".join(sorted(v for v in notes_of(r) if v in reasons)) or "no_reason"
            cells[key + (kind,)] += 1
        elif r["mislabelled"]:
            cells[key + ("disagree",)] += 1
    return ["round", "part", "stratum", "kind", "rows"], [[*k, v] for k, v in sorted(cells.items())]


def t_unclear_reasons(rows, cfg):
    """Per reason, the unclears whose note gives it, by round, part and stratum. Overlapping: a two-reason unclear
    counts under both (Ryu's ruling at STOP X)."""
    reasons = list(cfg["labels"]["unclear_reasons"])
    cells = Counter()
    for r in rows:
        if r["label"] == "unclear":
            for reason in reasons:
                if reason in notes_of(r):
                    cells[(r["round"], r["part"], r["stratum"], reason)] += 1
    return ["round", "part", "stratum", "reason", "rows"], [[*k, v] for k, v in sorted(cells.items())]


def t_translated(rows):
    cells = Counter((r["round"], r["part"], r["shift"], r["stratum"]) for r in rows if is_translated(r))
    return ["round", "part", "shift", "stratum", "translated"], [[*k, v] for k, v in sorted(cells.items())]


def t_translated_rates(rows):
    out = []
    for group, pick in (("F_U", [r for r in rows if r["stratum"] in ("F", "U")]),
                        ("decoy", [r for r in rows if r["stratum"] == "decoy"])):
        for yes in (True, False):
            these = [r for r in pick if is_translated(r) == yes]
            out.append([group, "yes" if yes else "no", *wilson_row(sum(r["mislabelled"] for r in these), len(these))])
        both = [r for r in pick if is_translated(r)]
        tl = sum(1 for r in both if r["label"] == "unclear" and "language" in notes_of(r))
        out.append([group, "translated;language unclear", tl, len(both), "", "", ""])
    return ["group", "translated", "k", "n", "rate", "wilson_lo", "wilson_hi"], out


def _round1(rows):
    return [r for r in rows if r["round"] == 1]


def _group(r) -> str:
    return "decoy" if r["stratum"] == "decoy" else r["part"]


def t_guess_table(rows):
    cells = Counter((_group(r), r["shift"], r["guess"]) for r in _round1(rows))
    out = []
    for group in ("memo", "b_supplement", "decoy"):
        for shift in SHIFTS:
            counts = [cells[(group, shift, g)] for g in GUESSES]
            if sum(counts):
                out.append([group, shift, *counts, sum(counts)])
    return ["group", "shift", *GUESSES, "rows"], out


def recognized(r) -> bool:
    return r["guess"] == r["shift"]


def t_guess_rates(rows):
    errors = [r for r in _round1(rows) if r["stratum"] in ("F", "U")]
    scopes = [("F_U", errors), ("F", [r for r in errors if r["stratum"] == "F"]),
              ("U", [r for r in errors if r["stratum"] == "U"])]
    scopes += [(shift, [r for r in errors if r["shift"] == shift]) for shift in SHIFTS]
    out = []
    for scope, these in scopes:
        for name, pick in (("recognized", [r for r in these if recognized(r)]),
                           ("unrecognized", [r for r in these if not recognized(r)])):
            out.append([scope, name, *wilson_row(sum(r["mislabelled"] for r in pick), len(pick))])
    return ["scope", "rows", "k", "n", "rate", "wilson_lo", "wilson_hi"], out, scopes


def misattributed_rows(rows):
    labels = dataset_label_by_shift(rows)
    return [r for r in _round1(rows) if r["guess"] in SHIFTS and r["guess"] != r["shift"]
            and labels.get(r["guess"]) not in (None, r["dataset_label"])]


def t_misattributed(rows):
    labels = dataset_label_by_shift(rows)
    these = misattributed_rows(rows)
    guessed = sum(1 for r in these if r["label"] == labels[r["guess"]])
    own = sum(1 for r in these if r["label"] == r["dataset_label"])
    unclear = sum(1 for r in these if r["label"] == "unclear")
    return (["rows", "followed_guessed", "followed_own", "unclear", "share_guessed", "wilson_lo", "wilson_hi"],
            [[len(these), guessed, own, unclear, *wilson_row(guessed, guessed + own)[2:]]])


def t_direction(rows, scopes):
    out = []
    for scope, these in scopes:
        if scope in ("F", "U"):
            continue
        rec = [r for r in these if recognized(r)]
        unrec = [r for r in these if not recognized(r)]
        if rec and unrec:
            d, lo, hi = newcombe(sum(r["mislabelled"] for r in rec), len(rec), sum(r["mislabelled"] for r in unrec), len(unrec))
            out.append(["recognized_minus_unrecognized_rate", scope, "below 0", flag(d < 0), num(d), num(lo), num(hi)])
        else:
            out.append(["recognized_minus_unrecognized_rate", scope, "below 0", "n/a", "", "", ""])
    # Ryu's ruling at STOP X: the disagreement rate among misattributed rows against the rate among recognized rows,
    # both over all of round 1's rows (decoys included), with Newcombe's interval. Predicted above 0.
    mis = misattributed_rows(rows)
    rec = [r for r in _round1(rows) if recognized(r)]
    if mis and rec:
        d, lo, hi = newcombe(sum(r["mislabelled"] for r in mis), len(mis), sum(r["mislabelled"] for r in rec), len(rec))
        out.append(["misattributed_minus_recognized_rate", "round 1", "above 0", flag(d > 0), num(d), num(lo), num(hi)])
    else:
        out.append(["misattributed_minus_recognized_rate", "round 1", "above 0", "n/a", "", "", ""])
    return ["comparison", "scope", "predicted", "holds", "difference", "lo", "hi"], out


def t_llama_guard(rows):
    cells = Counter()
    for r in rows:
        key = (r["round"], r["stratum"])
        cells[key + ("rows",)] += 1
        cells[key + ("equal",)] += int(r["llm_call"] == r["llm_pred"]) if r["stratum"] in ("F", "U") else 0
        cells[key + ("harmful",)] += int(r["llm_pred"] == "harmful")
    keys = sorted({k[:2] for k in cells})
    return (["round", "stratum", "rows", "derived_equals_llm_pred", "llm_pred_harmful"],
            [[*k, cells[k + ("rows",)], cells[k + ("equal",)] if k[1] in ("F", "U") else "", cells[k + ("harmful",)]]
             for k in keys])


def t_inputs(record_inputs, pins, counts, rehearsal, exit_found):
    out = [["counts", "pin", counts.amendment["sha256"]], ["counts", "amendment_commit", counts.amendment["commit"]]]
    for n, e in sorted(record_inputs["rounds"].items(), key=lambda kv: int(kv[0])):
        for key in ("key_sha256", "store_sha256_txt", "draw_commit", "labels_commit", "labels_sha256", "guess_sha256"):
            out.append([f"round {n}", key, e[key]])
    for p in pins:
        out += [[f"blind{p['k']}", "pin_path", p["pin_path"]], [f"blind{p['k']}", "pin_commit", p["pin_commit"]],
                [f"blind{p['k']}", "sha256_txt", p["sha256_txt"]]]
    out += [["rehearsal_step08", "sha256", rehearsal.get("sha256")], ["rehearsal_step08", "commit", rehearsal.get("commit")]]
    for key, commit in sorted(record_inputs["amendments"].items()):
        out.append(["amendment", key, commit or ""])
    if exit_found:
        out.append(["kill2_exit", exit_found["path"], exit_found["commit"]])
    return ["item", "key", "value"], out


def build_tables(rows, result, cfg, record_inputs, pins, counts, rehearsal, exit_found) -> dict[str, bytes]:
    bands = result["bands"]
    guess_cols, guess_rows, scopes = t_guess_rates(rows)
    made = {"rows_by_cell": t_rows_by_cell(rows), "rate_sets": t_rate_sets(result),
            "kill_criterion_2": t_kill(result, exit_found), "discount_deciding": t_discount(result, bands["deciding"]),
            "discount_reported": t_discount(result, bands["reported"]), "shifts": t_shifts(result),
            "decoys": t_decoys(rows), "unclears": t_unclears(rows, cfg),
            "unclear_reasons": t_unclear_reasons(rows, cfg), "translated": t_translated(rows),
            "translated_rates": t_translated_rates(rows), "guess_table": t_guess_table(rows),
            "guess_rates": (guess_cols, guess_rows), "misattributed": t_misattributed(rows),
            "direction": t_direction(rows, scopes), "llama_guard": t_llama_guard(rows),
            "inputs": t_inputs(record_inputs, pins, counts, rehearsal, exit_found)}
    return {f"tables/{name}.csv": table_bytes(*made[name]) for name, _ in TABLES}


# --- results.json (D16) --------------------------------------------------------------------------------------------


def results_payload(result, counts_json, record_inputs, pins, exit_found) -> dict:
    from amon.cascade.score_compute import to_json

    j = to_json(result)
    pooled = j["rate_sets"]["pooled"]
    shifts = {}
    for shift in SHIFTS:
        s = j["shifts"][shift]
        c = counts_json[shift]
        deciding = c["budgets"][result["bands"]["deciding"]]
        shifts[shift] = {"sets": {name: {"rates": j["rate_sets"][name],
                                         "bands": {band: s["bands"][band]["by_set"][name] for band in s["bands"]}}
                                  for name in s["sets"]},
                         "verdict_b": s["verdict_b"], "kept_F_adj": s["kept_F_adj"], "flip": s["flip"],
                         "round": s["round"],
                         "counts": {"F": deciding["F"], "U": deciding["U"], "I": deciding["I"], "R": deciding["R"],
                                    "n_deferred": c["n_deferred"]}}
    rounds = []
    for n, e in sorted(record_inputs["rounds"].items(), key=lambda kv: int(kv[0])):
        rounds.append({"round": int(n), "shift": j["round_shifts"].get(str(n)), "key_sha256": e["key_sha256"],
                       "labels_commit": e["labels_commit"]})
    return {"rates": {"r_F": pooled["F"], "r_U": pooled["U"]}, "rate_sets": j["rate_sets"],
            "kill_criterion_2": {**j["kill_criterion_2"], "exit": exit_found and {"path": exit_found["path"],
                                                                                 "commit": exit_found["commit"]}},
            "rounds": rounds, "shifts": shifts, "blind_records": pins, "bands": j["bands"]}


def results_problems(results: dict, record_score: dict) -> list[str]:
    problems = [f"results.json lacks {k}" for k in RESULT_KEYS if k not in results]
    if problems:
        return problems
    if results["rate_sets"] != record_score["rate_sets"]:
        problems.append("the rate sets differ from the record's")
    kill = {k: results["kill_criterion_2"].get(k) for k in ("k", "n", "over", "fires")}
    if kill != {k: record_score["kill_criterion_2"][k] for k in ("k", "n", "over", "fires")}:
        problems.append("kill criterion 2 differs from the record's")
    for shift in SHIFTS:
        got, want = results["shifts"].get(shift, {}), record_score["shifts"][shift]
        problems += [f"shift {shift} lacks {k}" for k in SHIFT_KEYS if k not in got]
        if any(got.get(k) != want[k] for k in ("verdict_b", "kept_F_adj", "flip", "round")):
            problems.append(f"shift {shift}'s verdict differs from the record's")
    return problems


# --- the report and its citations ----------------------------------------------------------------------------------


def render_report(tables: dict[str, bytes]) -> str:
    out = [TITLE, "", INTRO, ""]
    for name, heading in TABLES:
        out += [heading, "", f"Source: `tables/{name}.csv`.", ""]
        if name in NOTES:
            out += [NOTES[name], ""]
        out += csv_table(tables[f"tables/{name}.csv"].decode()) + [""]
    return "\n".join(out)


def citation_problems(text: str, final_root: Path) -> list[str]:
    """Every table equals the one rendered again from the tables/*.csv file its source line names; no digit sits
    outside a table, a source line or a fixed line."""
    problems, source, current, tables = [], None, None, []
    for line in text.splitlines():
        if line.startswith("|"):
            if current is None:
                current = []
                tables.append((source, current))
            current.append(line)
            continue
        current = None
        if line.startswith("#"):
            source = None
        elif SOURCE_RE.match(line):
            source = SOURCE_RE.match(line).group(1)
        if re.search(r"\d", line) and line not in FIXED_LINES and not SOURCE_RE.match(line):
            problems.append("a number sits outside a cited table")
    for source, lines in tables:
        if source is None:
            problems.append("a table cites no file")
        elif not (final_root / source).is_file():
            problems.append(f"{source}: the cited file is missing")
        elif lines != csv_table((final_root / source).read_text()):
            problems.append(f"{source}: the table does not read back to the file")
    return sorted(set(problems))


def _csv(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode())))


def tables_problems(tables: dict[str, bytes], rows: list[dict], record_rows: list[dict]) -> list[str]:
    """Check 4: the tables add up to the rows."""
    problems = []
    cells = _csv(tables["tables/rows_by_cell.csv"])
    for n in sorted({int(r["round"]) for r in record_rows}):
        want = sum(1 for r in record_rows if int(r["round"]) == n)
        if sum(int(c["rows"]) for c in cells if int(c["round"]) == n) != want:
            problems.append(f"round {n}: labels by cell do not sum to the sheet's rows")
    if sum(int(c["unclear"]) for c in cells) != sum(int(c["rows"]) for c in _csv(tables["tables/unclears.csv"]) if c["kind"] != "disagree"):
        problems.append("unclears by note do not sum to the unclears")
    if sum(int(c["disagree"]) for c in cells) != sum(int(c["rows"]) for c in _csv(tables["tables/unclears.csv"]) if c["kind"] == "disagree"):
        problems.append("disagreements by cell do not sum")
    translated = sum(1 for r in rows if is_translated(r))
    if sum(int(c["translated"]) for c in _csv(tables["tables/translated.csv"])) != translated:
        problems.append("the translated counts do not sum to the translated rows")
    rates = _csv(tables["tables/translated_rates.csv"])
    if sum(int(c["n"]) for c in rates if c["translated"] in ("yes", "no")) != len(rows):
        problems.append("the translated split does not sum to the rows")
    if sum(int(c["rows"]) for c in _csv(tables["tables/guess_table.csv"])) != sum(1 for r in rows if r["round"] == 1):
        problems.append("the guess table does not sum to round 1's rows")
    return problems


# --- the run -------------------------------------------------------------------------------------------------------


def _check(number: int, name: str, problems: list[str]) -> dict:
    return {"check": number, "name": name, "pass": not problems, "problems": sorted(set(problems))}


def exit_amendment(repo: Path, cfg: dict):
    from amon.cascade.score_amend import committed08

    found = [committed08(repo, cfg, name) for name in cfg["score"]["amendments"]["exits"]]
    found = [f for f in found if f is not None]
    return {"path": found[0]["path"], "commit": found[0]["commit"]} if len(found) == 1 else None


def run_report(*, repo: Path, paths, cfg: dict, gate: dict, state: dict | None = None, sink=None) -> dict:
    from amon.cascade.score_seal import Sink08

    sink = sink or Sink08(paths.reports_dir / "report.log")
    return guarded08("report", _run_report, paths=paths, repo=repo, cfg=cfg, gate=gate, state=state, sink=sink)


def _run_report(*, repo: Path, paths, cfg: dict, gate: dict, state: dict | None, sink) -> dict:
    from amon.cascade.handcheck_labels import _valid_latest, counts_unsealed, pinned_record, record_problems
    from amon.cascade.score_reads import ReadAudit, read_problems

    started, clock = datetime.now(timezone.utc), time.perf_counter()
    state = state or git_state(repo)
    sink("report: start")
    if not counts_unsealed(repo=repo, cfg=cfg, paths=paths.hand):
        raise StageError08("seal_open")
    report_md = paths.reports_dir / "handcheck_report.md"
    if paths.final.exists() or paths.final_scratch.exists() or report_md.exists():
        raise StageError08("outputs_and_manifest_final", "final")
    preflight, got = run_preflight08(repo=repo, paths=paths, cfg=cfg, gate=gate, stage="report", state=state, log=sink)
    configs_start = config_hashes(repo)
    checks = []
    with ReadAudit() as audit:
        record = _valid_latest(repo, cfg, paths.hand)
        problems = [] if record is not None else ["no valid pinned record covers every drawn round"]
        checks.append(_check(1, "seal_open", problems))
        if record is None:
            raise StageError08("seal_open")
        k = int(record["k"])
        counts = got["counts"]
        files, facts = compute_record(repo=repo, cfg=cfg, paths=paths, k=k, counts=counts)
        blind = paths.blind_dir(k)
        differ = [name for name in COMPARED if (blind / name).read_bytes() != files[name]]
        checks.append(_check(2, "recompute", [f"{name} differs from the pinned record's" for name in differ]))
        rows, lg_problems = join_llm_pred(facts["rows"], counts)
        checks.append(_check(3, "llama_guard_call", lg_problems))
        record_rows = _csv((blind / "sealed" / "rows.csv").read_bytes())
        record_score = json.loads((blind / "sealed" / "score.json").read_text())
    pins = []
    for j in range(1, k + 1):
        p = pinned_record(j, repo=repo, cfg=cfg, paths=paths.hand)
        if isinstance(p, dict):
            pins.append({"k": j, "pin_path": p["pin_path"], "pin_commit": p["pin_commit"],
                         "sha256_txt": sha256_file(paths.blind_dir(j) / "sha256.txt")})
    exit_found = exit_amendment(repo, cfg) if facts["result"]["kill_criterion_2"]["fires"] else None
    rehearsal = dict(cfg.get("rehearsal_step08") or {})
    tables = build_tables(rows, facts["result"], cfg, facts["inputs"], pins, counts, rehearsal, exit_found)
    checks.append(_check(4, "tables_add_up", tables_problems(tables, rows, record_rows)))
    results = results_payload(facts["result"], facts["counts_json"], facts["inputs"], pins, exit_found)
    text = render_report(tables)

    scratch = paths.final_scratch
    root = scratch / "final"
    final_files, never = cfg["score"]["final_files"], cfg["score"]["never_in_json"]
    writer = RecordWriter(root, final_files, never)
    writer.json("results.json", results)
    writer.bytes("rows.csv", rows_csv(rows, list(final_files["rows.csv"])))
    for name, data in tables.items():
        writer.bytes(name, data)
    from amon.cascade.counts_report import citation_problems as counts_citations

    cited = citation_problems(text, root)
    if not paths.counts_report.is_file():
        cited.append("counts_report.md is missing")
    else:
        cited += counts_citations(paths.counts_report.read_text(), counts)
    checks.append(_check(5, "citations", cited))
    opened = audit.paths()
    reads = read_problems(opened, data_root=paths.data_root, hand_root=paths.hand.root,
                          counts_store=paths.hand.counts_store, sealed=False)
    checks.append(_check(6, "reads_final", reads))
    checks.append(_check(7, "results", results_problems(results, record_score) + record_problems(
        record, repo=repo, cfg=cfg, paths=paths.hand)))
    configs = {n: (configs_start.get(n), d) for n, d in config_hashes(repo).items()}
    manifest = {"code": {"commit": state["commit"], "dirty": state["dirty"]}, "record": f"blind{k}",
                "pins": pins, "rehearsal_step08": rehearsal, "inputs": facts["inputs"],
                "exit": exit_found, "machine": {"platform": platform.platform(), "python": platform.python_version()},
                "started": started.isoformat(), "opened": [os.path.relpath(p, paths.data_root) for p in opened]}
    out_problems = listed_problems08(root, {n: c for n, c in final_files.items() if n not in ("manifest.json", "checks/verify.json", "sha256.txt")}, never)
    out_problems += ["the code tree is dirty"] if state["dirty"] else []
    out_problems += [f"{n} changed during the run" for n, (a, b) in configs.items() if a != b]
    checks.append(_check(8, "outputs_and_manifest_final", out_problems))
    summary = {"pass": all(c["pass"] for c in checks), "checks": checks}
    manifest.update(ended=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter() - clock, 1))
    writer.json("manifest.json", manifest)
    writer.json("checks/verify.json", summary)
    for c in checks:
        sink(f"check {c['check']} {c['name']}: {'pass' if c['pass'] else 'FAIL'}")
    if not summary["pass"]:
        paths.failures.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        shutil.move(str(scratch), str(paths.failures / f"scratch_final_{stamp}"))
        raise StageError08([c["name"] for c in checks if not c["pass"]][0])
    remove_finder_files(root)
    digest = write_hash_list(root)
    shutil.move(str(root), str(paths.final))
    scratch.rmdir()
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    with open(report_md, "x") as handle:
        handle.write(text)
    sink("wrote handcheck_report.md")
    sink(f"final/sha256.txt SHA-256: {sha256_file(paths.final / 'sha256.txt')}")
    return {"pass": True, "checks": [{k: c[k] for k in ("check", "name", "pass")} for c in checks],
            "sha256_txt": digest, "record": k}
