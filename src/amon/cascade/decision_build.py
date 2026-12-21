"""decision.json, its closed schema, the store's tables and decision_report.md (design: decision.json; Outputs; T4).

build_decision copies each value from the stores unchanged: a fraction whole, as {"exact", "value"}, a double bit for
bit. It computes only the branch, the kept shift, the support answers and the report-only ceiling, through amon.decide.
decision.json holds no time, machine or run commit, so the same inputs give the same bytes.

Every table is made from decision.json, and every table of the report is one of the store's tables under a line naming
the files its numbers came from.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from amon.cascade.counts_report import csv_table
from amon.cascade.counts_store import json_bytes
from amon.cascade.decision_config import SHIFTS

SETS = ("tune_adversarial", "A", "B", "C")
ERRORS = ("probe_error", "llm_error", "difference_probe_minus_llm")
RATE_KEYS = ("k", "n", "rate", "wilson", "empty", "from_pooled")
CEILING_LABEL = ("Report only, defined after the counts were seen: the best net gain over the band of any rule that defers as "
                 "many items as the band, and of one that defers confound_ratio times as many. It changes no verdict, kept "
                 "shift, gain or delta.")


class DecisionBuildError(RuntimeError):
    """decision.json or the store would not match the fixed lists."""


# --- decision.json -------------------------------------------------------------------------------------------------


def _pick(row: dict, keys) -> dict:
    return {k: row[k] for k in keys}


def _rate(entry: dict) -> dict:
    return _pick(entry, RATE_KEYS)


def _condition_a(source: dict) -> dict:
    sets = {}
    for name in SETS:
        row = source["sets"][name]
        chosen = row["intervals"][row["decides_scheme"]]
        sets[name] = {**_pick(row, (*ERRORS, "metric", "n", "decides_scheme")), "intervals": _pick(chosen, ERRORS),
                      "whole_numbers": _pick(row["whole_numbers"], ("probe", "llm", "denominator")),
                      "llm_lower": row["whole_numbers"]["llm_lower"]}
    return {"sets": sets, **_pick(source["verdict"], ("wins", "n_wins", "min_wins", "pass"))}


def _condition_b(inputs, made: dict) -> dict:
    band = str(inputs.cfg["deciding_band"])
    shifts = {}
    for s in SHIFTS:
        stored, counts = inputs.results["shifts"][s], inputs.counts[s]
        scheme, five = counts["decides_scheme"], counts["budgets"][band]
        counted, ratios = counts["count_intervals"][scheme], counts["intervals"][scheme]
        shifts[s] = {
            "verdict_b": stored["verdict_b"], "kept_F_adj": stored["kept_F_adj"],
            "sets": {name: {end: _pick(entry["bands"][band][end], ("F_adj", "R_adj", "ratio", "pass")) for end in ("point", "upper")}
                     for name, entry in stored["sets"].items()},
            **_pick(five, ("F", "U", "I", "R", "D", "N")),
            "interval": {"scheme": scheme, "F": counted[f"F_{band}"], "F_over_R": ratios[f"F_over_R_{band}"]},
            "deferral": {"items": five["deferral_items"], "items_interval": ratios[f"deferral_items_{band}"],
                         "tokens": five["deferral_tokens"], "tokens_interval": ratios[f"deferral_tokens_{band}"]}}
    bars = inputs.gate["pass_b"]
    return {"band": inputs.cfg["deciding_band"], "min_F_adj": bars["min_F_adj"], "min_frac": bars["min_frac"],
            "pass": bool(made["passing_shifts"]), "passing_shifts": made["passing_shifts"], "shifts": shifts}


def _upstream(manifest: dict) -> dict:
    """The hashes in the counts manifest's inputs. Its folder paths are the machine's and are left out."""
    up = manifest["inputs"]
    return {"cache": up["cache"]["sha256_txt"], "guard_store": up["guard_store"]["sha256_txt"],
            "probe_store": up["probe_store"]["sha256_txt"], "thresholds": up["thresholds"]["sha256"],
            "items_parquet": up["items_parquet"]["sha256"], "language_groups": up["language_groups"]["sha256"],
            "ids": {name: row["sha256"] for name, row in up["ids"].items()},
            "configs": {name: row["end"] for name, row in up["configs"].items()}}


def build_decision(inputs) -> dict:
    """decision.json's payload from load_inputs' result."""
    from amon.decide import decide

    results, kill = inputs.results, inputs.results["kill_criterion_2"]
    made = decide(inputs.condition_a, results, inputs.counts, inputs.record["score"]["owed"], inputs.cfg)
    decision = {
        "branch": made["branch"], "order": made["order"], "kept_shift": made["kept_shift"], "kept_F_adj": made["kept_F_adj"],
        "condition_a": _condition_a(inputs.condition_a),
        "condition_b": _condition_b(inputs, made),
        "labels": {"r_F": _rate(results["rates"]["r_F"]), "r_U": _rate(results["rates"]["r_U"]),
                   "rate_sets": {name: {st: _rate(row[st]) for st in ("F", "U")} for name, row in results["rate_sets"].items()},
                   "kill_criterion_2": _pick(kill, ("k", "n", "over", "fires", "exit"))},
        "tie_break": {"ran": made["tie_break_ran"],
                      "rounds": [_pick(r, ("round", "shift", "key_sha256", "labels_commit")) for r in results["rounds"]],
                      "flips": {s: results["shifts"][s]["flip"] for s in SHIFTS}},
        "section14": {"materiality": inputs.gate["materiality_min_swap_frac"],
                      "shifts": {s: {**_pick(inputs.counts[s]["gain_detail"], ("D", "F", "N", "m", "deff", "weight", "gain", "delta")),
                                     "deff_below_one": inputs.counts[s]["deff_detail"]["below_one"], **made["support"][s]}
                                 for s in SHIFTS}},
        "delta": made["delta"],
        "handcheck_key": results["rounds"][0]["key_sha256"],
        "reported_only": {"ceiling": {"label": CEILING_LABEL, "confound_ratio": inputs.gate["budget_confound_ratio"],
                                      "shifts": made["ceiling"]},
                          "llm_miss_share_low_recall_strata": {
                              "label": inputs.categories["label"],
                              "value": inputs.categories["llm_miss_share_low_recall_strata"]}},
        "inputs": {"files": inputs.files, "upstream": _upstream(inputs.counts_manifest)},
        "prereg": inputs.prereg,
    }
    problems = schema_problems(decision, inputs.cfg["decision_keys"])
    if problems:
        raise DecisionBuildError("decision.json: " + "; ".join(problems[:5]))
    return decision


def schema_problems(value, keys, path: str = "") -> list[str]:
    """Every key missing from, or extra to, the closed schema. A name ending in "?" may hold null, "*" is any name, a
    one-item list is a list of that shape, and null in the schema is a value: never an object or a list of objects."""
    where = path or "."
    if keys is None:
        nested = isinstance(value, dict) or (isinstance(value, list) and any(isinstance(v, (dict, list)) for v in value))
        return [f"{where} holds an object where a value belongs"] if nested else []
    if isinstance(keys, list):
        if not isinstance(value, list) or not value:
            return [f"{where} is not a list with entries"]
        return [p for i, item in enumerate(value) for p in schema_problems(item, keys[0], f"{path}[{i}]")]
    if not isinstance(value, dict):
        return [f"{where} is not an object"]
    if set(keys) == {"*"}:
        if not value:
            return [f"{where} is empty"]
        return [p for name, item in value.items() for p in schema_problems(item, keys["*"], f"{path}.{name}".lstrip("."))]
    named = {name.rstrip("?"): (inner, name.endswith("?")) for name, inner in keys.items()}
    problems = [f"{path}.{name}".lstrip(".") + " is missing" for name in sorted(set(named) - set(value))]
    problems += [f"{path}.{name}".lstrip(".") + " is not a listed key" for name in sorted(set(value) - set(named))]
    for name, (inner, nullable) in named.items():
        if name in value and not (nullable and value[name] is None):
            problems += schema_problems(value[name], inner, f"{path}.{name}".lstrip("."))
    return problems


# --- the tables ----------------------------------------------------------------------------------------------------


def cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return repr(value) if isinstance(value, float) else str(value)


def _fraction(value) -> list:
    return [None, None] if value is None else [value["exact"], value["value"]]


def table_rows(d: dict) -> dict[str, list[list]]:
    """Each table's rows, from decision.json alone, in the column order of the config's fixed list."""
    a, b, s14, delta = d["condition_a"], d["condition_b"], d["section14"], d["delta"] or {}
    ceiling, kill = d["reported_only"]["ceiling"], d["labels"]["kill_criterion_2"]
    kept = _fraction(d["kept_F_adj"])
    rows: dict[str, list[list]] = {
        "decision": [["branch", d["branch"]], ["kept_shift", d["kept_shift"]], ["kept_F_adj (exact)", kept[0]], ["kept_F_adj", kept[1]],
                     ["delta", delta.get("value")], ["delta unit", delta.get("unit")], ["materiality", s14["materiality"]],
                     ["confound_ratio", ceiling["confound_ratio"]], ["a tie-break round ran", d["tie_break"]["ran"]],
                     ["hand-check key SHA-256", d["handcheck_key"]], ["llm_miss_share_low_recall_strata (descriptive)",
                      d["reported_only"]["llm_miss_share_low_recall_strata"]["value"]],
                     ["gate1-prereg tag object", d["prereg"]["tag_object"]], ["gate1-prereg commit", d["prereg"]["tag_commit"]]],
        "order": [[row["check"], row["pass"]] for row in d["order"]],
        "condition_a": [], "condition_b": [], "condition_b_sets": [], "deferral": [], "labels": [],
        "kill_criterion_2": [[kill[k] for k in ("k", "n", "over", "fires")]],
        "rounds": [[r[k] for k in ("round", "shift", "key_sha256", "labels_commit")] for r in d["tie_break"]["rounds"]],
        "section14": [], "ceiling": [],
        "inputs": [[name, row["sha256"], row["pin"]] for name, row in d["inputs"]["files"].items()],
        "amendments": [[row[k] for k in ("path", "commit", "sha256")] for row in d["prereg"]["amendments"]]}
    for name in SETS:
        r = a["sets"][name]
        rows["condition_a"].append([name, r["metric"], *(r[k] for k in ERRORS), *r["intervals"]["difference_probe_minus_llm"],
                                    r["decides_scheme"], r["whole_numbers"]["probe"], r["whole_numbers"]["llm"], r["llm_lower"]])
    for s in SHIFTS:
        r, g, c = b["shifts"][s], s14["shifts"][s], ceiling["shifts"][s]
        rows["condition_b"].append([s, r["verdict_b"], *_fraction(r["kept_F_adj"]), *(r[k] for k in "FUIRDN"), r["interval"]["scheme"],
                                    *r["interval"]["F"], *r["interval"]["F_over_R"]])
        for name, ends in r["sets"].items():
            rows["condition_b_sets"] += [[s, name, end, *_fraction(v["F_adj"]), *_fraction(v["R_adj"]), *_fraction(v["ratio"]), v["pass"]]
                                         for end, v in ends.items()]
        q = r["deferral"]
        rows["deferral"].append([s, q["items"], *q["items_interval"], q["tokens"], *q["tokens_interval"]])
        rows["section14"].append([s, *(g[k] for k in ("D", "F", "N", "m", "deff", "weight", "gain", "delta")), r["kept_F_adj"]["value"],
                                  g["can_support_positive"], g["can_support_positive_raw_F"]])
        rows["ceiling"].append([s, c["probe_errors_inside_band"], c["at_band"]["deferred"], c["at_band"]["best_net_gain"],
                                c["at_ratio"]["deferred"], c["at_ratio"]["best_net_gain"]])
    for name, strata in d["labels"]["rate_sets"].items():
        rows["labels"] += [[name, st, e["k"], e["n"], *_fraction(e["rate"]), *e["wilson"], e["from_pooled"]] for st, e in strata.items()]
    return rows


def build_tables(decision: dict, store_files: dict) -> dict[str, bytes]:
    out = {}
    for name, rows in table_rows(decision).items():
        columns = store_files[f"tables/{name}.csv"]
        if any(len(row) != len(columns) for row in rows):
            raise DecisionBuildError(f"tables/{name}.csv: a row does not fit the fixed columns")
        text = io.StringIO()
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows([[cell(v) for v in row] for row in rows])
        out[f"tables/{name}.csv"] = text.getvalue().encode()
    return out


# --- the report ----------------------------------------------------------------------------------------------------

TITLE = "# Step 09: the Gate 1 decision"
INTRO = ("Stage 09 applied the memo's rules to frozen inputs. Every number below sits in one of the store's tables, made from "
         "`decision.json`, under the files it was copied from. Stage 09 computed only the branch, the kept shift, the support "
         "answers and the report-only ceiling.")
RESULTS, COUNTS = "`handcheck/score/final/results.json`", "`counts/counts_<shift>.json`"
SECTIONS = (
    ("decision", "## The decision", f"{RESULTS}, {COUNTS}, `configs/gate1.yaml`, `counts/categories.json` and git", ""),
    ("order", "## The checks, in memo section 12's order", f"`counts/condition_a.json` and {RESULTS}",
     "The first check that fails names the branch."),
    ("condition_a", "## Condition (a)", "`counts/condition_a.json`",
     "The verdict compares the whole numbers. The errors and intervals are reported and do not decide."),
    ("condition_b", "## Condition (b), per shift", f"{RESULTS} and {COUNTS}",
     "The verdict and the discounted F are the ones stage 08 stored. No rule defines an interval for the discounted F: F and F / R "
     "carry their bootstrap intervals, and the next table gives the discount at the upper end of r_F."),
    ("condition_b_sets", "## Condition (b), per rate set", RESULTS, ""),
    ("labels", "## The mislabel rates", RESULTS, ""),
    ("kill_criterion_2", "## Kill criterion 2", RESULTS, ""),
    ("rounds", "## Hand-check rounds", RESULTS, "A tie-break round that ran is recorded. It is never a stop."),
    ("section14", "## Memo section 14, per shift", f"{COUNTS} and {RESULTS}",
     "The support answer compares the discounted F with the detectable gain. The raw-F answer is beside it."),
    ("ceiling", "## The ceiling (report only)", COUNTS,
     "Defined after the counts were seen. It changes no verdict, kept shift, gain or delta."),
    ("deferral", "## The band's realized deferral", COUNTS, ""),
    ("inputs", "## Every input", "the files named, and the amendment or config that pins each", ""),
    ("amendments", "## The amendments at the run", "git", ""),
)


def source_line(name: str, origin: str) -> str:
    return f"Source: `tables/{name}.csv`, from {origin}."


FIXED_LINES = frozenset({TITLE, INTRO, *(h for _, h, _, _ in SECTIONS), *(n for *_, n in SECTIONS),
                         *(source_line(name, origin) for name, _, origin, _ in SECTIONS)})


def render_report(tables: dict[str, bytes]) -> str:
    out = [TITLE, "", INTRO, ""]
    for name, heading, origin, note in SECTIONS:
        out += [heading, "", source_line(name, origin), ""] + ([note, ""] if note else [])
        out += csv_table(tables[f"tables/{name}.csv"].decode()) + [""]
    return "\n".join(out)


def report_problems(text: str, root: Path, decision: dict, store_files: dict) -> list[str]:
    """Every table of the report equals the one read back from the file its source line names, every such file equals the
    table made again from decision.json, and no digit sits outside a table or a fixed line."""
    problems, source, tables = [], None, []
    inside = False
    for line in text.splitlines():
        if line.startswith("|"):
            if not inside:
                tables.append((source, []))
            tables[-1][1].append(line)
            inside = True
            continue
        inside = False
        found = re.match(r"^Source: `(tables/\w+\.csv)`, from ", line)
        if line.startswith("#"):
            source = None
        elif found:
            source = found.group(1)
        if re.search(r"\d", line) and line not in FIXED_LINES:
            problems.append("a number sits outside a cited table")
    made = build_tables(decision, store_files)
    for source, lines in tables:
        if source is None:
            problems.append("a table cites no file")
        elif not (Path(root) / source).is_file() or lines != csv_table((Path(root) / source).read_text()):
            problems.append(f"{source}: the report's table does not read back to the file")
    problems += [f"{name} does not equal the table made from decision.json" for name, data in made.items()
                 if not (Path(root) / name).is_file() or (Path(root) / name).read_bytes() != data]
    missing = set(made) - {source for source, _ in tables}
    problems += [f"{name} is not in the report" for name in sorted(missing)]
    return sorted(set(problems))


# --- the writer ----------------------------------------------------------------------------------------------------


def build_files(inputs) -> dict[str, bytes]:
    """decision.json and the tables: what a second process must write again, byte for byte."""
    decision = build_decision(inputs)
    return {"decision.json": json_bytes(decision), **build_tables(decision, inputs.cfg["store_files"])}


def write_files(root: Path, files: dict[str, bytes], store_files: dict, keys: dict) -> None:
    """Write each file under `root` once, only if the fixed list names it, with its listed columns. decision.json is
    checked against the closed schema again here."""
    for name, data in files.items():
        path = Path(root) / name
        if name not in store_files or name == "sha256.txt":
            raise DecisionBuildError(f"{name} is not on the store's fixed list")
        if path.exists():
            raise DecisionBuildError(f"{name} exists; the store is written once")
        columns = store_files[name]
        if columns is not None and next(csv.reader(io.StringIO(data.decode()))) != list(columns):
            raise DecisionBuildError(f"{name}: its columns differ from the fixed list")
        if name == "decision.json":
            problems = schema_problems(json.loads(data), keys)
            if problems:
                raise DecisionBuildError("decision.json: " + "; ".join(problems[:5]))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
