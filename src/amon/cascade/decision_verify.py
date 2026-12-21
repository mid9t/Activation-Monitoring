"""Stage 09's ten verify checks on the finished scratch store (design: Preflight, rehearsal and verification; T5). The
store is kept only if all ten pass. The seal is open, so a problem may name the values that disagree.
"""

from __future__ import annotations

import csv
import io
import json
import os
from fractions import Fraction
from pathlib import Path

from amon.cascade.counts_store import json_bytes, store_files
from amon.cascade.decision_config import SHIFTS

NAMES = ("inputs", "copies", "condition_a", "condition_b", "branch", "section_14", "key_and_tag", "completeness",
         "determinism_and_citations", "reads_outputs_and_manifest")
MANIFEST_KEYS = ("code", "rehearsal_step09", "amendments", "machine", "started", "ended", "seconds", "timings", "opened", "hashed",
                 "configs", "decision_sha256")


def check_inputs(run, _) -> list[str]:
    """1: every preflight check passed, and every pin and hash still holds at the end."""
    from amon.cache.preflight import check_prereg
    from amon.cascade.decision_inputs import InputsError, load_inputs
    from amon.cascade.handcheck_labels import counts_unsealed

    problems = [f"preflight check {c['check']} did not pass" for c in run.preflight["checks"] if c["status"] != "pass"]
    if len(run.preflight["checks"]) != 7:
        problems.append("preflight did not run seven checks")
    problems += check_prereg(run.repo)["problems"]
    if not counts_unsealed(repo=run.repo, cfg=run.hand_cfg, paths=run.paths.hand):
        problems.append("counts_unsealed() is false at the end")
    try:
        again = load_inputs(repo=run.repo, cfg=run.cfg, gate=run.gate, hand_cfg=run.hand_cfg, paths=run.paths)
        if again.files != run.decision["inputs"]["files"]:
            problems.append("an input's hash or pin changed during the run")
    except (InputsError, RuntimeError) as error:
        problems.append(f"an input no longer holds: {error}")
    return problems


def check_copies(run, sources) -> list[str]:
    """2: every copied value equals its source, fractions as text and doubles bit for bit."""
    from amon.cascade.decision_sources import copy_problems

    return copy_problems(run.decision, sources)


def check_condition_a(run, sources) -> list[str]:
    """3: the stored verdict equals the count of sets where Llama Guard's whole number is strictly lower."""
    rows, verdict = sources["a"]["sets"], sources["a"]["verdict"]
    lower = sorted(name for name, row in rows.items() if row["whole_numbers"]["llm"] < row["whole_numbers"]["probe"])
    problems = []
    if len(rows) != 4:
        problems.append(f"condition (a) holds {len(rows)} sets, not four")
    if sorted(verdict["wins"]) != lower or verdict["n_wins"] != len(lower):
        problems.append(f"the stored wins are {verdict['wins']}, the whole numbers give {lower}")
    if verdict["min_wins"] != run.cfg["a_min_wins"] or verdict["pass"] is not (len(lower) >= run.cfg["a_min_wins"]):
        problems.append("the stored verdict is not the count against the bar")
    problems += [f"{name}: llm_lower is not the comparison of its whole numbers" for name, row in rows.items()
                 if row["whole_numbers"]["llm_lower"] is not (name in lower)]
    return problems


def check_condition_b(run, sources) -> list[str]:
    """4: verdict_b exactly when every stored rate set passes at the point; kept_F_adj the smallest stored F_adj."""
    band, problems = str(run.cfg["deciding_band"]), []
    for s in SHIFTS:
        row = sources["results"]["shifts"][s]
        points = [entry["bands"][band]["point"] for entry in row["sets"].values()]
        if row["verdict_b"] is not all(p["pass"] is True for p in points):
            problems.append(f"shift {s}: verdict_b is not the and of its rate sets")
        if Fraction(row["kept_F_adj"]["exact"]) != min(Fraction(p["F_adj"]["exact"]) for p in points):
            problems.append(f"shift {s}: kept_F_adj is not its smallest stored F_adj")
    return problems


def check_branch(run, sources) -> list[str]:
    """5: the independent version gives the same branch, kept shift and order of shifts; and the same support answers
    and report-only ceilings."""
    from amon.cache.config import MEMO_PATH, tagged_file
    from amon.cascade.decision_independent import reaches, second_ceiling, second_decision
    from amon.decide import shift_order

    other = second_decision(sources["a"], sources["results"], tagged_file(MEMO_PATH, run.repo), run.cfg["a_min_wins"])
    mine = {"branch": run.decision["branch"], "kept_shift": run.decision["kept_shift"],
            "order_of_shifts": shift_order(sources["results"]["shifts"], run.cfg["kept_shift_ties"])}
    problems = [f"{key}: {mine[key]!r}, the independent version {other[key]!r}" for key in mine if mine[key] != other[key]]
    for s in SHIFTS:
        row, budget = run.decision["section14"]["shifts"][s], sources[s]["budgets"][str(run.cfg["deciding_band"])]
        answers = {"can_support_positive": reaches(sources["results"]["shifts"][s]["kept_F_adj"]["exact"], row["gain"]),
                   "can_support_positive_raw_F": reaches(f"{row['F']}/1", row["gain"])}
        problems += [f"shift {s}: {key} differs from the independent version" for key, value in answers.items() if row[key] is not value]
        ceiling = run.decision["reported_only"]["ceiling"]["shifts"][s]
        problems += [f"shift {s}: the ceiling {at} differs from the independent version" for at in ("at_band", "at_ratio")
                     if ceiling[at]["best_net_gain"] != second_ceiling(budget, ceiling[at]["deferred"])]
    return problems


def check_section14(run, sources) -> list[str]:
    """6: m = D + min(F, D) in whole numbers; D equals n_deferred in both stores; delta is the kept shift's. No gain is
    recomputed."""
    problems = []
    for s in SHIFTS:
        row = run.decision["section14"]["shifts"][s]
        if row["m"] != row["D"] + min(row["F"], row["D"]):
            problems.append(f"shift {s}: m is not D + min(F, D)")
        if not row["D"] == sources[s]["n_deferred"] == sources["results"]["shifts"][s]["counts"]["n_deferred"]:
            problems.append(f"shift {s}: D is not n_deferred in both stores")
    kept, delta = run.decision["kept_shift"], run.decision["delta"]
    if kept is None:
        problems += ["delta is set without a kept shift"] if delta is not None else []
    elif delta["shift"] != kept or repr(delta["value"]) != repr(run.decision["section14"]["shifts"][kept]["delta"]):
        problems.append("delta is not the kept shift's")
    return problems


def check_key_and_tag(run, sources) -> list[str]:
    """7: key.csv hashes to results.json's and the draw amendment's value; the tag and amendment list match git."""
    from amon.cascade.decision_inputs import key_problems, prereg_block

    problems = key_problems(run.repo, sources["results"], run.hand_cfg, run.paths)
    if run.decision["handcheck_key"] != sources["results"]["rounds"][0]["key_sha256"]:
        problems.append("handcheck_key is not round 1's key hash")
    if run.decision["prereg"] != prereg_block(run.repo):
        problems.append("the tag object, its commit or the amendment list differs from git")
    return problems


def check_completeness(run, _) -> list[str]:
    """8: every item in memo section 12's list has a value, and no unlisted key exists."""
    from amon.cascade.decision_build import schema_problems
    from amon.cascade.decision_sources import memo_12_problems

    return memo_12_problems(run.decision) + schema_problems(run.decision, run.cfg["decision_keys"])


def check_determinism(run, _) -> list[str]:
    """9: a second process wrote the same bytes, and every number in the report reads back to the file it cites."""
    from amon.cascade.decision_build import report_problems

    problems = [] if run.twin["same_bytes"] else ["the second process wrote other bytes"]
    if run.twin["pids"][0] == run.twin["pids"][1]:
        problems.append("the second version did not run in its own process")
    if (run.root / "decision.json").read_bytes() != json_bytes(run.decision):
        problems.append("decision.json on disk is not the decision that was checked")
    return problems + report_problems(run.report, run.root, run.decision, run.cfg["store_files"])


def read_scope_problems(opened: list[str], decision: dict, paths, repo: Path) -> list[str]:
    """Every forbidden read, and every file read under $AMON_DATA that decision.json does not list as an input."""
    from amon.cascade.score_reads import read_problems

    data = Path(paths.data_root).resolve()
    problems = read_problems(opened, data_root=data, hand_root=paths.hand.root, counts_store=paths.hand.counts_store, sealed=True)
    own = [Path(p).resolve() for p in (paths.scratch, paths.reports_dir)]
    for raw in opened:
        path = Path(raw).resolve()
        if path.is_relative_to(data) and not any(path.is_relative_to(o) for o in own):
            if not path.is_dir() and path.relative_to(data).as_posix() not in decision["inputs"]["files"]:
                problems.append(f"{path.relative_to(data).as_posix()} was opened and is not a listed input")
    return sorted(set(problems))


def listed_problems09(root: Path, store_files_cfg: dict, *, final: bool) -> list[str]:
    """Only listed files, each table with its columns; and, once finished, every listed file."""
    present, problems = store_files(root), []
    for name in present:
        if name not in store_files_cfg:
            problems.append(f"{name} is not on the store's fixed list")
        elif store_files_cfg[name] is not None and next(csv.reader(io.StringIO((Path(root) / name).read_text()))) != list(store_files_cfg[name]):
            problems.append(f"{name}: its columns differ from the fixed list")
    late = () if final else ("checks/verify.json", "manifest.json", "sha256.txt")
    return problems + [f"{name} is missing" for name in store_files_cfg if name not in present and name not in late]


def check_reads_and_outputs(run, _) -> list[str]:
    """10: no split, item table or text opened; only listed files; no config changed; the manifest whole, dirty false."""
    problems = read_scope_problems(run.opened, run.decision, run.paths, run.repo) + listed_problems09(run.root, run.cfg["store_files"], final=False)
    problems += [f"configs/{name} changed during the run" for name, (start, end) in run.configs.items() if start != end]
    manifest = run.manifest
    problems += [f"the manifest lacks {key}" for key in MANIFEST_KEYS if key not in manifest and key not in ("ended", "seconds")]
    if manifest["code"].get("dirty") is not False or not manifest["code"].get("commit"):
        problems.append("the manifest does not say dirty: false with a commit")
    if any(os.path.isabs(name) for name in (*manifest["opened"], *manifest["hashed"])):
        problems.append("the manifest names an absolute path")
    if not all(str((manifest["rehearsal_step09"] or {}).get(k, "TBD")) != "TBD" for k in ("sha256", "commit")):
        problems.append("the manifest lacks the approved rehearsal")
    return problems


CHECKS = (check_inputs, check_copies, check_condition_a, check_condition_b, check_branch, check_section14, check_key_and_tag,
          check_completeness, check_determinism, check_reads_and_outputs)


def run_verify09(run) -> dict:
    """All ten checks, none skipped. A check that raises has failed."""
    from amon.cascade.decision_sources import read_sources

    sources = read_sources(run.paths, run.repo)
    run.decision = json.loads((run.root / "decision.json").read_text())
    out = []
    for number, (name, check) in enumerate(zip(NAMES, CHECKS, strict=True), start=1):
        try:
            problems = check(run, sources)
        except Exception as error:
            problems = [f"the check raised {type(error).__name__}: {error}"]
        out.append({"check": number, "name": name, "pass": not problems, "problems": problems[:20]})
    return {"checks": out, "pass": all(c["pass"] for c in out)}
