"""Stage 08: the blind check (design: The blind check; Verification checks; D1 to D3; T4).

Order: preflight (checks 1 to 7), the marker reports/step08/blind_started_<k>.json, then the reads through
committed_key, committed_labels and load_counts only, the score, a second process that computes it again, verify's
twelve checks, and only then the hash list and the move of handcheck/score/blind<k>/ into place. A failure leaves no
record: the scratch folder and its traceback stay sealed under handcheck/failures/.

Nothing here prints a value. Every line goes through Sink08, every stop file through sealed_payload08, and a refusal
names a check and at most a file. Only two answers leave: kill_criterion_2_fires and tiebreak_round_owed.
"""

from __future__ import annotations

import csv
import fnmatch
import io
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from amon.cascade.counts_store import json_bytes, keys_anywhere, remove_finder_files, store_files
from amon.cascade.handcheck_store import failure_message, write_hash_list
from amon.cascade.score_seal import ROW_COUNTS, Sink08, answer_payload, sealed_payload08
from amon.provenance import git_state, sha256_file

COMPARED = ("sealed/score.json", "sealed/rows.csv", "sealed/inputs.json", "answer.json")
SHIFTS = ("A", "B", "C")
REPORT_NAMES = {"stop_x": "preflight.json", "report": "preflight_report.json", "rehearse": "preflight_rehearse.json"}


class StageError08(RuntimeError):
    """Stage 08 refuses or stops. The message names a check and at most a file, never a value."""

    def __init__(self, check: str, file: str | None = None):
        super().__init__(failure_message(check, file))
        self.check = check


def step08_code(repo: Path) -> list[Path]:
    cascade = Path(repo) / "src" / "amon" / "cascade"
    return sorted([*(Path(repo) / "scripts").glob("08*.py"), *(Path(repo) / "scripts").glob("06b*.py"),
                   *cascade.glob("score_*.py"), *cascade.glob("counts_report*.py")])


def config_hashes(repo: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted((Path(repo) / "configs").glob("*.yaml"))}


# --- the writer and the fixed list ---------------------------------------------------------------------------------


def _listed(name: str, files: dict) -> str | None:
    if name in files:
        return name
    return next((pattern for pattern in files if "*" in pattern and fnmatch.fnmatch(name, pattern)), None)


class RecordWriter:
    """Writes a record's files under `root`, each only if the fixed list names it, CSVs with exactly their columns."""

    def __init__(self, root: Path, files: dict, never):
        self.root, self.files, self.never = Path(root), dict(files), set(never)

    def _path(self, name: str) -> Path:
        if _listed(name, self.files) is None or name == "sha256.txt":
            raise StageError08("outputs_and_manifest", name)
        path = self.root / name
        if path.exists():
            raise StageError08("outputs_and_manifest", name)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def bytes(self, name: str, data: bytes) -> Path:
        columns = self.files.get(_listed(name, self.files))
        if name.endswith(".csv") and columns is not None and next(csv.reader(io.StringIO(data.decode()))) != list(columns):
            raise StageError08("outputs_and_manifest", name)
        if name.endswith(".json"):
            payload = json.loads(data)
            if keys_anywhere(payload) & self.never:
                raise StageError08("outputs_and_manifest", name)
        path = self._path(name)
        path.write_bytes(data)
        return path

    def json(self, name: str, payload) -> Path:
        return self.bytes(name, json_bytes(payload))


def listed_problems08(root: Path, files: dict, never) -> list[str]:
    """Every file is on the fixed list with its columns, no JSON holds a barred key, and nothing listed is missing."""
    root, problems = Path(root), []
    present = store_files(root)
    for name in present:
        pattern = _listed(name, files)
        if pattern is None:
            problems.append(f"{name} is not on the fixed list")
        elif name.endswith(".csv") and files[pattern] is not None and next(csv.reader(io.StringIO((root / name).read_text()))) != list(files[pattern]):
            problems.append(f"{name}: its columns differ from the fixed list")
        elif name.endswith(".json") and keys_anywhere(json.loads((root / name).read_text())) & set(never):
            problems.append(f"{name}: a barred key")
    problems += [f"{name} is missing" for name in files if "*" not in name and name not in present]
    return problems


# --- preflight -------------------------------------------------------------------------------------------------------


def check_tree08(repo: Path, paths, state: dict) -> dict:
    """Check 1: a clean tree; no output under processed/, raw/, prereg/ or the repo; no step 08 code writes a config."""
    from amon.cache.preflight import _result, check_tree_and_outputs
    from amon.cascade.counts_preflight import WRITES_CONFIG
    from amon.cascade.score_config import score_path_problems

    base = check_tree_and_outputs(repo, [*paths.outputs(), paths.failures], paths.data_root, state=state)
    problems = list(base["problems"]) + score_path_problems(paths, repo)
    problems += [f"{p.name} writes a config" for p in step08_code(repo) if WRITES_CONFIG.search(p.read_text())]
    return _result(1, "tree_and_outputs", problems)


def check_tag08(repo: Path) -> dict:
    """Check 2: the tag's files unchanged and every later file under prereg/ a dated amendment (step 06's check, I-72)."""
    from amon.cache.preflight import _result, check_prereg

    return _result(2, "prereg_and_amendments", list(check_prereg(repo)["problems"]))


def found_amendments(repo: Path, cfg: dict) -> dict:
    """The rubric addendum, the step 07 rules and the step 08 rules at HEAD (path, commit, text), or None each."""
    from amon.cascade.handcheck_amend import committed
    from amon.cascade.score_amend import committed08

    return {"rubric": committed(repo, cfg, "rubric"), "rules07": committed(repo, cfg, "rules"),
            "rules08": committed08(repo, cfg, "rules")}


def check_rules08(repo: Path, cfg: dict, gate: dict) -> tuple[dict, dict]:
    """Check 3: the step 07 rules, the rubric addendum and the step 08 rules at HEAD; the config matches them and memo
    sections 10 and 11."""
    from amon.cache.config import MEMO_PATH, tagged_file
    from amon.cache.preflight import _result
    from amon.cascade.handcheck_amend import rubric_problems
    from amon.cascade.handcheck_config import handcheck_config_problems, rules_problems
    from amon.cascade.score_amend import rules08_text_problems
    from amon.cascade.score_config import rules08_problems, score_config_problems

    try:
        found = found_amendments(repo, cfg)
    except RuntimeError:
        return _result(3, "rules_and_config", ["more than one rubric addendum or rules amendment at HEAD"]), {}
    text = {k: (v or {}).get("text") for k, v in found.items()}
    problems = rubric_problems(text["rubric"], cfg) + rules_problems(cfg, text["rules07"])
    problems += rules08_problems(cfg, text["rules08"]) + (rules08_text_problems(text["rules08"]) if text["rules08"] else [])
    try:
        memo = tagged_file(MEMO_PATH, repo)
        problems += handcheck_config_problems(cfg, gate, memo) + score_config_problems(cfg, gate, memo)
    except RuntimeError:
        problems.append("the memo does not state the hand check and (b) as expected")
    return _result(3, "rules_and_config", sorted(set(problems))), found


def check_counts08(repo: Path, paths) -> tuple[dict, object]:
    """Check 4: load_counts succeeds and condition (a) passed. No item table is opened."""
    from amon.cache.preflight import _result
    from amon.cascade.counts_store import load_counts

    try:
        counts = load_counts(paths.hand.counts_store, repo=repo)
    except Exception:
        return _result(4, "counts_and_condition_a", ["load_counts refused"]), None
    if not counts.condition_a_pass:
        return _result(4, "counts_and_condition_a", ["condition (a) failed"]), counts
    return _result(4, "counts_and_condition_a", []), counts


def check_labels08(repo: Path, cfg: dict, paths, log=None) -> tuple[dict, int]:
    """Check 5: the drawn rounds are 1 to k and labels_committed holds for each. Returns (result, k)."""
    from amon.cache.preflight import _result
    from amon.cascade.handcheck_labels import drawn_rounds, labels_committed
    from amon.cascade.score_config import max_round

    drawn = drawn_rounds(paths.hand)
    k = len(drawn)
    problems = [] if k and drawn == list(range(1, k + 1)) and k <= max_round(cfg) else ["the drawn rounds are not 1 to k"]
    for n in drawn:
        ok = labels_committed(n, repo=repo, cfg=cfg, paths=paths.hand)
        if log is not None and 1 <= n <= 4:
            log(f"labels_committed({n}): {'true' if ok else 'false'}")
        if not ok:
            problems.append(f"round {n}: labels_committed is false")
    return _result(5, "labels_committed", problems), k


def check_rehearsal08(repo: Path, cfg: dict, paths, head: str) -> dict:
    """Check 6: rehearsal_step08 is set, reports/step08/rehearsal.json hashes to it, and no code changed since its
    commit, the block's own lines excepted (D11)."""
    from amon.cache.preflight import _result
    from amon.cascade.handcheck_preflight import code_changes_since

    block = cfg.get("rehearsal_step08") or {}
    if str(block.get("sha256")) in ("TBD", "None", "") or str(block.get("commit")) in ("TBD", "None", ""):
        return _result(6, "approved_rehearsal", ["the rehearsal_step08 block is TBD"])
    problems = []
    report = paths.reports_dir / "rehearsal.json"
    if not report.is_file() or sha256_file(report) != block["sha256"]:
        problems.append("rehearsal.json does not hash to the approved SHA-256")
    problems += code_changes_since(repo, str(block["commit"]), head)
    return _result(6, "approved_rehearsal", problems)


def check_fresh08(paths, k: int) -> dict:
    """Check 7: neither blind<k>/, its scratch folder nor its marker exists, and no later record exists."""
    from amon.cache.preflight import _result

    problems = [f"{what} exists; a rerun needs a dated amendment" for path, what in
                ((paths.blind_dir(k), "the record"), (paths.scratch(k), "the scratch folder"), (paths.marker(k), "the marker"))
                if path.exists()]
    if any(paths.blind_dir(j).exists() for j in range(k + 1, 6)):
        problems.append("a later record exists")
    return _result(7, "fresh_record", problems)


def run_preflight08(*, repo: Path, paths, cfg: dict, gate: dict, stage: str, state: dict | None = None,
                    log=print) -> tuple[dict, dict]:
    """At "stop_x" every check runs and is reported (check 3 waits for the step 08 rules amendment, check 6 for the
    approved rehearsal). At "blind" checks 1 to 7 must pass, the first failure stops it. At "report" checks 1 to 5
    must pass. At "rehearse" checks 1 to 3 must pass, and no real store is opened. The report goes to reports/step08/; problems only to the sealed copy under handcheck/failures/."""
    from amon.cache.preflight import PreflightError, check_tree_and_outputs

    if stage not in ("stop_x", "blind", "report", "rehearse"):
        raise ValueError("unknown preflight stage")
    state = state or git_state(repo)
    started = datetime.now(timezone.utc).isoformat()
    checks, got = [], {"amendments": {}}

    def finish(passed: bool, name: str) -> dict:
        report = sealed_payload08({"stage": "preflight", "commit": state.get("commit") or "0000000",
                                   "code_dirty": bool(state.get("dirty")), "pass": passed,
                                   "checks": [{"check": c["check"], "name": c["name"], "pass": c["pass"]} for c in checks],
                                   "started": started, "amendments": dict(got["amendments"])})
        if not check_tree_and_outputs(repo, [paths.reports_dir, paths.failures], paths.data_root, state={"commit": "-", "dirty": False})["problems"]:
            paths.reports_dir.mkdir(parents=True, exist_ok=True)
            (paths.reports_dir / name).write_bytes(json_bytes(report))
            paths.failures.mkdir(parents=True, exist_ok=True)
            (paths.failures / f"preflight08_{name.removesuffix('.json')}_problems.json").write_bytes(json_bytes(
                {"checks": [{"check": c["check"], "name": c["name"], "problems": c.get("problems", [])} for c in checks]}))
        return report

    name = REPORT_NAMES.get(stage, "preflight_blind.json")

    def need(result: dict) -> None:
        checks.append(result)
        log(f"check {result['check']} {result['name']}: {'pass' if result['pass'] else 'FAIL'}")
        if not result["pass"] and stage != "stop_x":
            report = finish(False, name)
            error = PreflightError(f"check {result['name']} failed")
            error.report, error.check = report, result["name"]
            raise error

    need(check_tree08(repo, paths, state))
    need(check_tag08(repo))
    result, found = check_rules08(repo, cfg, gate)
    got["amendments"].update({k: (v or {}).get("commit") for k, v in found.items()})
    got["amendment_files"] = found
    need(result)
    if stage == "rehearse":                 # the rehearsal opens no real store: checks 1 to 3 only (T10)
        return finish(all(c["pass"] for c in checks), name), got
    result, counts = check_counts08(repo, paths)
    got["counts"] = counts
    if counts is not None:
        got["amendments"]["step06_counts"] = counts.amendment["commit"]
    need(result)
    result, k = check_labels08(repo, cfg, paths, log)
    got["k"] = k
    if stage == "blind":
        name = f"preflight_blind{k}.json"
    need(result)
    if stage in ("stop_x", "blind"):
        need(check_rehearsal08(repo, cfg, paths, state.get("commit") or "HEAD"))
        need(check_fresh08(paths, max(k, 1)))
    report = finish(all(c["pass"] for c in checks), name)
    return report, got


# --- the record ----------------------------------------------------------------------------------------------------


def rows_csv(rows: list[dict], columns: list[str]) -> bytes:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    for row in sorted(rows, key=lambda r: (int(r["round"]), r["hc_id"])):
        writer.writerow(["true" if row[c] is True else "false" if row[c] is False else row[c] for c in columns])
    return out.getvalue().encode()


def compute_record(*, repo: Path, cfg: dict, paths, k: int, counts) -> tuple[dict[str, bytes], dict]:
    """Every compared file of blind<k>, from the gated readers only. Returns (files, facts)."""
    from amon.cascade.handcheck_labels import committed_key, committed_labels
    from amon.cascade.score_compute import join_rows, score, to_json

    rounds, entries, allocations = {}, {}, {}
    for n in range(1, int(k) + 1):
        key = committed_key(n, repo=repo, cfg=cfg, paths=paths.hand)
        labels = committed_labels(n, repo=repo, cfg=cfg, paths=paths.hand)
        rounds[n] = {"key": key["rows"], "labels": labels["labels"], "guesses": labels["guesses"]}
        allocations[n] = key["allocation"]
        entries[str(n)] = {"key_sha256": key["key_sha256"], "sheet_sha256": key["sheet_sha256"],
                           "store_sha256_txt": key["store_sha256_txt"], "draw_commit": key["draw_commit"],
                           "labels_commit": labels["commit"], "labels_path": labels["path"],
                           "labels_sha256": labels["labels_sha256"], "guess_sha256": labels["guess_sha256"]}
    rows = join_rows(rounds)
    counts_json = {s: counts.json(f"counts_{s}.json") for s in SHIFTS}
    result = score(rows, counts_json, cfg)
    found = found_amendments(repo, cfg)
    inputs = {"rounds_covered": list(range(1, int(k) + 1)), "rounds": entries,
              "counts": {"pin": counts.amendment["sha256"], "amendment_commit": counts.amendment["commit"],
                         "files": {f"counts_{s}.json": sha256_file(Path(counts.root) / f"counts_{s}.json") for s in SHIFTS}},
              "config_sha256": __import__("hashlib").sha256(json_bytes(cfg)).hexdigest(),
              "amendments": {key: (v or {}).get("commit") for key, v in found.items()}}
    files = {"sealed/score.json": json_bytes(to_json(result)),
             "sealed/rows.csv": rows_csv(rows, list(cfg["score"]["blind_files"]["sealed/rows.csv"])),
             "sealed/inputs.json": json_bytes(inputs),
             "answer.json": json_bytes(answer_payload(result["answer"]))}
    return files, {"rows": rows, "result": result, "allocations": allocations, "counts_json": counts_json, "inputs": inputs}


def twin_main(spec_path: str, out: str) -> None:
    """The second process: it opens the inputs again through the same readers and writes the same files."""
    from amon.cascade.counts_store import load_counts
    from amon.cascade.score_reads import ReadAudit

    spec = pickle.loads(Path(spec_path).read_bytes())
    with ReadAudit() as audit:
        counts = load_counts(spec["paths"].hand.counts_store, repo=spec["repo"])
        files, _ = compute_record(repo=spec["repo"], cfg=spec["cfg"], paths=spec["paths"], k=spec["k"], counts=counts)
    root = Path(out)
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    (root / "facts.json").write_text(json.dumps({"pid": os.getpid(), "opened": audit.paths(), "hashed": audit.paths("hash")}))


def run_twin(spec: dict, folder: Path) -> dict:
    folder.mkdir(parents=True)
    (folder / "spec.pkl").write_bytes(pickle.dumps(spec))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    code = "import sys; from amon.cascade.score_stage import twin_main; twin_main(sys.argv[1], sys.argv[2])"
    done = subprocess.run([sys.executable, "-c", code, str(folder / "spec.pkl"), str(folder / "out")], env=env,
                          capture_output=True, text=True)
    if done.returncode != 0:
        (folder / "stderr.txt").write_text(done.stderr or "")        # sealed with the folder: never printed
        raise StageError08("determinism")
    return json.loads((folder / "out" / "facts.json").read_text())


# --- the run -------------------------------------------------------------------------------------------------------


def sealed_failure(paths, command: str, error: BaseException) -> Path:
    paths.failures.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = paths.failures / f"stage08_{command}_traceback_{stamp}.txt"
    path.write_text("".join(traceback.format_exception(error)))
    return path


def guarded08(command: str, body, *, paths, **kwargs):
    """A StageError08 or PreflightError keeps its check name. Any other error is sealed with its traceback and replaced
    by one naming only "stage_error" and the file."""
    from amon.cache.preflight import PreflightError

    try:
        return body(paths=paths, **kwargs)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:
        path = sealed_failure(paths, command, error)
        if isinstance(error, StageError08):
            raise
        if isinstance(error, PreflightError):
            raise StageError08(getattr(error, "check", None) or "preflight") from None
        raise StageError08("stage_error", f"failures/{path.name}") from None


def run_blind(*, repo: Path, paths, cfg: dict, gate: dict, state: dict | None = None, sink=None, twin=None) -> dict:
    """One blind run over every drawn round. `twin` replaces the second process only in tests."""
    sink = sink or Sink08(paths.reports_dir / "blind.log")
    return guarded08("blind", _run_blind, paths=paths, repo=repo, cfg=cfg, gate=gate, state=state, sink=sink,
                     twin=twin or run_twin)


def _run_blind(*, repo: Path, paths, cfg: dict, gate: dict, state: dict | None, sink, twin) -> dict:
    from amon.cascade import score_verify
    from amon.cascade.score_amend import blind_draft
    from amon.cascade.score_reads import ReadAudit

    started, clock = datetime.now(timezone.utc), time.perf_counter()
    state = state or git_state(repo)
    configs_start = config_hashes(repo)
    laps: dict = {}
    since = [clock]

    def lap(name: str) -> None:
        now = time.perf_counter()
        laps[name] = round(now - since[0], 2)
        since[0] = now
        sink(f"lap {name}: {laps[name]} s")

    sink("blind: start")
    preflight, got = run_preflight08(repo=repo, paths=paths, cfg=cfg, gate=gate, stage="blind", state=state, log=sink)
    k = int(got["k"])
    got["gate"] = gate
    lap("preflight")
    marker = paths.marker(k)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(json_bytes({"commit": state["commit"], "started": started.isoformat(), "pid": os.getpid(),
                                   "rounds_covered": list(range(1, k + 1)),
                                   "note": "written before the first key is opened; a rerun needs a dated amendment"}))
    sink(f"wrote {marker.name}")
    scratch = paths.scratch(k)
    root = scratch / f"blind{k}"
    with ReadAudit() as audit:
        files, facts = compute_record(repo=repo, cfg=cfg, paths=paths, k=k, counts=got["counts"])
    lap("score")
    blind_files, never = cfg["score"]["blind_files"], cfg["score"]["never_in_json"]
    writer = RecordWriter(root, blind_files, never)
    for name in COMPARED:
        writer.bytes(name, files[name])
    twin_facts = twin({"repo": Path(repo), "cfg": cfg, "paths": paths, "k": k}, scratch / "twin")
    equal = all((root / name).read_bytes() == (scratch / "twin" / "out" / name).read_bytes() for name in COMPARED)
    writer.json("sealed/checks/determinism.json", {"pids": [os.getpid(), twin_facts["pid"]], "same_bytes": equal,
                                                   "files": list(COMPARED)})
    lap("second_process")
    block = cfg.get("rehearsal_step08") or {}
    rehearsal = {"sha256": block.get("sha256"), "commit": block.get("commit")}
    amendments = {"rubric": got["amendments"].get("rubric"), "rules07": got["amendments"].get("rules07"),
                  "rules08": got["amendments"].get("rules08"), "step06_counts": got["amendments"].get("step06_counts"),
                  **{f"labels_{n}": facts["inputs"]["rounds"][str(n)]["labels_commit"] for n in range(1, k + 1)},
                  **{f"draw_{n}": facts["inputs"]["rounds"][str(n)]["draw_commit"] for n in range(1, k + 1)}}
    opened = sorted({*audit.paths(), *twin_facts["opened"]})
    hashed = sorted({*audit.paths("hash"), *twin_facts.get("hashed", [])})
    manifest = {"code": {"commit": state["commit"], "dirty": state["dirty"]}, "rehearsal_step08": rehearsal,
                "amendments": amendments, "inputs": facts["inputs"], "machine": {"platform": platform.platform(),
                "python": platform.python_version()}, "started": started.isoformat(),
                "opened": [os.path.relpath(p, paths.data_root) for p in opened],
                "hashed": [os.path.relpath(p, paths.data_root) for p in hashed], "timings": dict(laps)}
    draft = {"stage": "blind", "commit": state["commit"], "code_dirty": bool(state["dirty"]),
             "rounds_covered": list(range(1, k + 1)), "marker": marker.name,
             "rehearsal_sha256": rehearsal["sha256"] if rehearsal["sha256"] not in (None, "TBD") else None,
             "rehearsed_commit": rehearsal["commit"] if rehearsal["commit"] not in (None, "TBD") else None,
             "amendments": amendments, "started": started.isoformat(),
             "rows": {str(n): ROW_COUNTS[n] for n in range(1, k + 1)}}
    configs = {name: (configs_start.get(name), digest) for name, digest in config_hashes(repo).items()}
    summary = score_verify.run_verify08(
        k=k, facts=facts, cfg=cfg, repo=repo, paths=paths, preflight=preflight, state=state, got=got,
        sink_lines=list(sink.lines), stop_draft=draft, opened=opened, twin_equal=equal, configs=configs, root=root,
        manifest=manifest)
    lap("verify")
    manifest.update(ended=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter() - clock, 1),
                    timings=dict(laps))
    writer.json("sealed/manifest.json", manifest)
    writer.json("sealed/checks/verify.json", summary)
    for check in summary["checks"]:
        sink(f"check {check['check']} {check['name']}: {'pass' if check['pass'] else 'FAIL'}")
    stop = {**draft, "checks": [{"check": c["check"], "name": c["name"], "pass": c["pass"]} for c in summary["checks"]],
            "pass": summary["pass"], "failed_checks": [c["name"] for c in summary["checks"] if not c["pass"]],
            "timings": dict(laps), "machine": {"platform": platform.platform(), "python": platform.python_version()}}
    if summary["pass"]:
        remove_finder_files(root)
        digest = write_hash_list(root)
        answer = json.loads((root / "answer.json").read_text())
        shutil.rmtree(scratch / "twin")
        if paths.blind_dir(k).exists():
            raise StageError08("fresh_record")
        paths.blind_dir(k).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(root), str(paths.blind_dir(k)))
        scratch.rmdir()
        stop.update(answer=answer, hashes={"sha256.txt": digest, "answer.json": sha256_file(paths.blind_dir(k) / "answer.json")})
        draft_name = f"amendment_blind{k}_draft.md"
        (paths.reports_dir / draft_name).write_text(blind_draft(k, digest, answer, state["commit"], facts["inputs"]))
        sink(f"wrote {draft_name}")
    else:
        paths.failures.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        shutil.move(str(scratch), str(paths.failures / f"scratch_blind{k}_{stamp}"))
    stop.update(ended=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter() - clock, 1))
    sealed_payload08(stop)
    (paths.reports_dir / f"stop_z{k}.json").write_bytes(json_bytes(stop))
    sink(f"wrote stop_z{k}.json")
    (paths.reports_dir / f"stop_z{k}.md").write_text(stop_md(stop, k))
    sink(f"wrote stop_z{k}.md")
    if not summary["pass"]:
        raise StageError08("verify", f"stop_z{k}.json")
    sink(f"rounds covered: {', '.join(str(n) for n in range(1, k + 1))}")
    for n in range(1, k + 1):
        sink(f"rows: {ROW_COUNTS[n]}")
    for name in ("kill_criterion_2_fires", "tiebreak_round_owed"):
        sink(f"{name}: {'true' if stop['answer'][name] else 'false'}")
    for name, digest in stop["hashes"].items():
        sink(f"{name} SHA-256: {digest}")
    sink(f"STOP Z{k}: see stop_z{k}.md")
    return stop


def stop_md(stop: dict, k: int) -> str:
    """STOP Z<k>'s note for Ryu: pass or fail per check, the two answers, hashes and the pin's draft. Built only from the
    sealed stop file's allowlisted fields."""
    lines = [f"# STOP Z{k}: blind check, rounds {', '.join(str(n) for n in stop['rounds_covered'])}", "",
             f"- Commit `{stop['commit']}`, dirty: {str(stop['code_dirty']).lower()}.",
             f"- Verify: {'pass' if stop['pass'] else 'FAIL'}.", ""]
    lines += ["| Check | Name | Result |", "| --- | --- | --- |"]
    lines += [f"| {c['check']} | {c['name']} | {'pass' if c['pass'] else 'FAIL'} |" for c in stop["checks"]]
    if stop["pass"]:
        answer = stop["answer"]
        lines += ["", "## The two answers", "",
                  f"- kill_criterion_2_fires: {str(answer['kill_criterion_2_fires']).lower()}",
                  f"- tiebreak_round_owed: {str(answer['tiebreak_round_owed']).lower()}", "", "## Hashes", ""]
        lines += [f"- `{name}`: `{digest}`" for name, digest in stop["hashes"].items()]
        lines += ["", f"The pin's draft is `amendment_blind{k}_draft.md`. The readers ignore the record until Ryu "
                      f"commits it as `prereg/amendments/<date>-step08-blind{k}.md`."]
    else:
        lines += ["", "No record was kept. The failed checks are named above; their values stay sealed under "
                      "`handcheck/failures/`."]
    return "\n".join(lines) + "\n"
