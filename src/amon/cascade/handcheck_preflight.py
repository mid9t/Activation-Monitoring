"""Step 07 preflight (design T6): refuse unless the tree, the tag, the amendments, the pinned stores and (for the draw)
the approved rehearsal are the accepted ones.

`stage`:
- "stop_t": before Ryu commits the rubric addendum and the rules amendment. Checks 1 to 4 all run and are reported;
  check 3 is expected to fail until he commits them. Check 5 waits.
- "rehearse": checks 1 to 4 must pass. The rehearsal opens no held-out split; check 4 reads pins only.
- "draw": checks 1 to 5 must pass.
- "draw_tiebreak": a tie-break round (rules section 5; step 08's D8, D11), round 2, 3 or 4. Checks 1 to 4; check 5
  compares the code with step 08's rehearsed commit (rehearsal_step08) and requires the round's store, scratch folder
  and marker to be absent; check 6 requires labels_committed for every earlier round.

Check 2 is step 06's amendment-aware tag check (check_prereg), not prereg_matches_tag (I-72). A failure prints only
the check's number and name; its problems go to the sealed report under the hand-check root, never to the terminal.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from amon.cache.preflight import PreflightError, _git, _result, check_prereg, check_tree_and_outputs
from amon.cascade.counts_preflight import WRITES_CONFIG
from amon.provenance import git_state, sha256_file

STAGES = ("stop_t", "rehearse", "draw", "draw_tiebreak")
REPORT_NAMES = {"stop_t": "preflight.json", "rehearse": "preflight_rehearsal.json", "draw": "preflight_draw.json"}
REHEARSAL_KEYS = ("sha256:", "commit:")
CONFIG = "configs/handcheck.yaml"


def report_name(stage: str, round_n: int = 1) -> str:
    return REPORT_NAMES.get(stage) or f"preflight_draw_round{int(round_n)}.json"


def step07_code(repo: Path) -> list[Path]:
    return sorted([*(Path(repo) / "src" / "amon" / "cascade").glob("handcheck_*.py"), *(Path(repo) / "scripts").glob("07*.py")])


def code_changes_since(repo: Path, commit: str, head: str = "HEAD") -> list[str]:
    """What changed under src/, scripts/ or configs/ between the rehearsed commit and `head`, the rehearsal block of
    configs/handcheck.yaml excepted. An empty list means the code is the one rehearsed."""
    changed = _git(["diff", "--name-only", commit, head, "--", "src", "scripts", "configs"], repo)
    if changed.returncode != 0:
        return ["git diff against the rehearsed commit failed"]
    names = changed.stdout.split()
    problems = [f"{name} changed since the rehearsed commit" for name in names if name != CONFIG]
    if CONFIG in names:
        diff = _git(["diff", "-U0", commit, head, "--", CONFIG], repo).stdout
        lines = [line[1:].strip() for line in diff.splitlines() if line[:1] in "+-" and not line.startswith(("+++", "---"))]
        if any(not line.startswith(REHEARSAL_KEYS) for line in lines if line):
            problems.append(f"{CONFIG} changed beyond the rehearsal block")
    return problems


def is_ancestor(repo: Path, older: str, newer: str) -> bool:
    return _git(["merge-base", "--is-ancestor", older, newer], repo).returncode == 0


# --- checks --------------------------------------------------------------------------------------------------------


def check_tree(repo: Path, paths, state: dict) -> dict:
    """Check 1: a clean tree; no output under processed/, raw/, prereg/ or the repo; no step 07 code writes a config."""
    from amon.cascade.handcheck_config import path_problems

    outputs = [*paths.outputs(), paths.marker, *(paths.marker_for(n) for n in (2, 3, 4)),
               *(paths.scratch(n) for n in (1, 2, 3, 4)), paths.failures]
    base = check_tree_and_outputs(repo, outputs, paths.data_root, state=state)
    problems = list(base["problems"]) + path_problems(paths, repo)
    problems += [f"{path.name} writes a config" for path in step07_code(repo) if WRITES_CONFIG.search(path.read_text())]
    return _result(1, "tree_and_outputs", problems, commit=state.get("commit"), dirty=state.get("dirty"))


def check_tag(repo: Path) -> dict:
    """Check 2: the tag's files unchanged, every later file under prereg/ a dated amendment (step 06's check)."""
    base = check_prereg(repo)
    return _result(2, "prereg_and_amendments", list(base["problems"]), tag_commit=base.get("tag_commit"),
                   amendments_added=base.get("amendments_added", []))


def check_rubric_and_rules(repo: Path, cfg: dict, gate: dict) -> tuple[dict, dict]:
    """Check 3: the rubric addendum and the step 07 rules amendment at HEAD, and the config matching them and the
    memo."""
    from amon.cache.config import MEMO_PATH, tagged_file
    from amon.cascade.handcheck_amend import committed, rubric_problems
    from amon.cascade.handcheck_config import handcheck_config_problems, rules_problems

    problems, found = [], {}
    try:
        found["rubric"] = committed(repo, cfg, "rubric")
        found["rules"] = committed(repo, cfg, "rules")
    except RuntimeError:
        problems.append("more than one rubric addendum or rules amendment at HEAD")
        found = {"rubric": None, "rules": None}
    problems += rubric_problems(found["rubric"]["text"] if found.get("rubric") else None, cfg)
    problems += rules_problems(cfg, found["rules"]["text"] if found.get("rules") else None)
    try:
        problems += handcheck_config_problems(cfg, gate, tagged_file(MEMO_PATH, repo))
    except RuntimeError:
        problems.append("the memo does not state the hand-check draw as expected")
    commits = {kind: (value or {}).get("commit") for kind, value in found.items()}
    return _result(3, "rubric_and_rules", problems, commits=commits), found


def check_stores(repo: Path, paths, tcfg: dict, gate: dict) -> tuple[dict, dict]:
    """Check 4: items.parquet and the held-out .ids against memo section 17 as bytes; load_thresholds; load_counts with
    (a) passed; the pool A amendment at HEAD. No row is read."""
    from amon.cache.config import MEMO_PATH, tagged_file
    from amon.cascade.config import threshold_paths
    from amon.cascade.counts_pool import pool_amendment
    from amon.cascade.counts_preflight import memo_bytes_problems
    from amon.cascade.counts_store import load_counts
    from amon.cascade.store import load_thresholds

    problems, got = [], {}
    try:
        found, _ = memo_bytes_problems(tagged_file(MEMO_PATH, repo), paths.processed)
        problems += ["the build differs from memo section 17"] if found else []
    except (OSError, ValueError, KeyError):
        problems.append("the build's files cannot be compared with memo section 17")
    try:
        got["thresholds"] = load_thresholds(threshold_paths(tcfg, paths.data_root).store_dir, repo=repo, gate=gate)
    except Exception:
        problems.append("load_thresholds refused")
    try:
        got["counts"] = load_counts(paths.counts_store, repo=repo)
        if not got["counts"].condition_a_pass:
            problems.append("condition (a) failed: no hand check is drawn")
    except Exception:
        problems.append("load_counts refused")
    try:
        got["pool"] = pool_amendment(repo)
    except Exception:
        got["pool"] = None
    if got.get("pool") is None:
        problems.append("the pool A amendment is not committed at HEAD")
    return _result(4, "thresholds_counts_pool", problems), got


def check_rehearsal(repo: Path, paths, cfg: dict, head: str, round_n: int = 1) -> dict:
    """Check 5, for a draw: the rehearsal block is set, rehearsal.json hashes to it, the code is the one rehearsed,
    and neither the round's store, its scratch folder nor its marker exists. Round 1 checks step 07's rehearsal; a
    tie-break round checks step 08's (rehearsal_step08 and reports/step08/rehearsal.json; step 08's D11)."""
    block = (cfg.get("rehearsal") if int(round_n) == 1 else cfg.get("rehearsal_step08")) or {}
    problems = []
    if str(block.get("sha256")) in ("TBD", "None", "") or str(block.get("commit")) in ("TBD", "None", ""):
        problems.append("the rehearsal block is TBD")
    else:
        report = (paths.reports_dir if int(round_n) == 1 else Path(cfg["score"]["reports_dir"])) / "rehearsal.json"
        if not report.is_file() or sha256_file(report) != block["sha256"]:
            problems.append("rehearsal.json does not hash to the approved SHA-256")
        problems += code_changes_since(repo, str(block["commit"]), head)
    for path, what in ((paths.round_dir(round_n), f"the round {round_n} store"),
                       (paths.scratch(round_n), f"the round {round_n} scratch folder"),
                       (paths.marker_for(round_n), "the marker")):
        if path.exists():
            problems.append(f"{what} exists; a redraw needs a dated amendment")
    return _result(5, "approved_rehearsal", problems)


def check_earlier_labels(repo: Path, paths, cfg: dict, round_n: int) -> dict:
    """Check 6, for a tie-break round: labels_committed holds for every earlier round (step 08's D8)."""
    from amon.cascade.handcheck_labels import labels_committed

    missing = [n for n in range(1, int(round_n)) if not labels_committed(n, repo=repo, cfg=cfg, paths=paths)]
    return _result(6, "earlier_rounds_labelled", [f"round {n}'s labels are not committed" for n in missing])


# --- the run -------------------------------------------------------------------------------------------------------


def run_preflight(*, repo: Path, paths, cfg: dict, tcfg: dict, gate: dict, stage: str, state: dict | None = None,
                  log=print, round_n: int = 1) -> tuple[dict, dict]:
    """Checks in order. At "rehearse" and "draw" the first failure stops it; at "stop_t" every check runs. The report
    (check, name, pass per check) goes to reports/step07/; problems go only to the sealed copy beside the store.
    Returns (report, {"thresholds", "counts", "pool", "amendments"})."""
    from amon.cascade.counts_store import json_bytes
    from amon.cascade.handcheck_store import sealed_payload

    if stage not in STAGES:
        raise ValueError("unknown preflight stage")
    state = state or git_state(repo)
    checks: list[dict] = []
    got: dict = {}
    started = datetime.now(timezone.utc).isoformat()

    def finish(passed: bool) -> dict:
        report = {"stage": stage,
                  "commit": state.get("commit") or "0000000", "code_dirty": bool(state.get("dirty")), "pass": passed,
                  "checks": [{"check": c["check"], "name": c["name"], "pass": c["pass"]} for c in checks],
                  "started": started, "amendments": {k: v for k, v in got.get("amendments", {}).items()}}
        sealed_payload(report)
        if not check_tree_and_outputs(repo, [paths.reports_dir, paths.failures], paths.data_root, state={"commit": "-", "dirty": False})["problems"]:
            paths.reports_dir.mkdir(parents=True, exist_ok=True)
            (paths.reports_dir / report_name(stage, round_n)).write_bytes(json_bytes(report))
            paths.failures.mkdir(parents=True, exist_ok=True)
            (paths.failures / f"preflight_{stage}_problems.json").write_bytes(json_bytes(
                {"checks": [{"check": c["check"], "name": c["name"], "problems": c.get("problems", [])} for c in checks]}))
        return report

    def need(result: dict) -> None:
        checks.append(result)
        log(f"check {result['check']} {result['name']}: {'pass' if result['pass'] else 'FAIL'}")
        if not result["pass"] and stage != "stop_t":
            report = finish(False)
            error = PreflightError(f"check {result['name']} failed")
            error.report = report
            raise error

    need(check_tree(repo, paths, state))
    need(check_tag(repo))
    result, found = check_rubric_and_rules(repo, cfg, gate)
    got["amendments"] = {"rubric": (found.get("rubric") or {}).get("commit"), "rules": (found.get("rules") or {}).get("commit")}
    got["amendment_files"] = found
    need(result)
    result, stores = check_stores(repo, paths, tcfg, gate)
    got.update(stores)
    if got.get("pool"):
        got["amendments"]["pool_a"] = got["pool"]["commit"]
    if got.get("counts") is not None:
        got["amendments"]["step06_counts"] = got["counts"].amendment["commit"]
    need(result)
    if stage in ("draw", "draw_tiebreak"):
        round_n = 1 if stage == "draw" else int(round_n)
        need(check_rehearsal(repo, paths, cfg, state.get("commit") or "HEAD", round_n))
    if stage == "draw_tiebreak":
        need(check_earlier_labels(repo, paths, cfg, round_n))
    report = finish(all(c["pass"] for c in checks))
    return report, got
