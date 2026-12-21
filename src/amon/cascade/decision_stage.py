"""Stage 09: the preflight, the one decide run and its second process (design: Preflight, rehearsal and verification;
T5). The seal is open, so a refusal may name the values that disagree. It never holds item text: no text is opened.

Order of decide: preflight (seven checks, the first failure stops), the inputs, decision.json and its tables in a
scratch folder, a second process that writes them again, the report, verify's ten checks, the hash list, and only then
the move into place. A failure leaves no store: the scratch folder goes to reports/step09/failures/.
"""

from __future__ import annotations

import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from amon.cascade.counts_store import json_bytes, remove_finder_files, write_hash_list
from amon.cascade.decision_config import CONFIG, step09_code, store_name
from amon.provenance import git_state, sha256_file

COMMANDS = ("preflight", "rehearse", "decide")
WAITING = {3: "the step 09 rules amendment", 6: "the approved rehearsal"}
UNSET = ("TBD", "None", "")


class StageError09(RuntimeError):
    """Stage 09 refuses or stops. The message names the check and what it found."""

    def __init__(self, check: str, problems=()):
        super().__init__(f"check {check} failed" + (": " + "; ".join(problems) if problems else ""))
        self.check, self.problems = check, list(problems)


def _check(number: int, name: str, problems: list[str], waiting: str | None = None) -> dict:
    status = "fail" if problems else "waiting" if waiting else "pass"
    return {"check": number, "name": name, "status": status, "problems": problems[:20], **({"waits_for": waiting} if waiting and not problems else {})}


# --- preflight -----------------------------------------------------------------------------------------------------


def check_tree09(repo: Path, paths, state: dict) -> dict:
    from amon.cache.preflight import check_tree_and_outputs
    from amon.cascade.counts_preflight import WRITES_CONFIG
    from amon.cascade.decision_config import decision_path_problems

    problems = list(check_tree_and_outputs(repo, paths.outputs(), paths.data_root, state=state)["problems"])
    problems += decision_path_problems(paths, repo)
    problems += [f"{p.name} writes a config" for p in step09_code(repo) if WRITES_CONFIG.search(p.read_text())]
    return _check(1, "tree_and_outputs", problems)


def check_tag09(repo: Path) -> dict:
    """I-72: step 06's check, which passes with dated amendments and refuses anything else under prereg/."""
    from amon.cascade.counts_preflight import check_prereg_and_amendments

    return _check(2, "tag_and_amendments", list(check_prereg_and_amendments(repo, "run")[0]["problems"]))


def check_rules09(repo: Path, cfg: dict, gate: dict, hand_cfg: dict, *, may_wait: bool) -> dict:
    from amon.cache.config import MEMO_PATH, tagged_file
    from amon.cascade.decision_amend import committed09
    from amon.cascade.decision_config import decision_config_problems, rules09_problems

    try:
        problems = decision_config_problems(cfg, gate, hand_cfg, tagged_file(MEMO_PATH, repo))
        rules = committed09(repo, cfg, "rules")
    except RuntimeError as error:
        return _check(3, "rules_and_config", [str(error)])
    if rules is None and may_wait:
        return _check(3, "rules_and_config", problems, WAITING[3])
    return _check(3, "rules_and_config", problems + rules09_problems(cfg, (rules or {}).get("text")))


def check_counts09(repo: Path, hand_cfg: dict, paths) -> dict:
    from amon.cascade.counts_store import load_counts
    from amon.cascade.handcheck_labels import counts_unsealed

    if not counts_unsealed(repo=repo, cfg=hand_cfg, paths=paths.hand):
        return _check(4, "seal_and_counts", ["counts_unsealed() is false"])
    try:
        manifest = load_counts(paths.hand.counts_store, repo=repo).json("manifest.json")
    except (RuntimeError, OSError, KeyError) as error:
        return _check(4, "seal_and_counts", [f"load_counts: {error}"])
    clean = manifest["commits"].get("code_dirty") is False
    return _check(4, "seal_and_counts", [] if clean else ["the counts manifest does not say code_dirty: false"])


def check_results09(repo: Path, cfg: dict, hand_cfg: dict, paths) -> dict:
    from amon.cascade.decision_inputs import InputsError, load_results

    try:
        _, record = load_results(repo=repo, cfg=cfg, hand_cfg=hand_cfg, paths=paths)
    except (InputsError, OSError, KeyError) as error:
        return _check(5, "step08_results", [str(error)])
    owed = record["score"]["owed"]
    return _check(5, "step08_results", [f"the pinned blind record still owes a tie-break round ({', '.join(owed)})"] if owed else [])


def changes_since(repo: Path, commit: str, head: str) -> list[str]:
    """What changed under src/, scripts/ or configs/ since the rehearsed commit, the rehearsal_step09 block's two values
    excepted."""
    import re

    from amon.cache.preflight import _git

    changed = _git(["diff", "--name-only", commit, head, "--", "src", "scripts", "configs"], repo)
    if changed.returncode != 0:
        return ["git diff against the rehearsed commit failed"]
    names = changed.stdout.split()
    problems = [f"{name} changed since the rehearsed commit" for name in names if name != CONFIG]
    if CONFIG in names:
        def outside_block(ref: str) -> str:
            text = _git(["show", f"{ref}:{CONFIG}"], repo).stdout
            before, block, rest = text.partition("\nrehearsal_step09:\n")
            return before + block + re.sub(r"^  (sha256|commit): \S+$", r"  \1:", rest, flags=re.M)

        if outside_block(commit) != outside_block(head):
            problems.append(f"{CONFIG} changed beyond the rehearsal_step09 block")
    return problems


def check_rehearsal09(repo: Path, cfg: dict, paths, head: str, *, may_wait: bool) -> dict:
    block = cfg.get("rehearsal_step09") or {}
    if any(str(block.get(key)) in UNSET for key in ("sha256", "commit")):
        return _check(6, "approved_rehearsal", [], WAITING[6]) if may_wait else \
            _check(6, "approved_rehearsal", ["the rehearsal_step09 block is TBD"])
    report = paths.reports_dir / "rehearsal.json"
    held = report.is_file() and sha256_file(report) == block["sha256"]
    problems = [] if held else ["rehearsal.json does not hash to the approved SHA-256"]
    return _check(6, "approved_rehearsal", problems + changes_since(repo, str(block["commit"]), head))


def check_fresh09(paths) -> dict:
    problems = [f"{path.name} exists; the store is written once" for path in (paths.store, paths.scratch, paths.report) if path.exists()]
    return _check(7, "fresh_store", problems)


def run_preflight09(*, repo: Path, paths, cfg: dict, gate: dict, hand_cfg: dict, stage: str, state: dict | None = None,
                    log=print) -> dict:
    """At "preflight" every check runs and is reported: 3 and 6 may wait. At "decide" all seven must pass, and at
    "rehearse" checks 1 to 3 (it opens no real store); the first failure stops the run."""
    if stage not in COMMANDS:
        raise ValueError("unknown stage")
    state, may_wait, checks = state or git_state(repo), stage == "preflight", []
    steps = [lambda: check_tree09(repo, paths, state), lambda: check_tag09(repo),
             lambda: check_rules09(repo, cfg, gate, hand_cfg, may_wait=may_wait)]
    if stage != "rehearse":
        steps += [lambda: check_counts09(repo, hand_cfg, paths), lambda: check_results09(repo, cfg, hand_cfg, paths),
                  lambda: check_rehearsal09(repo, cfg, paths, state.get("commit") or "HEAD", may_wait=may_wait), lambda: check_fresh09(paths)]
    for step in steps:
        checks.append(step())
        log(f"check {checks[-1]['check']} {checks[-1]['name']}: {checks[-1]['status']}")
        if checks[-1]["status"] == "fail" and stage != "preflight":
            break
    report = {"stage": stage, "commit": state.get("commit"), "dirty": state.get("dirty"),
              "pass": all(c["status"] == "pass" for c in checks), "failed": [c["check"] for c in checks if c["status"] == "fail"],
              "waiting": [c["check"] for c in checks if c["status"] == "waiting"], "checks": checks,
              "written": datetime.now(timezone.utc).isoformat()}
    if checks[0]["status"] == "pass" or not any("resolves" in p for p in checks[0]["problems"]):
        name = "preflight.json" if stage == "preflight" else f"preflight_{stage}.json"
        if stage == "decide" and paths.store.exists():          # the finished run's own preflight_decide.json stays
            name = "preflight_decide_refused.json"
        paths.reports_dir.mkdir(parents=True, exist_ok=True)
        (paths.reports_dir / name).write_bytes(json_bytes(report))
    if report["failed"] and stage != "preflight":
        raise StageError09(checks[-1]["name"], checks[-1]["problems"])
    return report


# --- the second process --------------------------------------------------------------------------------------------


def twin_main(spec_path: str, out: str) -> None:
    """Opens the inputs again and writes the same files."""
    from amon.cascade.decision_build import build_files, write_files
    from amon.cascade.decision_inputs import load_inputs
    from amon.cascade.score_reads import ReadAudit

    spec = pickle.loads(Path(spec_path).read_bytes())
    with ReadAudit() as audit:
        files = build_files(load_inputs(**spec))
    write_files(Path(out) / "store", files, spec["cfg"]["store_files"], spec["cfg"]["decision_keys"])
    (Path(out) / "facts.json").write_text(json.dumps({"pid": os.getpid(), "opened": audit.paths(), "hashed": audit.paths("hash")}))


def run_twin(spec: dict, folder: Path) -> dict:
    folder.mkdir(parents=True)
    (folder / "spec.pkl").write_bytes(pickle.dumps(spec))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    code = "import sys; from amon.cascade.decision_stage import twin_main; twin_main(sys.argv[1], sys.argv[2])"
    done = subprocess.run([sys.executable, "-c", code, str(folder / "spec.pkl"), str(folder / "out")], env=env, capture_output=True, text=True)
    if done.returncode != 0:
        (folder / "stderr.txt").write_text(done.stderr or "")
        raise StageError09("determinism_and_citations", ["the second process failed; see its stderr.txt"])
    return json.loads((folder / "out" / "facts.json").read_text())


# --- the run -------------------------------------------------------------------------------------------------------


def config_hashes(repo: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted((Path(repo) / "configs").glob("*.yaml"))}


def keep_failure(paths, error: BaseException) -> Path | None:
    """Move the scratch folder, if the run got that far, to reports/step09/failures/ with what went wrong."""
    import traceback

    if not paths.scratch.exists():
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = paths.failures / f"scratch_{stamp}"
    paths.failures.mkdir(parents=True, exist_ok=True)
    shutil.move(str(paths.scratch), str(target))
    (target / "error.txt").write_text("".join(traceback.format_exception(error)))
    return target


def run_decide(*, repo: Path, paths, cfg: dict, gate: dict, hand_cfg: dict, state: dict | None = None, twin=None, log=print) -> dict:
    """One decision run. `twin` replaces the second process only in tests."""
    preflight = run_preflight09(repo=repo, paths=paths, cfg=cfg, gate=gate, hand_cfg=hand_cfg, stage="decide", state=state, log=log)
    try:
        return _decide(repo=repo, paths=paths, cfg=cfg, gate=gate, hand_cfg=hand_cfg, state=state or git_state(repo),
                       twin=twin or run_twin, log=log, preflight=preflight)
    except StageError09 as error:
        keep_failure(paths, error)
        raise
    except Exception as error:
        kept = keep_failure(paths, error)
        raise StageError09("decision", [f"{type(error).__name__}: {error}", *([f"see {kept.name}"] if kept else [])]) from error
    except BaseException as error:
        keep_failure(paths, error)
        raise


def _decide(*, repo: Path, paths, cfg: dict, gate: dict, hand_cfg: dict, state: dict, twin, log, preflight: dict) -> dict:
    from amon.cascade.decision_amend import committed09, pin_draft
    from amon.cascade.decision_build import build_files, render_report, write_files
    from amon.cascade.decision_inputs import load_inputs
    from amon.cascade.decision_verify import listed_problems09, run_verify09
    from amon.cascade.score_reads import ReadAudit

    started, clock, laps, since = datetime.now(timezone.utc), time.perf_counter(), {}, [time.perf_counter()]
    configs = config_hashes(repo)

    def lap(name: str) -> None:
        now = time.perf_counter()
        laps[name], since[0] = round(now - since[0], 2), now

    root, spec = paths.scratch / paths.store.name, {"repo": Path(repo), "cfg": cfg, "gate": gate, "hand_cfg": hand_cfg, "paths": paths}
    with ReadAudit() as audit:
        files = build_files(load_inputs(**spec))
    write_files(root, files, cfg["store_files"], cfg["decision_keys"])
    lap("decision")
    other = twin(spec, paths.scratch / "twin")
    out = paths.scratch / "twin" / "out" / "store"
    same = all((out / name).is_file() and (out / name).read_bytes() == (root / name).read_bytes() for name in files)
    facts = {"pids": [os.getpid(), other["pid"]], "same_bytes": same, "files": sorted(files)}
    write_files(root, {"checks/determinism.json": json_bytes(facts)}, cfg["store_files"], cfg["decision_keys"])
    lap("second_process")
    report = render_report(files)
    rules = committed09(repo, cfg, "rules")
    opened = sorted({*audit.paths(), *other["opened"]})
    data = Path(paths.data_root)

    def under(names) -> list[str]:
        """Files under $AMON_DATA and the repo's configs, named without the machine's folders."""
        named = set()
        for name in map(Path, names):
            for base, prefix in ((data, ""), (Path(repo), "repo/")):
                if name.is_relative_to(base):
                    named.add(prefix + name.relative_to(base).as_posix())
                    break
        return sorted(named)

    decision = json.loads(files["decision.json"])
    manifest = {"code": {"commit": state["commit"], "dirty": state["dirty"]}, "rehearsal_step09": dict(cfg["rehearsal_step09"]),
                "amendments": {"rules": rules["commit"], "all": decision["prereg"]["amendments"]},
                "machine": {"platform": platform.platform(), "python": platform.python_version()}, "started": started.isoformat(),
                "opened": under(opened), "hashed": under({*audit.paths("hash"), *other["hashed"]}), "timings": laps,
                "configs": configs, "decision_sha256": sha256_file(root / "decision.json")}
    run = SimpleNamespace(repo=Path(repo), paths=paths, cfg=cfg, gate=gate, hand_cfg=hand_cfg, preflight=preflight, decision=decision,
                          root=root, twin=facts, report=report, opened=opened, manifest=manifest,
                          configs={name: (digest, config_hashes(repo).get(name)) for name, digest in configs.items()})
    summary = run_verify09(run)
    lap("verify")
    for check in summary["checks"]:
        log(f"verify {check['check']} {check['name']}: {'pass' if check['pass'] else 'FAIL'}")
    manifest.update(ended=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter() - clock, 2))
    write_files(root, {"checks/verify.json": json_bytes(summary), "manifest.json": json_bytes(manifest)}, cfg["store_files"], cfg["decision_keys"])
    if not summary["pass"]:
        failed = [c for c in summary["checks"] if not c["pass"]]
        raise StageError09("verify", [f"{c['name']}: {'; '.join(c['problems'][:3])}" for c in failed])
    remove_finder_files(root)
    digest = write_hash_list(root)
    problems = listed_problems09(root, cfg["store_files"], final=True)
    if problems or paths.store.exists() or paths.report.exists():
        raise StageError09("reads_outputs_and_manifest", problems or ["the store appeared during the run"])
    os.rename(root, paths.store)
    shutil.rmtree(paths.scratch)
    paths.report.write_text(report)
    hashes = {"decision.json": sha256_file(paths.store / "decision.json"), "sha256.txt": digest}
    (paths.reports_dir / "amendment_decision_draft.md").write_text(pin_draft(
        cfg, decision, sha256_txt=digest, decision_sha256=hashes["decision.json"], commit=state["commit"],
        rules_commit=rules["commit"], rehearsal=cfg["rehearsal_step09"]))
    log(f"branch: {decision['branch']}; kept shift: {decision['kept_shift']}")
    for name, value in hashes.items():
        log(f"{name} SHA-256: {value}")
    log(f"wrote {store_name(cfg)}/ and {paths.report.name}")
    return {"decision": decision, "hashes": hashes, "verify": summary, "seconds": manifest["seconds"]}


def run_command(command: str, **kw):
    """Script 09's commands. No argument names an input, a shift or a branch."""
    if command == "preflight":
        return run_preflight09(stage="preflight", **kw)
    if command == "decide":
        return run_decide(**kw)
    if command == "rehearse":
        from amon.cascade.decision_rehearsal import rehearse

        return rehearse(**kw)
    raise StageError09("tree_and_outputs", ["unknown command"])
