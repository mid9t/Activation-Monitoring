"""Stage 09's rehearsal (design: Preflight, rehearsal and verification; T5, T8). Each case builds its own synthetic
study in a sandbox repo, with planted pins and amendments, and runs the real decide command on it, second process
included. No real store is opened. The cases run in parallel processes and are independent of each other.

`rehearse` writes reports/step09/rehearsal.json; Ryu approves it at STOP CC.
"""

from __future__ import annotations

import json
import platform
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from amon.cascade import score_synthetic as syn
from amon.cascade.counts_store import json_bytes
from amon.cascade.decision_config import CONFIG
from amon.cascade.decision_synthetic import (FAIL, FLIP, PASS_ALL, RIGHT_ON, approve09, build_decision_study, rewrite_final,
                                             set_config)

WORKERS = 4
A3 = [{"shift": "A", "count": 3}]
SAME = (1000, 40, 5)


def quiet(_line: str) -> None:
    pass


def decide_on(study, *, approve: bool = True, log=quiet) -> dict:
    """The decide command on a sandbox study, whose own rehearsal block names its HEAD."""
    from amon.cascade.decision_stage import run_command

    if approve:
        approve09(study)
    return run_command("decide", repo=study.repo, paths=study.paths, cfg=study.cfg, gate=study.gate, hand_cfg=study.hand_cfg, log=log)


def need(condition: bool, what: str) -> None:
    if not condition:
        raise AssertionError(what)


def refused(study, check: str, words: str = "", *, approve: bool = True) -> None:
    """decide refuses at this check and leaves no store, no scratch folder and no report."""
    from amon.cascade.decision_stage import StageError09

    try:
        decide_on(study, approve=approve)
    except StageError09 as error:
        need(error.check == check, f"refused at {error.check}, expected {check}: {error}")
        need(words in str(error), f"the refusal does not say {words!r}: {error}")
    else:
        raise AssertionError(f"decide ran; check {check} should have refused")
    left = [p.name for p in (study.paths.store, study.paths.scratch, study.paths.report) if p.exists()]
    need(not left, f"a refused run left {left}")


def expect(study, branch: str, kept: str | None) -> dict:
    made = decide_on(study)
    decision = json.loads((study.paths.store / "decision.json").read_text())
    need((decision["branch"], decision["kept_shift"]) == (branch, kept),
         f"got {decision['branch']} and {decision['kept_shift']}, expected {branch} and {kept}")
    need(made["verify"]["pass"], "verify did not pass")
    need((decision["delta"] is None) == (kept is None) == (decision["kept_F_adj"] is None), "delta or kept_F_adj does not follow the branch")
    need(set(decision["section14"]["shifts"]) == set("ABC"), "the per-shift numbers are missing")
    return decision


# --- the cases -----------------------------------------------------------------------------------------------------


def a_fails(work, repo):
    expect(build_decision_study(work, repo, lower={**RIGHT_ON, "B": False}), "fail_a", None)


def mislabelled_15(work, repo):
    decision = expect(build_decision_study(work, repo, wrong=[{"count": 15}]), "pass", "A")
    need(decision["labels"]["kill_criterion_2"]["k"] == 15, "15 were not mislabelled")


def mislabelled_16(work, repo):
    decision = expect(build_decision_study(work, repo, wrong=[{"count": 16}], exit_name="kill2-decision"), "kill_label_noise", None)
    need(decision["labels"]["kill_criterion_2"]["k"] == 16, "16 were not mislabelled")


def relabel_route_refuses(work, repo):
    refused(build_decision_study(work, repo, wrong=[{"count": 16}], exit_name="relabel-route"), "decision", "relabel route")


def no_shift_passes(work, repo):
    expect(build_decision_study(work, repo, counts=dict.fromkeys("ABC", FAIL)), "fail_b", None)


def kept_a(work, repo):
    expect(build_decision_study(work, repo), "pass", "A")


def kept_b(work, repo):
    expect(build_decision_study(work, repo, counts={**PASS_ALL, "B": (5000, 200, 40)}), "pass", "B")


def kept_c(work, repo):
    expect(build_decision_study(work, repo, counts={**PASS_ALL, "C": (5000, 200, 40)}), "pass", "C")


def b_kept_at_its_smaller_set(work, repo):
    """B passes both sets. Its pooled F_adj is above A's and its own set's is below, so A is kept."""
    decision = expect(build_decision_study(work, repo, counts={"A": (999, 40, 5), "B": SAME, "C": FAIL},
                                           wrong=[{"part": "b_supplement", "shift": "B", "count": 2}]), "pass", "A")
    row = decision["condition_b"]["shifts"]["B"]
    need(row["verdict_b"] is True and row["sets"]["pooled"]["point"]["F_adj"]["exact"] == "1000/1", "B's pooled set is not as planted")
    need(row["kept_F_adj"] == row["sets"]["own_B"]["point"]["F_adj"] and row["kept_F_adj"]["value"] < 999, "B is not at its own set")


def b_fails_only_its_own_set(work, repo):
    """B passes pooled, with the largest F, and fails on its own set: it is never kept."""
    decision = expect(build_decision_study(work, repo, counts={"A": (260, 10, 5), "B": (300, 0, 300), "C": FAIL},
                                           wrong=[{"shift": "B", "count": 2}, {"part": "b_supplement", "shift": "B", "count": 99}]),
                      "pass", "A")
    row = decision["condition_b"]["shifts"]["B"]
    need(row["sets"]["pooled"]["point"]["pass"] and not row["sets"]["own_B"]["point"]["pass"] and row["verdict_b"] is False,
         "B does not fail on its own set alone")


def tie_of_two(work, repo):
    expect(build_decision_study(work, repo, counts={"A": FAIL, "B": SAME, "C": SAME}), "pass", "C")


def tie_of_three(work, repo):
    expect(build_decision_study(work, repo, counts=dict.fromkeys("ABC", SAME)), "pass", "A")


def two_fractions_one_double(work, repo):
    big = 2**53
    decision = expect(build_decision_study(work, repo, counts={"A": (big, 40, 5), "B": FAIL, "C": (big + 1, 40, 5)}), "pass", "C")
    rows = decision["condition_b"]["shifts"]
    need(rows["A"]["kept_F_adj"]["value"] == rows["C"]["kept_F_adj"]["value"] and rows["A"]["kept_F_adj"]["exact"] != rows["C"]["kept_F_adj"]["exact"],
         "the two fractions do not share a double")


def a_round_that_ran(work, repo):
    decision = expect(build_decision_study(work, repo, counts={**PASS_ALL, "A": FLIP}, wrong=A3, rounds=("A",)), "pass", "B")
    need(decision["tie_break"]["ran"] is True and len(decision["tie_break"]["rounds"]) == 2, "round 2 is not recorded")


def an_owed_round_refuses(work, repo):
    refused(build_decision_study(work, repo, counts={**PASS_ALL, "A": FLIP}, wrong=A3), "seal_and_counts", "counts_unsealed() is false")


def _changed_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(bytes(data))


def changed_counts_file(work, repo):
    study = build_decision_study(work, repo)
    _changed_byte(study.hand.counts_store / "counts_B.json")
    refused(study, "seal_and_counts", "counts_B.json does not match")


def changed_results_file(work, repo):
    study = build_decision_study(work, repo)
    _changed_byte(study.paths.final / "results.json")
    refused(study, "step08_results", "results.json hashes to")


def changed_blind_record(work, repo):
    """The seal reads the pinned record too, so its check refuses first."""
    study = build_decision_study(work, repo)
    _changed_byte(study.hand.root / "score" / "blind1" / "sealed" / "score.json")
    refused(study, "seal_and_counts", "counts_unsealed() is false")


def verdict_differs_from_the_record(work, repo):
    study = build_decision_study(work, repo)
    rewrite_final(study, "results.json", lambda r: r["shifts"]["C"].update(verdict_b=False))
    refused(study, "step08_results", "against the pinned blind record")


def edited_memo(work, repo):
    study = build_decision_study(work, repo)
    memo = study.repo / "prereg" / "gate1_memo.md"
    syn.commit_file(study.repo, "prereg/gate1_memo.md", memo.read_text() + "\nAn edit after the tag.\n")
    refused(study, "tag_and_amendments", "gate1_memo.md differs")


def undated_file(work, repo):
    study = build_decision_study(work, repo)
    syn.commit_file(study.repo, "prereg/amendments/notes.md", "# No date\n")
    refused(study, "tag_and_amendments", "notes.md")


def dirty_counts_manifest(work, repo):
    refused(build_decision_study(work, repo, counts_dirty=True), "seal_and_counts", "code_dirty")


def dirty_final_manifest(work, repo):
    refused(build_decision_study(work, repo, final_dirty=True), "step08_results", "dirty: false")


def missing_schema_key(work, repo):
    """The schema asks for a key the decision does not have."""
    study = build_decision_study(work, repo)
    text = (study.repo / CONFIG).read_text()
    set_config(study, text.replace("decision_keys:\n", "decision_keys:\n  a_key_nobody_writes: null\n"), {})
    refused(study, "decision", "a_key_nobody_writes is missing")


def second_decide_refuses(work, repo):
    study = build_decision_study(work, repo)
    expect(study, "pass", "A")

    def kept() -> dict:
        return {p: p.read_bytes() for p in (*study.paths.store.rglob("*"), study.paths.report, study.paths.reports_dir / "preflight_decide.json")
                if p.is_file()}

    before = kept()
    from amon.cascade.decision_stage import StageError09

    try:
        decide_on(study, approve=False)
    except StageError09 as error:
        need(error.check == "fresh_store", f"the second run refused at {error.check}")
    else:
        raise AssertionError("a second decide ran")
    need(before == kept(), "the second run changed the store or the first run's reports")


CASES = {f.__name__: f for f in (
    a_fails, mislabelled_15, mislabelled_16, relabel_route_refuses, no_shift_passes, kept_a, kept_b, kept_c, b_kept_at_its_smaller_set,
    b_fails_only_its_own_set, tie_of_two, tie_of_three, two_fractions_one_double, a_round_that_ran, an_owed_round_refuses,
    changed_counts_file, changed_results_file, changed_blind_record, verdict_differs_from_the_record, edited_memo, undated_file,
    dirty_counts_manifest, dirty_final_manifest, missing_schema_key, second_decide_refuses)}


def _script10(study):
    """Script 10 as a module, with the sandbox's repo and data root in place of the real ones."""
    import importlib.util
    from types import SimpleNamespace

    path = Path(__file__).resolve().parents[3] / "scripts" / "10_fit_signals.py"
    spec = importlib.util.spec_from_file_location("script_10_rehearsed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.repo_root = lambda: study.repo
    module.require_paths = lambda: SimpleNamespace(data_root=study.data, device="cpu")

    def opened(*args, **kwargs):
        raise AssertionError("script 10 went past the decision")

    module.open_gate = opened
    return module


def pin_decision(study) -> None:
    """What Ryu's commit after STOP DD does, in the sandbox: the drafted pin."""
    syn.amend(study.repo, "2026-12-22-step09-decision.md", (study.paths.reports_dir / "amendment_decision_draft.md").read_text())


def the_lock_on_step_10(work, repo):
    """load_decision refuses before the planted pin and answers after it; script 10 refuses without the pin."""
    from amon.cascade.decision_store import DecisionStoreError, load_decision

    study = build_decision_study(work, repo)
    decision = expect(study, "pass", "A")
    module = _script10(study)
    for read in (lambda: load_decision(repo=study.repo, data_root=study.data), lambda: module.main([])):
        try:
            read()
        except DecisionStoreError as error:
            need("not committed at HEAD" in str(error), f"refused for another reason: {error}")
        else:
            raise AssertionError("the decision was read without its pin")
    pin_decision(study)
    need(load_decision(repo=study.repo, data_root=study.data) == decision, "load_decision does not return the decision")


CASES["the_lock_on_step_10"] = the_lock_on_step_10


# --- the run -------------------------------------------------------------------------------------------------------


def run_case(name: str, work: str, repo: str) -> dict:
    """One case in its own folder. A case that raises has failed; its traceback is kept (every value is invented)."""
    clock = time.perf_counter()
    folder = Path(work) / name
    try:
        CASES[name](folder, Path(repo))
        problem = None
    except Exception:
        problem = traceback.format_exc()[-2000:]
    return {"case": name, "pass": problem is None, "seconds": round(time.perf_counter() - clock, 2), **({"problem": problem} if problem else {})}


def rehearse(*, repo: Path, paths, cfg: dict, gate: dict, hand_cfg: dict, state: dict | None = None, log=print) -> dict:
    """Preflight checks 1 to 3, then every case. Raises unless all pass; the report is written either way."""
    from amon.cascade.decision_stage import StageError09, run_preflight09
    from amon.provenance import git_state, sha256_file

    state = state or git_state(repo)
    run_preflight09(repo=repo, paths=paths, cfg=cfg, gate=gate, hand_cfg=hand_cfg, stage="rehearse", state=state, log=log)
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    work = paths.rehearsal_dir / started.strftime("%Y%m%dT%H%M%S%fZ")
    work.mkdir(parents=True)
    with ProcessPoolExecutor(WORKERS) as pool:
        cases = list(pool.map(run_case, CASES, [str(work)] * len(CASES), [str(repo)] * len(CASES)))
    for case in cases:
        log(f"{case['case']}: {'pass' if case['pass'] else 'FAIL'} ({case['seconds']} s)")
    passed = all(case["pass"] for case in cases)
    report = {"stage": "rehearse", "commit": state["commit"], "dirty": state["dirty"], "pass": passed, "cases": cases,
              "started": started.isoformat(), "seconds": round(time.perf_counter() - clock, 1), "workers": WORKERS,
              "synthetic": work.name, "machine": {"platform": platform.platform(), "python": platform.python_version()}}
    path = paths.reports_dir / "rehearsal.json"
    path.write_bytes(json_bytes(report))
    log(f"rehearsal.json SHA-256: {sha256_file(path)}")
    if not passed:
        raise StageError09("rehearsal", [case["case"] for case in cases if not case["pass"]])
    return report
