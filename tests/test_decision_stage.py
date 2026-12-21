"""Step 09 T5: stage 09's preflight, run and verify on synthetic sandbox studies (D4, D14)."""

from __future__ import annotations

import json
import subprocess

import pytest

from amon.cascade import decision_stage as stage
from amon.cascade import score_synthetic as syn
from amon.cascade.counts_preflight import check_prereg_and_amendments
from amon.cascade.decision_build import build_files
from amon.cascade.decision_config import CONFIG
from amon.cascade.decision_inputs import load_inputs
from amon.cascade.decision_rehearsal import decide_on, refused
from amon.cascade.decision_stage import StageError09, run_command
from amon.cascade.decision_synthetic import approve09, build_decision_study, set_config
from amon.cascade.decision_verify import NAMES, read_scope_problems
from decision_fixture import ROOT, clone


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    study = build_decision_study(tmp_path_factory.mktemp("stage"), ROOT, wrong=[{"count": 2}])
    approve09(study)
    return study


@pytest.fixture(scope="module")
def ran(base, tmp_path_factory):
    study = clone(base, tmp_path_factory.mktemp("ran") / "study")
    return study, decide_on(study, approve=False)


@pytest.fixture
def study(base, tmp_path):
    return clone(base, tmp_path / "study")


def twin_here(spec, folder):
    """The second version without a second process, for tests that stop at verify."""
    from amon.cascade.decision_build import write_files

    write_files(folder / "out" / "store", build_files(load_inputs(**spec)), spec["cfg"]["store_files"], spec["cfg"]["decision_keys"])
    return {"pid": -1, "opened": [], "hashed": []}


def command(study, name, **kw):
    return run_command(name, repo=study.repo, paths=study.paths, cfg=study.cfg, gate=study.gate, hand_cfg=study.hand_cfg,
                       log=lambda line: None, **kw)


def statuses(report) -> dict:
    return {c["check"]: c["status"] for c in report["checks"]}


# --- preflight -----------------------------------------------------------------------------------------------------


def test_preflight_passes_on_a_ready_study(study):
    report = command(study, "preflight")
    assert report["pass"] and set(statuses(report).values()) == {"pass"} and len(report["checks"]) == 7
    assert json.loads((study.paths.reports_dir / "preflight.json").read_text())["pass"] is True


def test_preflight_waits_for_the_rules_and_the_rehearsal_only(tmp_path):
    study = build_decision_study(tmp_path, ROOT, rules=False)
    report = command(study, "preflight")
    assert report["waiting"] == [3, 6] and report["failed"] == [] and report["pass"] is False
    refused(study, "rules_and_config", "not committed at HEAD")
    study.cfg["materiality"] = 0.2                                    # a config fault is a failure, not a wait
    assert 3 in command(study, "preflight")["failed"]


def test_check1_refuses_a_dirty_tree(study):
    (study.repo / "stray.txt").write_text("x\n")
    refused(study, "tree_and_outputs", "dirty", approve=False)


def test_check1_refuses_an_output_under_processed(study):
    from amon.cascade.decision_config import decision_paths

    study.paths = decision_paths({**study.cfg, "decision_store": "processed/decision"}, study.data, study.repo, study.hand)
    refused(study, "tree_and_outputs", "protected directory", approve=False)


def test_check2_refuses_a_missing_step06_amendment(study):
    syn.git(study.repo, "rm", "-q", "prereg/amendments/2026-12-16-step06.md")
    syn.git(study.repo, "commit", "-q", "-m", "rules gone")
    refused(study, "tag_and_amendments", "step06.md", approve=False)


def test_check3_refuses_a_config_that_differs_from_the_rules(study):
    text = (study.repo / CONFIG).read_text()
    set_config(study, text.replace("decision_store: gate1/c9c2c6e/decision", "decision_store: gate1/c9c2c6e/decision_b"), {})
    refused(study, "rules_and_config", "decision store")


def test_check4_refuses_an_unpinned_counts_store(study):
    syn.git(study.repo, "rm", "-q", "--", *[p for p in syn.git(study.repo, "ls-files", "prereg/amendments").split() if p.endswith("-step06-counts.md")])
    syn.git(study.repo, "commit", "-q", "-m", "counts pin gone")
    refused(study, "seal_and_counts", approve=False)


def test_check5_refuses_results_the_config_does_not_name(study):
    study.cfg["step08_final"]["results_json"] = "0" * 64
    refused(study, "step08_results", "results.json hashes to", approve=False)


def test_check6_refuses_an_unapproved_or_changed_rehearsal(study):
    text = (study.repo / CONFIG).read_text()
    report = study.paths.reports_dir / "rehearsal.json"
    kept = report.read_text()
    report.write_text(kept + " ")
    refused(study, "approved_rehearsal", "approved SHA-256", approve=False)
    report.write_text(kept)
    syn.commit_file(study.repo, "src/new.py", "x = 1\n")
    refused(study, "approved_rehearsal", "src/new.py changed", approve=False)
    syn.git(study.repo, "rm", "-q", "src/new.py")
    syn.git(study.repo, "commit", "-q", "-m", "gone")
    syn.commit_file(study.repo, CONFIG, text.replace("run: 1 ", "run: 1  ") if "run: 1 " in text else text + "\n# a later note\n")
    refused(study, "approved_rehearsal", "beyond the rehearsal_step09 block", approve=False)
    set_config(study, text, {"sha256": "TBD", "commit": "TBD"})
    refused(study, "approved_rehearsal", "TBD", approve=False)


def test_check7_refuses_a_store_a_scratch_folder_or_a_report(study):
    for path in (study.paths.store, study.paths.scratch):
        path.mkdir(parents=True)
        with pytest.raises(StageError09, match="fresh_store"):
            command(study, "decide")
        path.rmdir()
    study.paths.report.write_text("x\n")
    with pytest.raises(StageError09, match="decision_report.md exists"):
        command(study, "decide")


def test_tag_check_passes_with_dated_amendments(study):
    assert len([p for p in (study.repo / "prereg" / "amendments").glob("20*.md")]) >= 6
    assert check_prereg_and_amendments(study.repo, "run")[0]["pass"] and stage.check_tag09(study.repo)["status"] == "pass"


def test_tag_check_refuses_an_edited_memo(study):
    memo = study.repo / "prereg" / "gate1_memo.md"
    memo.write_text(memo.read_text() + "edited\n")                    # not even committed
    assert stage.check_tag09(study.repo)["status"] == "fail"
    syn.commit_file(study.repo, "prereg/gate1_memo.md", memo.read_text())
    refused(study, "tag_and_amendments", "gate1_memo.md differs", approve=False)


def test_tag_check_refuses_an_undated_file(study):
    syn.commit_file(study.repo, "prereg/amendments/rules.md", "# no date\n")
    refused(study, "tag_and_amendments", "rules.md", approve=False)


# --- the run -------------------------------------------------------------------------------------------------------


def test_the_run_writes_the_listed_store(ran):
    study, made = ran
    store = study.paths.store
    present = {p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file()}
    assert present == set(study.cfg["store_files"]) and not study.paths.scratch.exists()
    assert [c["name"] for c in made["verify"]["checks"]] == list(NAMES) and made["verify"]["pass"]
    manifest = json.loads((store / "manifest.json").read_text())
    assert manifest["code"] == {"commit": syn.git(study.repo, "rev-parse", "HEAD").strip(), "dirty": False}
    assert study.paths.report.read_text().startswith("# Step 09")
    draft = (study.paths.reports_dir / "amendment_decision_draft.md").read_text()
    assert f"{made['hashes']['sha256.txt']}  decision/sha256.txt" in draft and "- Kept shift: A" in draft


def test_stage09_opens_no_split_item_table_or_text(ran):
    study, _ = ran
    decision = json.loads((study.paths.store / "decision.json").read_text())
    opened = [str(study.data / name) for name in json.loads((study.paths.store / "manifest.json").read_text())["opened"]
              if not name.startswith("repo/")]
    assert len(opened) > 10 and read_scope_problems(opened, decision, study.paths, study.repo) == []
    hand, counts = study.hand.root, study.hand.counts_store
    for path in (study.data / "processed" / "items.parquet", study.data / "x" / "heldout_B.npy", hand / "round1" / "sheet" / "sample.csv",
                 counts / "items" / "A.parquet", hand / "failures" / "x.txt", study.data / "gate1" / "unlisted.json"):
        assert read_scope_problems([*opened, str(path)], decision, study.paths, study.repo), path.name


def test_second_process_writes_the_same_bytes(ran):
    study, _ = ran
    facts = json.loads((study.paths.store / "checks" / "determinism.json").read_text())
    assert facts["same_bytes"] is True and len(set(facts["pids"])) == 2 and "decision.json" in facts["files"]
    again = build_files(load_inputs(repo=study.repo, cfg=study.cfg, gate=study.gate, hand_cfg=study.hand_cfg, paths=study.paths))
    assert {name: (study.paths.store / name).read_bytes() for name in again} == again


def test_failed_verify_leaves_no_store(study):
    def other_bytes(spec, folder):
        facts = twin_here(spec, folder)
        path = folder / "out" / "store" / "decision.json"
        path.write_bytes(path.read_bytes() + b"\n")
        return facts

    with pytest.raises(StageError09, match="verify failed: determinism_and_citations"):
        command(study, "decide", twin=other_bytes)
    assert not study.paths.store.exists() and not study.paths.scratch.exists() and not study.paths.report.exists()
    kept = list(study.paths.failures.glob("scratch_*"))
    assert len(kept) == 1 and json.loads((kept[0] / "decision" / "checks" / "verify.json").read_text())["pass"] is False


def test_an_input_changed_during_the_run_fails(study):
    def change(spec, folder):
        facts = twin_here(spec, folder)
        path = study.hand.counts_store / "counts_A.json"
        path.write_bytes(path.read_bytes() + b"\n")
        return facts

    with pytest.raises(StageError09, match="verify failed: inputs"):
        command(study, "decide", twin=change)
    assert not study.paths.store.exists()


@pytest.mark.parametrize("name,change", [
    ("condition_a", lambda s: s["a"]["verdict"].update(n_wins=3)),
    ("condition_a", lambda s: s["a"]["sets"]["A"]["whole_numbers"].update(llm=10**9)),
    ("condition_b", lambda s: s["results"]["shifts"]["C"].update(verdict_b=False)),
    ("condition_b", lambda s: s["results"]["shifts"]["B"].update(kept_F_adj={"exact": "1/1", "value": 1.0})),
    ("branch", lambda s: s["results"]["shifts"]["C"].update(kept_F_adj={"exact": "99999/1", "value": 99999.0})),
    ("section_14", lambda s: s["A"].update(n_deferred=1)),
    ("key_and_tag", lambda s: s["results"]["rounds"][0].update(key_sha256="0" * 64)),
    ("copies", lambda s: s["A"]["gain_detail"].update(gain=1.0)),
])
def test_each_verify_check_finds_its_fault(ran, monkeypatch, name, change):
    """The finished run's own store against sources with one planted fault."""
    from types import SimpleNamespace

    from amon.cascade import decision_verify, decision_sources

    study, _ = ran
    real = decision_sources.read_sources
    sources = real(study.paths, study.repo)
    change(sources)
    decision = json.loads((study.paths.store / "decision.json").read_text())
    run = SimpleNamespace(repo=study.repo, paths=study.paths, cfg=study.cfg, gate=study.gate, hand_cfg=study.hand_cfg, decision=decision)
    check = decision_verify.CHECKS[NAMES.index(name)]
    assert check(run, real(study.paths, study.repo)) == [] and check(run, sources)


# --- the script ----------------------------------------------------------------------------------------------------


def test_rehearse_writes_its_report(study, monkeypatch):
    """The command's wiring, on a sandbox and one case. The cases themselves are in test_decision_rehearsal.py."""
    from amon.cascade import decision_rehearsal

    monkeypatch.setattr(decision_rehearsal, "CASES", {"an_owed_round_refuses": decision_rehearsal.an_owed_round_refuses})
    monkeypatch.setattr(decision_rehearsal, "WORKERS", 1)
    monkeypatch.setattr(decision_rehearsal, "run_case", _run_case_in_real_repo)
    report = command(study, "rehearse")
    assert report["pass"] and [c["case"] for c in report["cases"]] == ["an_owed_round_refuses"]
    assert json.loads((study.paths.reports_dir / "rehearsal.json").read_text())["commit"] == syn.git(study.repo, "rev-parse", "HEAD").strip()


def _run_case_in_real_repo(name, work, repo):
    from amon.cascade.decision_rehearsal import run_case

    return run_case(name, work, str(ROOT))               # the sandbox repo has no memo tag history to build from


def test_dead_handcheck_path_is_gone():
    pattern = '"handcheck" / "results.json"'
    hits = [p.name for folder in ("src", "scripts") for p in (ROOT / folder).rglob("*.py") if pattern in p.read_text()]
    assert hits == []


def test_a_finder_file_is_not_a_reason_to_lose_the_run(study):
    def finder(spec, folder):
        (study.paths.scratch / "decision" / ".DS_Store").write_bytes(b"x")
        return twin_here(spec, folder)

    command(study, "decide", twin=finder)
    assert not (study.paths.store / ".DS_Store").exists()


def test_git_history_is_not_touched(ran):
    study, _ = ran
    done = subprocess.run(["git", "status", "--porcelain"], cwd=study.repo, capture_output=True, text=True)
    assert done.stdout == ""
