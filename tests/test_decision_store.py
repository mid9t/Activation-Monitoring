"""Step 09 T6: load_decision and script 10's lock (D11, D12). Synthetic sandbox studies only."""

from __future__ import annotations

import json

import pytest

from amon.cascade import score_synthetic as syn
from amon.cascade.counts_store import json_bytes, write_hash_list
from amon.cascade.decision_rehearsal import _script10, decide_on, pin_decision
from amon.cascade.decision_store import DecisionStoreError, load_decision
from amon.cascade.decision_synthetic import FAIL, build_decision_study
from decision_fixture import ROOT, clone


@pytest.fixture(scope="module")
def decided(tmp_path_factory):
    study = build_decision_study(tmp_path_factory.mktemp("store"), ROOT)
    decide_on(study)
    return study


@pytest.fixture
def study(decided, tmp_path):
    return clone(decided, tmp_path / "study")


def load(study):
    return load_decision(repo=study.repo, data_root=study.data)


def test_load_decision_refuses_without_the_pin(study):
    with pytest.raises(DecisionStoreError, match="not committed at HEAD"):
        load(study)
    path = study.repo / "prereg" / "amendments" / "2026-12-22-step09-decision.md"
    path.write_text((study.paths.reports_dir / "amendment_decision_draft.md").read_text())        # written, not committed
    with pytest.raises(DecisionStoreError, match="not committed at HEAD"):
        load(study)


def test_load_decision_answers_with_the_pin(study):
    pin_decision(study)
    assert load(study) == json.loads((study.paths.store / "decision.json").read_text())


def test_load_decision_refuses_a_wrong_pin(study):
    syn.amend(study.repo, "2026-12-22-step09-decision.md", f"{'0' * 64}  decision/sha256.txt\n")
    with pytest.raises(DecisionStoreError, match="does not hash to its pin"):
        load(study)
    syn.commit_file(study.repo, "prereg/amendments/2026-12-22-step09-decision.md", "no pin here\n")
    with pytest.raises(DecisionStoreError, match="0 hashes"):
        load(study)
    syn.amend(study.repo, "2026-12-23-step09-decision.md", f"{'0' * 64}  decision/sha256.txt\n")
    with pytest.raises(DecisionStoreError):                                                     # two pins name two decisions
        load(study)


def test_load_decision_refuses_a_changed_or_unlisted_file(study):
    pin_decision(study)
    path = study.paths.store / "tables" / "order.csv"
    kept = path.read_bytes()
    path.write_bytes(kept + b"x")
    with pytest.raises(DecisionStoreError, match="order.csv does not match"):
        load(study)
    path.write_bytes(kept)
    extra = study.paths.store / "notes.md"
    extra.write_text("x\n")
    with pytest.raises(DecisionStoreError, match="notes.md is not listed"):
        load(study)
    extra.unlink()
    path.unlink()
    with pytest.raises(DecisionStoreError, match="order.csv is listed but missing"):
        load(study)


def test_load_decision_follows_the_pin_to_a_second_run(study):
    second = study.paths.store.with_name("decision_run2")
    study.paths.store.rename(second)
    decision = json.loads((second / "decision.json").read_text())
    syn.amend(study.repo, "2026-12-22-step09-decision.md", (study.paths.reports_dir / "amendment_decision_draft.md").read_text().replace(
        "decision/sha256.txt", "decision_run2/sha256.txt"))
    assert load(study) == decision


def test_script10_refuses_without_the_pin(study):
    old = study.data / "gate1" / "decision.json"
    old.write_text('{"branch": "pass"}\n')                               # the old path is not read
    with pytest.raises(DecisionStoreError, match="not committed at HEAD"):
        _script10(study).main([])


def test_script10_refuses_any_branch_but_pass(study, tmp_path):
    failed = build_decision_study(tmp_path / "failed", ROOT, counts=dict.fromkeys("ABC", FAIL))
    decide_on(failed)
    pin_decision(failed)
    with pytest.raises(SystemExit, match="branch is fail_b"):
        _script10(failed).main([])
    for branch in ("fail_a", "kill_label_noise", "Pass", None):
        path = study.paths.store / "decision.json"
        path.write_bytes(json_bytes({**json.loads(path.read_text()), "branch": branch}))
        syn.commit_file(study.repo, "prereg/amendments/2026-12-22-step09-decision.md",
                        f"{write_hash_list(study.paths.store)}  decision/sha256.txt\n")
        with pytest.raises(SystemExit, match="only after a pass"):
            _script10(study).main([])


def test_script10_goes_on_after_a_pinned_pass(study):
    pin_decision(study)
    with pytest.raises(AssertionError, match="went past the decision"):
        _script10(study).main([])
