"""Step 07 T6: stage 07's commands and preflight, on step 06's gate fixture. Invented data only."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

import amon.guard
import handcheck_fixture as hf
from amon.cascade import handcheck_config, handcheck_stage
from amon.cascade.handcheck_stage import StageError
from amon.cascade.handcheck_store import sealed_payload
from cache_fixture import git
from gate_fixture import build_gate, fit_store

ROOT = Path(__file__).resolve().parents[1]
REAL_RUN_TWIN = handcheck_stage.run_twin


def script():
    spec = importlib.util.spec_from_file_location("script_07", ROOT / "scripts" / "07_handcheck_sample.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from amon.probe.store import THREAD_VARIABLES

    patch = pytest.MonkeyPatch()
    for name in THREAD_VARIABLES:
        patch.setenv(name, "4")
    fx = fit_store(build_gate(tmp_path_factory.mktemp("handcheck_stage")))
    patch.undo()
    return fx


@pytest.fixture
def fx(built, monkeypatch):
    monkeypatch.setattr(amon.guard, "repo_root", lambda: built.repo)
    # The fixture's sizes are not the memo's 30/20/15; test_handcheck_config_matches_memo covers that comparison.
    monkeypatch.setattr(handcheck_config, "handcheck_config_problems", lambda cfg, gate, memo: [])
    hf.patch_text(monkeypatch)
    head = git(built.repo, "rev-parse", "HEAD").strip()
    yield built
    git(built.repo, "reset", "-q", "--hard", head)
    git(built.repo, "clean", "-qfd", "--", "prereg", "configs")
    for folder in (built.data / "gate1" / "c9c2c6e" / "handcheck", built.data / "gate1" / "c9c2c6e" / "counts-hc",
                   built.data / "reports" / "step07"):
        shutil.rmtree(folder, ignore_errors=True)


def draw(hc, **changes):
    return hf.run(script(), hc, "draw", **changes)


def refused(hc, check: str, store_absent: bool = True, **changes) -> None:
    with pytest.raises(StageError) as caught:
        draw(hc, **changes)
    assert str(caught.value) == f"check {check} failed"
    if store_absent:
        assert not hc.paths.round_dir(1).exists()


# --- a full draw ---------------------------------------------------------------------------------------------------


def test_draw_passes_and_writes_the_store_once(fx):
    hc = hf.setup(fx)
    hf.approve(hc)
    stop = draw(hc)
    assert stop["pass"] and [c["name"] for c in stop["checks"]][:3] == ["inputs", "amendments", "rehearsal"]
    assert len(stop["checks"]) == 15 and all(c["pass"] for c in stop["checks"])
    store = hc.paths.round_dir(1)
    assert sorted(p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file()) == sorted(hc.cfg["store"]["files"])
    assert not hc.paths.scratch(1).exists() and hc.paths.marker.is_file()
    stop_v = json.loads((hc.paths.reports_dir / "stop_v.json").read_text())
    assert sealed_payload(stop_v, 11) == stop_v and stop_v["rows"] == 11
    draft = (hc.paths.reports_dir / "amendment_draw_draft.md").read_text()
    assert f"{stop_v['store_sha256_txt']}  handcheck/round1/sha256.txt" in draft
    verify = json.loads((store / "sealed" / "checks" / "verify.json").read_text())
    assert verify["pass"] and len(verify["checks"]) == 15
    # The draw refuses a second time: the store and the marker exist. The store is unchanged.
    before = (store / "sha256.txt").read_bytes()
    with pytest.raises(StageError, match="^check approved_rehearsal failed$"):
        draw(hc)
    assert (store / "sha256.txt").read_bytes() == before


def test_marker_is_written_before_the_first_heldout_read(fx, monkeypatch):
    from amon.cascade import inputs as inputs_module

    hc = hf.setup(fx)
    hf.approve(hc)
    seen = []
    real = inputs_module.GateInputs.frame

    def frame(self, split, columns, purpose):
        seen.append((split, hc.paths.marker.is_file()))
        return real(self, split, columns, purpose)

    monkeypatch.setattr(inputs_module.GateInputs, "frame", frame)
    draw(hc)
    assert seen and all(marker for _, marker in seen[:4])
    assert {split for split, _ in seen} == {"heldout_A1", "heldout_A2", "heldout_B", "heldout_C"}


def test_failed_check_leaves_no_store(fx):
    def moved(shift, table):
        if shift == "B":
            table = table.copy()
            first = table.index[table["outcome_5"] == "right"][0]
            table.loc[first, "outcome_5"] = "U"
        return table

    hc = hf.setup(fx, change=moved)
    hf.approve(hc)
    with pytest.raises(StageError, match="^check verify failed; see stop_v.json$"):
        draw(hc)
    assert not hc.paths.round_dir(1).exists()
    stop_v = json.loads((hc.paths.reports_dir / "stop_v.json").read_text())
    assert not stop_v["pass"] and stop_v["failed_checks"] == ["strata"]
    assert "store_sha256_txt" not in stop_v


# --- one refusal per preflight check -------------------------------------------------------------------------------


def test_check_1_refuses_a_dirty_tree_or_an_output_under_processed(fx):
    hc = hf.setup(fx)
    hf.approve(hc)
    refused(hc, "tree_and_outputs", state={"commit": hf.state(fx)["commit"], "dirty": True})
    from amon.cascade.handcheck_config import HandcheckPaths

    hc.paths = HandcheckPaths(data_root=fx.data, root=fx.data / "processed" / "handcheck", reports_dir=hc.paths.reports_dir,
                              counts_store=hc.paths.counts_store)
    refused(hc, "tree_and_outputs")


def test_check_2_refuses_a_changed_tagged_file(fx):
    hc = hf.setup(fx)
    tagged = git(fx.repo, "ls-tree", "-r", "--name-only", "gate1-prereg", "--", "prereg").split()[0]
    path = fx.repo / tagged
    path.write_text(path.read_text() + "\nchanged\n")
    git(fx.repo, "commit", "-q", "-am", "edit a tagged file")
    hf.approve(hc)
    refused(hc, "prereg_and_amendments")


def test_check_2_refuses_a_file_under_prereg_that_is_not_an_amendment(fx):
    hc = hf.setup(fx)
    (fx.repo / "prereg" / "handcheck").mkdir()
    (fx.repo / "prereg" / "handcheck" / "round1_labels.csv").write_text("hc_id,label,note\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "labels outside an amendment")
    hf.approve(hc)
    refused(hc, "prereg_and_amendments")


@pytest.mark.parametrize("case", ["rubric_missing", "rules_missing", "rules_differ"])
def test_check_3_refuses_without_the_amendments_or_when_the_config_differs(fx, case):
    hc = hf.setup(fx, amendments=False)
    from amon.cascade.handcheck_amend import rubric_draft, rules_draft

    if case != "rubric_missing":
        hf.commit(fx, "2026-12-18-rubric-handcheck.md", rubric_draft(hc.cfg))
    if case == "rules_differ":
        hf.commit(fx, "2026-12-18-step07.md", rules_draft({**hc.cfg, "salts": {**hc.cfg["salts"], "F": "other"}}))
    elif case == "rubric_missing":
        hf.commit(fx, "2026-12-18-step07.md", rules_draft(hc.cfg))
    hf.approve(hc)
    refused(hc, "rubric_and_rules")


@pytest.mark.parametrize("case", ["thresholds", "counts_pin", "condition_a", "pool_amendment"])
def test_check_4_refuses_unpinned_stores_or_a_failed_a(fx, case):
    hc = hf.setup(fx, passed=case != "condition_a")
    if case == "thresholds":
        path = fx.paths.store_dir / "thresholds.json"
        path.chmod(0o644)
        path.write_bytes(path.read_bytes() + b"\n")
    elif case == "counts_pin":
        (hc.paths.counts_store / "condition_a.json").write_text('{"verdict": {"pass": true}} \n')
    elif case == "pool_amendment":
        git(fx.repo, "rm", "-q", "prereg/amendments/2026-12-16-step06-pool-a.md")
        git(fx.repo, "commit", "-q", "-m", "drop the pool amendment")
    hf.approve(hc)
    refused(hc, "thresholds_counts_pool")
    assert not hc.paths.marker.exists()
    if case == "thresholds":
        path.write_bytes(path.read_bytes()[:-1])


@pytest.mark.parametrize("case", ["tbd", "hash", "code_changed", "store", "marker"])
def test_check_5_refuses_without_the_approved_rehearsal(fx, case):
    hc = hf.setup(fx)
    hf.approve(hc)
    if case == "tbd":
        hc.cfg = {**hc.cfg, "rehearsal": {"sha256": "TBD", "commit": "TBD"}}
    elif case == "hash":
        (hc.paths.reports_dir / "rehearsal.json").write_text("{}\n")
    elif case == "code_changed":
        (fx.repo / "src").mkdir(exist_ok=True)
        (fx.repo / "src" / "changed.py").write_text("x = 1\n")
        git(fx.repo, "add", "-A")
        git(fx.repo, "commit", "-q", "-m", "code after the rehearsal")
    elif case == "store":
        hc.paths.round_dir(1).mkdir(parents=True)
    elif case == "marker":
        hc.paths.marker.write_text("{}\n")
    refused(hc, "approved_rehearsal", store_absent=case != "store")
    assert case == "marker" or not hc.paths.marker.exists()


def test_preflight_at_stop_t_reports_every_check(fx):
    hc = hf.setup(fx, amendments=False)
    report = hf.run(script(), hc, "preflight")
    assert [(c["check"], c["name"]) for c in report["checks"]] == [
        (1, "tree_and_outputs"), (2, "prereg_and_amendments"), (3, "rubric_and_rules"), (4, "thresholds_counts_pool")]
    assert [c["pass"] for c in report["checks"]] == [True, True, False, True] and report["pass"] is False
    saved = json.loads((hc.paths.reports_dir / "preflight.json").read_text())
    assert sealed_payload(saved) == saved and saved == report
    assert not hc.paths.marker.exists() and not hc.paths.round_dir(1).exists()


def test_rehearse_opens_no_heldout_split(fx, monkeypatch):
    from amon.cascade import handcheck_rehearsal as rehearsal
    from gate_fixture import gate_inputs

    small = {(sh, st): n for sh in "ABC" for st, n in (("F", 40), ("U", 30), ("decoy", 60), ("", 20))}
    monkeypatch.setattr(rehearsal, "default_sizes", lambda cfg: small)
    monkeypatch.setattr(handcheck_stage, "run_twin", REAL_RUN_TWIN)          # the real second process
    hc = hf.setup(fx)
    result = hf.run(script(), hc, "rehearse")
    assert result["pass"] and {c["name"]: c["pass"] for c in result["checks"]} == {
        "second_implementation": True, "second_process_same_bytes": True, "no_heldout_split_opened": True}
    assert not hc.paths.marker.exists() and not hc.paths.round_dir(1).exists()
    # The watch stops any held-out read made while it is open.
    opened = []
    with pytest.raises(rehearsal.HeldOutOpened):
        with rehearsal.no_heldout_reads(opened):
            gate_inputs(fx).frames(["heldout_B"], ["label"], "step07_handcheck")
    assert opened == ["heldout_B"]

