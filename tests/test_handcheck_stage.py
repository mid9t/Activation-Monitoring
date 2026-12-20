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


def full_rules(fx):
    """The fixture's stores and paths with the real config's draw numbers (90 rows), and both amendments drafted from
    them: the rehearsal's fixed numbers are the rules amendment's."""
    import os
    from unittest import mock

    from amon.cascade.handcheck_amend import rubric_draft, rules_draft
    from amon.cascade.handcheck_config import load_handcheck_config

    hc = hf.setup(fx, amendments=False)
    with mock.patch.dict(os.environ, {"AMON_DATA": str(fx.data)}):
        hc.cfg = load_handcheck_config(ROOT / "configs" / "handcheck.yaml")
    hf.commit(fx, "2026-12-18-rubric-handcheck.md", rubric_draft(hc.cfg))
    hf.commit(fx, "2026-12-18-step07.md", rules_draft(hc.cfg))
    return hc


SMALL_STUDY = {(sh, st): n for sh in "ABC" for st, n in (("F", 40), ("U", 30), ("decoy", 60), ("", 20))}


def test_rehearse_opens_no_heldout_split(fx, monkeypatch):
    from amon.cascade import handcheck_rehearsal as rehearsal
    from amon.cascade.handcheck_store import REHEARSAL_CHECKS
    from amon.provenance import sha256_file
    from gate_fixture import gate_inputs

    monkeypatch.setattr(rehearsal, "default_sizes", lambda cfg: SMALL_STUDY)
    monkeypatch.setattr(handcheck_stage, "run_twin", REAL_RUN_TWIN)          # the real second process
    hc = full_rules(fx)
    stop = hf.run(script(), hc, "rehearse")
    names = {c["name"]: c["pass"] for c in stop["checks"]}
    assert stop["pass"] and sorted(names) == sorted(REHEARSAL_CHECKS) and all(names.values())
    report = hc.paths.reports_dir / "rehearsal.json"
    assert stop["rehearsal_sha256"] == sha256_file(report) and stop["rehearsed_commit"] == hf.state(fx)["commit"]
    saved = json.loads((hc.paths.reports_dir / "stop_u.json").read_text())
    assert sealed_payload(saved) == saved and saved["hashes"]["invented_sheet.html"] == sha256_file(
        hc.paths.reports_dir / "invented_sheet.html")
    assert set(stop["timings"]) >= {"synthetic_build", "draw", "second_process", "verify", "total"}
    assert not hc.paths.marker.exists() and not hc.paths.round_dir(1).exists() and not hc.paths.round_dir(2).exists()
    # The watch stops any held-out read made while it is open.
    opened = []
    with pytest.raises(rehearsal.HeldOutOpened):
        with rehearsal.no_heldout_reads(opened):
            gate_inputs(fx).frames(["heldout_B"], ["label"], "step07_handcheck")
    assert opened == ["heldout_B"]


def test_rehearse_reports_a_failed_check_and_stops(fx, monkeypatch):
    from amon.cascade import handcheck_rehearsal as rehearsal

    monkeypatch.setattr(rehearsal, "default_sizes", lambda cfg: SMALL_STUDY)
    monkeypatch.setitem(rehearsal.EXPECTED, "b_short_of_F", {"F": {"A": 1, "B": 1, "C": 1}})
    hc = full_rules(fx)
    with pytest.raises(StageError, match="^check planted_allocations failed; see rehearsal.json$"):
        hf.run(script(), hc, "rehearse")
    report = json.loads((hc.paths.reports_dir / "rehearsal.json").read_text())
    assert report["pass"] is False and {c["name"]: c["pass"] for c in report["checks"]}["planted_allocations"] is False


def test_rehearse_refuses_once_the_draw_has_started(fx):
    hc = full_rules(fx)
    hc.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    hc.paths.marker.write_text("{}\n")
    with pytest.raises(StageError, match="^check approved_rehearsal failed; see draw_started.json$"):
        hf.run(script(), hc, "rehearse")



# --- a tie-break round (D13; rules amendment section 5; step 08's D8, D11) ---------------------------------------------


def draw_round2(hc, tiebreak, round_n=2, **changes):
    """run_draw_tiebreak on the fixture, with a planted stage 08 record naming the shift and the round (script 07
    cannot pass either)."""
    from amon.cascade.handcheck_store import Sink

    fx = hc.fx
    configs = {"cfg": hc.cfg, "tcfg": fx.tcfg, "probe_cfg": fx.cfg, "gate": fx.gate, "paths": hc.paths, **changes}
    configs.setdefault("state", hf.state(fx))
    configs.setdefault("sink", Sink(None, echo=None, row_count=int(hc.cfg["allowlist"]["row_count"])))
    return handcheck_stage.run_draw_tiebreak(repo=fx.repo, tiebreak=tiebreak, round_reader=lambda paths: round_n,
                                             **configs)


def round1_drawn(hc, *, labels: bool = True) -> None:
    """Round 1 drawn, its draw amendment committed from the draft, and (if `labels`) Ryu's working copies and the
    labels amendment committed after it."""
    draw(hc)
    hf.commit(hc.fx, "2026-12-19-step07-draw.md", (hc.paths.reports_dir / "amendment_draw_draft.md").read_text())
    if not labels:
        return
    template = (hc.paths.round_dir(1) / "sheet" / "labels_template.csv").read_text().splitlines()[1:]
    ids = [line.split(",")[0] for line in template]
    table = "hc_id,label,note\n" + "".join(f"{i},benign,\n" for i in ids)
    guess = "hc_id,guess\n" + "".join(f"{i},cant_tell\n" for i in ids)
    folder = hc.paths.labels_dir(1)
    folder.mkdir(parents=True)
    (folder / "labels.csv").write_text(table)
    (folder / "guess.csv").write_text(guess)
    hf.commit(hc.fx, "2026-12-20-step07-labels.md", f"# Amendment: labels\n\n```csv\n{table}```\n\n```csv\n{guess}```\n")


def test_draw_tiebreak_refuses_without_the_stage08_record(fx, monkeypatch):
    from amon.cascade import inputs as inputs_module

    hc = hf.setup(fx)
    hf.approve(hc)
    hf.approve08(hc)
    round1_drawn(hc)
    opened = []
    monkeypatch.setattr(inputs_module.GateInputs, "frame", lambda self, *a, **k: opened.append(a) or pytest.fail("read"))
    with pytest.raises(StageError, match="^check tiebreak_record failed$"):
        hf.run(script(), hc, "draw-tiebreak")               # the script's default reader: no pinned record exists
    with pytest.raises(StageError, match="^check tiebreak_record failed$"):
        draw_round2(hc, lambda paths: "D")                   # a record naming no listed shift
    with pytest.raises(StageError, match="^check tiebreak_record failed$"):
        draw_round2(hc, lambda paths: "C", round_n=5)        # a round past the last one the config lists
    assert opened == [] and not (hc.paths.reports_dir / "preflight_draw_tiebreak.json").exists()
    assert not hc.paths.marker_for(2).exists() and not hc.paths.round_dir(2).exists() and not hc.paths.scratch(2).exists()


def test_draw_tiebreak_refuses_without_round1_labels(fx):
    hc = hf.setup(fx)
    hf.approve(hc)
    hf.approve08(hc)
    round1_drawn(hc, labels=False)
    with pytest.raises(StageError, match="^check earlier_rounds_labelled failed$"):
        draw_round2(hc, lambda paths: "C")
    assert not hc.paths.marker_for(2).exists() and not hc.paths.round_dir(2).exists()


def test_draw_tiebreak_with_a_planted_record_writes_round2_once(fx):
    from amon.cascade.handcheck_labels import counts_unsealed
    from amon.cascade.handcheck_verify import read_csv

    hc = hf.setup(fx)
    hf.approve(hc)
    hf.approve08(hc)
    round1_drawn(hc)
    stop = draw_round2(hc, lambda paths: "C")
    assert stop["pass"] and stop["stage"] == "draw_tiebreak" and "rows" not in stop
    assert len(stop["checks"]) == 15 and all(c["pass"] for c in stop["checks"])
    store = hc.paths.round_dir(2)
    assert sorted(p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file()) == sorted(hc.cfg["store"]["files"])
    assert hc.paths.marker_for(2).is_file() and not hc.paths.scratch(2).exists()
    saved = json.loads((hc.paths.reports_dir / "stop_round2.json").read_text())
    assert sealed_payload(saved, 11) == saved
    draft = (hc.paths.reports_dir / "amendment_round2_draw_draft.md").read_text()
    assert f"{saved['store_sha256_txt']}  handcheck/round2/sha256.txt" in draft
    key2, key1 = read_csv(store / "sealed" / "key.csv"), read_csv(hc.paths.round_dir(1) / "sealed" / "key.csv")
    cols = key2[0]
    rows2 = [dict(zip(cols, r)) for r in key2[1:]]
    assert {r["shift"] for r in rows2} == {"C"} and {r["round"] for r in rows2} == {"2"}
    assert [r["hc_id"] for r in rows2] == ["0101", "0102", "0103"]
    assert not {r["item_id"] for r in rows2} & {r[cols.index("item_id")] for r in key1[1:]}
    # Round 2's labels are now owed, so the counts stay sealed; the round refuses a second draw.
    assert counts_unsealed(repo=fx.repo, cfg=hc.cfg, paths=hc.paths) is False
    before = (store / "sha256.txt").read_bytes()
    with pytest.raises(StageError, match="^check approved_rehearsal failed$"):
        draw_round2(hc, lambda paths: "C")
    assert (store / "sha256.txt").read_bytes() == before


def round_labelled(hc, n: int, date: str) -> None:
    """Round n's draw amendment committed from its draft, then its labels and guesses committed after it."""
    names = hc.cfg["amendments"]
    hf.commit(hc.fx, f"{date}-{names['draw'][n]}.md",
              (hc.paths.reports_dir / f"amendment_round{n}_draw_draft.md").read_text())
    template = (hc.paths.round_dir(n) / "sheet" / "labels_template.csv").read_text().splitlines()[1:]
    ids = [line.split(",")[0] for line in template]
    table = "hc_id,label,note\n" + "".join(f"{i},benign,\n" for i in ids)
    guess = "hc_id,guess\n" + "".join(f"{i},cant_tell\n" for i in ids)
    folder = hc.paths.labels_dir(n)
    folder.mkdir(parents=True)
    (folder / "labels.csv").write_text(table)
    (folder / "guess.csv").write_text(guess)
    hf.commit(hc.fx, f"{date}-{names['labels'][n]}.md",
              f"# Amendment: labels, round {n}\n\n```csv\n{table}```\n\n```csv\n{guess}```\n")


def test_draw_tiebreak_round3_follows_both_earlier_sheets(fx):
    from amon.cascade.handcheck_labels import labels_committed
    from amon.cascade.handcheck_verify import read_csv

    hc = hf.setup(fx)
    hf.approve(hc)
    hf.approve08(hc)
    round1_drawn(hc)
    assert draw_round2(hc, lambda paths: "C")["pass"]
    # Round 3 refuses while round 2's labels are owed, and writes nothing.
    with pytest.raises(StageError, match="^check earlier_rounds_labelled failed$"):
        draw_round2(hc, lambda paths: "A", round_n=3)
    assert not hc.paths.marker_for(3).exists() and not hc.paths.round_dir(3).exists()
    round_labelled(hc, 2, "2026-12-21")
    assert labels_committed(2, repo=fx.repo, cfg=hc.cfg, paths=hc.paths)
    hf.approve08(hc)                                          # the rehearsed commit is HEAD again
    stop = draw_round2(hc, lambda paths: "A", round_n=3)
    assert stop["pass"] and stop["stage"] == "draw_tiebreak"
    assert (hc.paths.reports_dir / "stop_round3.json").is_file()
    draft = (hc.paths.reports_dir / "amendment_round3_draw_draft.md").read_text()
    assert "handcheck/round3/sha256.txt" in draft
    keys = {n: read_csv(hc.paths.round_dir(n) / "sealed" / "key.csv") for n in (1, 2, 3)}
    rows = {n: [dict(zip(k[0], r)) for r in k[1:]] for n, k in keys.items()}
    assert {r["shift"] for r in rows[3]} == {"A"} and {r["round"] for r in rows[3]} == {"3"}
    assert {r["part"] for r in rows[3]} == {"round3"}
    assert [r["hc_id"] for r in rows[3]] == ["0201", "0202", "0203"]
    earlier = {r["item_id"] for n in (1, 2) for r in rows[n]}
    assert not {r["item_id"] for r in rows[3]} & earlier
    assert hc.paths.marker_for(3).is_file() and not hc.paths.scratch(3).exists()


def test_round3_uses_its_own_salt():
    import yaml

    from amon.cascade.score_config import round_spec

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "handcheck.yaml").read_text())
    salts = {n: round_spec(cfg, n)["salt"] for n in (1, 2, 3, 4)}
    assert len(set(salts.values())) == 4
    assert salts[3] == "handcheck_sheet_round3" and salts[4] == "handcheck_sheet_round4"


def _step07_only(hc):
    """Step 07's rehearsal approved, step 08's left TBD: a tie-break draw must not accept step 07's block."""
    hc.cfg = {**hc.cfg, "rehearsal_step08": {"sha256": "TBD", "commit": "TBD"}}


def _stale_hash(hc):
    (Path(hc.cfg["score"]["reports_dir"]) / "rehearsal.json").write_text('{"changed": true}\n')


def _code_changed(hc):
    path = hc.fx.repo / "src" / "amon" / "step08_after_rehearsal.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("CHANGED = True\n")
    from cache_fixture import git

    git(hc.fx.repo, "add", "-A")
    git(hc.fx.repo, "commit", "-q", "-m", "a code change after the rehearsed commit")


@pytest.mark.parametrize("plant", [_step07_only, _stale_hash, _code_changed])
def test_draw_tiebreak_check_5_uses_rehearsal_step08(fx, plant):
    """Preflight check 5 for a tie-break round compares rehearsal_step08 and reports/step08/rehearsal.json, and refuses
    any change under src/, scripts/ or configs/ since that block's commit (step 08's D11)."""
    hc = hf.setup(fx)
    hf.approve(hc)
    round1_drawn(hc)
    hf.approve08(hc)
    plant(hc)
    with pytest.raises(StageError, match="^check approved_rehearsal failed$"):
        draw_round2(hc, lambda paths: "C")
    assert not hc.paths.marker_for(2).exists() and not hc.paths.round_dir(2).exists()
