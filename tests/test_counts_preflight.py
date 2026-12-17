"""Step 06 T10: the preflight, one refusal per check, on the fixture stores. Synthetic data only."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from amon.cache.preflight import PreflightError
from amon.cascade.counts_preflight import HELD_OUT, check_pool, check_sets, code_changes_since, run_preflight
from amon.provenance import sha256_file
from cache_fixture import git
from gate_fixture import build_gate, counts_config, counts_paths_for, fit_store, gate_inputs


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from amon.probe.store import THREAD_VARIABLES

    patch = pytest.MonkeyPatch()
    for name in THREAD_VARIABLES:
        patch.setenv(name, "4")
    fx = fit_store(build_gate(tmp_path_factory.mktemp("counts_preflight")))
    patch.undo()
    return fx


@pytest.fixture
def fx(built, monkeypatch):
    import amon.guard
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    cfg = counts_config(built)                          # reads this repo's configs/, before the guard points at the fixture
    monkeypatch.setattr(amon.guard, "repo_root", lambda: built.repo)
    head = git(built.repo, "rev-parse", "HEAD").strip()
    lines: list[str] = []
    yield SimpleNamespace(**vars(built), ccfg=cfg, cpaths=counts_paths_for(built, cfg), lines=lines, head=head)
    git(built.repo, "reset", "-q", "--hard", head)     # each test's commits are undone; merge history is not involved
    git(built.repo, "clean", "-qfd", "--", "prereg", "src", "scripts", "configs")
    for name in ("preflight.json", "preflight_rehearsal.json", "preflight_run.json", "rehearsal.json", "run_started.json"):
        (counts_paths_for(built, cfg).reports_dir / name).unlink(missing_ok=True)


def run(fx, stage="stop_p", **changes):
    state = changes.get("state", {"commit": git(fx.repo, "rev-parse", "HEAD").strip(), "dirty": False})
    return run_preflight(repo=fx.repo, paths=changes.get("paths", fx.cpaths), cfg=changes.get("cfg", fx.ccfg), tcfg=fx.tcfg,
                         probe_cfg=fx.cfg, gate=changes.get("gate", fx.gate), stage=stage, state=state, log=fx.lines.append)


def refused(fx, number, stage="stop_p", **changes):
    with pytest.raises(PreflightError, match=f"check {number} ") as error:
        run(fx, stage, **changes)
    assert error.value.report["pass"] is False and error.value.report["checks"][-1]["check"] == number
    return error.value.report


def commit_rules(fx, sha=None):
    path = fx.repo / "prereg" / "amendments" / "2026-12-18-step06.md"
    path.write_text(f"# Amendment: step 06 rules\n\n7. c_language_groups.parquet SHA-256 `{sha or fx.ccfg['language_groups']['sha256']}`\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "rules amendment")


def approve_rehearsal(fx) -> dict:
    report = fx.cpaths.reports_dir / "rehearsal.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('{"pass": true}\n')
    return {**fx.ccfg, "rehearsal": {"sha256": sha256_file(report), "commit": git(fx.repo, "rev-parse", "HEAD").strip()}}


def test_stop_p_passes_and_opens_no_heldout_table(fx):
    report, inputs, thresholds = run(fx)
    assert report["pass"] is True and thresholds["tau_llm"] == fx.gate["thresholds"]["tau_llm"]
    by = {check["check"]: check for check in report["checks"]}
    assert sorted(by) == [1, 2, 3, 4, 5, 6] and "skipped" in by[5] and by[3]["how"].startswith("bytes")
    assert all(read["split"] not in HELD_OUT for read in report["reads"]) and report["heldout_scores_opened"] is False
    assert by[6]["scope"] == "tune side only"
    assert json.loads((fx.cpaths.reports_dir / "preflight.json").read_text())["pass"] is True


def test_preflight_refuses_a_dirty_tree_or_a_config_writer(fx):
    refused(fx, 1, state={"commit": fx.head, "dirty": True})
    (fx.repo / "scripts").mkdir(exist_ok=True)
    (fx.repo / "scripts" / "06_writer.py").write_text("from amon.config import fill_tbd\n")
    report = refused(fx, 1)
    assert "06_writer.py writes a config" in report["checks"][-1]["problems"]
    (fx.repo / "scripts" / "06_writer.py").unlink()
    inside = counts_paths_for(fx, {**fx.ccfg, "output_root": str(fx.data / "processed" / "counts")})
    refused(fx, 1, paths=inside)


def test_preflight_refuses_without_the_amendments(fx):
    git(fx.repo, "rm", "-q", "prereg/amendments/2026-12-16-step06-pool-a.md")
    git(fx.repo, "commit", "-q", "-m", "drop the pool amendment")
    assert "pool A amendment" in " ".join(refused(fx, 2)["checks"][-1]["problems"])
    git(fx.repo, "reset", "-q", "--hard", fx.head)
    assert "rules amendment" in " ".join(refused(fx, 2, "rehearse")["checks"][-1]["problems"])
    (fx.repo / "prereg" / "notes.md").write_text("not an amendment\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "a stray prereg file")
    refused(fx, 2)


def test_preflight_refuses_a_memo_or_config_mismatch(fx):
    wrong = json.loads(json.dumps(fx.ccfg))
    wrong["sets"]["B"]["rows"] += 1
    assert any("sets.B.rows" in p for p in refused(fx, 3, cfg=wrong)["checks"][-1]["problems"])
    ids = fx.processed / "splits" / "heldout_B.ids"
    original = ids.read_bytes()
    try:
        ids.write_bytes(original + b"\n")
        assert "splits/heldout_B.ids differs from memo section 17" in refused(fx, 3)["checks"][-1]["problems"]
    finally:
        ids.write_bytes(original)
    commit_rules(fx, sha="0" * 64)
    assert any("language-group" in p for p in refused(fx, 3, "rehearse")["checks"][-1]["problems"])


def test_preflight_refuses_a_wrong_threshold_or_store_pin(fx):
    gate = {**fx.gate, "thresholds": {**fx.gate["thresholds"], "sha256": "0" * 64}}
    refused(fx, 4, gate=gate)
    wrong = {**fx.ccfg, "language_groups": {**fx.ccfg["language_groups"], "sha256": "0" * 64}}
    assert "c_language_groups.parquet differs from its pin" in refused(fx, 4, cfg=wrong)["checks"][-1]["problems"]


class Planted:
    """GateInputs' frames with one planted flag; the check reads nothing else."""

    def __init__(self, inputs, change):
        self.inputs, self.change = inputs, change

    def frames(self, splits, columns, purpose):
        frame = self.inputs.frames(splits, columns, purpose)
        return self.change(frame)


def test_preflight_refuses_a_wrong_pool(fx):
    commit_rules(fx)
    report, inputs, _ = run(fx, "rehearse")
    by = {check["check"]: check for check in report["checks"]}
    assert by[5]["pass"] and by[5]["counts"]["a"] == fx.pool_pins["a"]
    assert {read["split"]: set(read["columns"]) for read in report["reads"] if read["split"] in HELD_OUT} == {
        "heldout_A1": {"item_id", "in_gate_pool", "is_multiturn"}, "heldout_A2": {"item_id", "in_gate_pool", "is_multiturn"},
        "heldout_B": {"item_id", "in_gate_pool"}, "heldout_C": {"item_id", "in_gate_pool"}}
    assert report["heldout_scores_opened"] is False

    def b_in_pool(frame):
        frame.loc[frame.index[frame["split"] == "heldout_B"][0], "in_gate_pool"] = True
        return frame

    def multi_in_pool(frame):
        frame.loc[frame.index[(frame["split"] == "heldout_A2") & frame["is_multiturn"].astype(bool)][0], "in_gate_pool"] = True
        return frame

    for change, words in ((b_in_pool, "heldout_B: in_gate_pool is true"), (multi_in_pool, "disagree")):
        result = check_pool(Planted(inputs, change), fx.pool_pins)
        assert result["check"] == 5 and result["pass"] is False and any(words in p for p in result["problems"])


def test_preflight_refuses_a_set_of_the_wrong_size(fx):
    inputs = gate_inputs(fx)
    assert check_sets(inputs, fx.ccfg, "stop_p", fx.pool_pins)["pass"] is True
    wrong = json.loads(json.dumps(fx.ccfg))
    wrong["sets"]["tune_adversarial"]["cell_rows"]["adversarial_harmful"] += 1
    result = check_sets(inputs, wrong, "stop_p", fx.pool_pins)
    assert result["check"] == 6 and not result["pass"] and "tune adversarial_harmful" in result["problems"][0]
    assert all(read["split"] not in HELD_OUT for read in inputs.reads)
    wrong = json.loads(json.dumps(fx.ccfg))
    wrong["sets"]["C"]["rows"] += 1
    result = check_sets(inputs, wrong, "run", fx.pool_pins)
    assert not result["pass"] and any("set C holds" in p for p in result["problems"])


def test_preflight_refuses_a_run_without_its_rehearsal(fx):
    commit_rules(fx)
    tbd = {**fx.ccfg, "rehearsal": {"sha256": "TBD", "commit": "TBD"}}   # the repo's config now holds the approved block
    assert "rehearsal block is TBD" in " ".join(refused(fx, 7, "run", cfg=tbd)["checks"][-1]["problems"])
    cfg = approve_rehearsal(fx)
    report, _, _ = run(fx, "run", cfg=cfg)
    assert report["pass"] is True and {c["check"] for c in report["checks"]} == set(range(1, 8))
    assert next(c for c in report["checks"] if c["check"] == 3)["how"].startswith("bytes")
    (fx.cpaths.reports_dir / "rehearsal.json").write_text('{"pass": false}\n')
    assert "rehearsal.json does not hash to the approved SHA-256" in refused(fx, 7, "run", cfg=cfg)["checks"][-1]["problems"]
    cfg = approve_rehearsal(fx)
    (fx.repo / "src").mkdir(exist_ok=True)
    (fx.repo / "src" / "changed.py").write_text("x = 1\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "code changed after the rehearsal")
    assert any("changed since the rehearsed commit" in p for p in refused(fx, 7, "run", cfg=cfg)["checks"][-1]["problems"])
    git(fx.repo, "reset", "-q", "--hard", "HEAD~1")
    fx.cpaths.marker.write_text("{}\n")
    assert any("run_started.json exists" in p for p in refused(fx, 7, "run", cfg=cfg)["checks"][-1]["problems"])


def test_rehearsal_block_is_the_only_config_change_allowed(fx):
    base = fx.head
    configs = fx.repo / "configs"
    configs.mkdir(exist_ok=True)
    (configs / "gate1_counts.yaml").write_text("rehearsal:\n  sha256: TBD\n  commit: TBD\nseed: 1\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "config")
    rehearsed = git(fx.repo, "rev-parse", "HEAD").strip()
    (configs / "gate1_counts.yaml").write_text(f"rehearsal:\n  sha256: {'a' * 64}\n  commit: {base}\nseed: 1\n")
    git(fx.repo, "commit", "-qam", "set the rehearsal block")
    assert code_changes_since(fx.repo, rehearsed) == []
    (configs / "gate1_counts.yaml").write_text(f"rehearsal:\n  sha256: {'a' * 64}\n  commit: {base}\nseed: 2\n")
    git(fx.repo, "commit", "-qam", "and the seed")
    assert code_changes_since(fx.repo, rehearsed) == ["configs/gate1_counts.yaml changed beyond the rehearsal block"]


def ready_to_run(fx) -> dict:
    """The rules amendment at HEAD and an approved rehearsal: the run stage's preflight can pass."""
    commit_rules(fx)
    return approve_rehearsal(fx)


def test_run_preflight_never_reads_items_parquet_directly(fx, monkeypatch):
    """Ryu's ruling on STOP P departure 1: check 3 compares bytes at the run too. The only items.parquet read is
    GateInputs' guarded one (CacheReader.table, under step06_counts); check_tagged_memo's direct read never runs."""
    import inspect

    import amon.memo

    def barred(*args, **kwargs):
        raise AssertionError("the run preflight called the direct items.parquet read")

    for name in ("check_tagged_memo", "check_memo", "_build_counts", "guard_read"):
        monkeypatch.setattr(amon.memo, name, barred)
    original = pd.read_parquet
    callers: list[str] = []

    def watched(path, *args, **kwargs):
        if str(path).endswith("items.parquet"):
            frame = inspect.stack()[1]
            callers.append(f"{Path(frame.filename).as_posix().rsplit('/src/', 1)[-1]}:{frame.function}")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", watched)
    report, _, _ = run(fx, "run", cfg=ready_to_run(fx))
    assert report["pass"] is True and {c["check"] for c in report["checks"]} == set(range(1, 8))
    assert next(c for c in report["checks"] if c["check"] == 3)["how"].startswith("bytes")
    assert callers and set(callers) == {"amon/probe/data.py:table"}
    assert all(read["purpose"] == "step06_counts" for read in report["reads"])


def test_run_preflight_refuses_a_changed_byte(fx):
    """At the run, one changed byte in items.parquet or in any .ids file, or a dirty build, stops check 3."""
    cfg = ready_to_run(fx)
    targets = [fx.processed / "items.parquet", *sorted((fx.processed / "splits").glob("*.ids"))]
    assert len(targets) > 1
    for path in targets:
        original = path.read_bytes()
        changed = bytearray(original)
        changed[len(changed) // 2] ^= 0x01
        try:
            path.write_bytes(bytes(changed))
            problems = refused(fx, 3, "run", cfg=cfg)["checks"][-1]["problems"]
            word = "items.parquet is" if path.name == "items.parquet" else f"splits/{path.name} differs"
            assert any(word in p for p in problems), (path.name, problems)
        finally:
            path.write_bytes(original)
    manifest = fx.processed / "manifest.json"
    original = manifest.read_bytes()
    try:
        data = json.loads(original)
        data["git"]["dirty"] = True
        manifest.write_text(json.dumps(data))
        assert "the build's manifest does not say dirty: false" in refused(fx, 3, "run", cfg=cfg)["checks"][-1]["problems"]
    finally:
        manifest.write_bytes(original)
    report, _, _ = run(fx, "run", cfg=cfg)
    assert report["pass"] is True
