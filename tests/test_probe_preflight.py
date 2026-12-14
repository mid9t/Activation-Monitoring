"""The step 04 preflight on a fixture build: it passes as built and refuses each planted fault."""

import json
from datetime import date

import pandas as pd
import pytest

from amon.cache.preflight import PreflightError
from amon.io import write_json
from amon.memo import check_tagged_memo
from amon.probe.amendment import amendment_draft, step04_amendment, task_commit, write_amendment_draft
from amon.probe.config import probe_paths
from amon.probe.preflight import run_preflight
from amon.probe.store import THREAD_VARIABLES
from amon.provenance import sha256_file
from probe_fixture import MEMO, build, build_cache, commit_amendment, config_for, git


@pytest.fixture
def fx(tmp_path, monkeypatch):
    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = build_cache(build(tmp_path))
    fx.cfg = config_for(fx)
    fx.paths = probe_paths(fx.cfg, fx.data)
    return fx


def run(fx, stage="stop_j", **kw):
    return run_preflight(repo=fx.repo, paths=fx.paths, cfg=kw.get("cfg", fx.cfg), stage=stage, log=lambda line: None)


def refused(fx, word, stage="stop_j", **kw):
    with pytest.raises(PreflightError, match=word) as error:
        run(fx, stage, **kw)
    name = "preflight.json" if stage == "stop_j" else f"preflight_{stage}.json"
    assert json.loads((fx.paths.reports_dir / name).read_text())["pass"] is False
    return error.value.report


def test_preflight_passes_and_builds_the_folds(fx):
    report = run(fx)
    assert report["pass"] and [check["check"] for check in report["checks"]] == [1, 2, 3, 4, 5, 6, 7, 8]
    folds = report["checks"][5]
    assert folds["built_now"] and folds["sha256"] == sha256_file(fx.paths.folds)
    assert sum(size["total"] for size in folds["sizes"].values()) == 120 and len(folds["sizes"]) == 5
    again = run(fx)
    assert not again["checks"][5]["built_now"] and again["checks"][5]["sha256"] == folds["sha256"]
    # No array was opened, no label was read, and nothing outside the fit splits was touched.
    columns = {column for read in report["reads"] for column in read["columns"]}
    assert columns == {"item_id", "cell", "group", "group_id", "status"}
    assert {read["split"] for read in report["reads"]} == {"train", "trainval", "tune", "pipeline"}
    assert "FIXTURE-TEXT" not in json.dumps(report)


def test_refuses_missing_amendment(fx):
    run(fx)
    refused(fx, "step 04 amendment is not committed", stage="run")
    commit_amendment(fx, sha256_file(fx.paths.folds))
    assert run(fx, "run")["pass"]
    assert json.loads((fx.paths.reports_dir / "preflight.json").read_text())["stage"] == "stop_j"


def test_refuses_changed_memo_file(fx):
    (fx.repo / MEMO).write_text((fx.repo / MEMO).read_text() + "\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "edit the memo")
    refused(fx, "M prereg/gate1_memo.md differs")


def test_refuses_changed_folds(fx):
    run(fx)
    stored = pd.read_parquet(fx.paths.folds)
    pin = sha256_file(fx.paths.folds)
    stored.assign(fold=stored["fold"] % 5 + 1).to_parquet(fx.paths.folds, index=False)
    refused(fx, "differs from a rebuild")
    commit_amendment(fx, pin)
    refused(fx, "the amendment pins", stage="run")
    fx.paths.folds.unlink()
    refused(fx, "folds.parquet is missing", stage="run")


def test_refuses_trainval_overlap(fx, monkeypatch):
    from amon.probe.data import CacheReader

    real = CacheReader.ids
    monkeypatch.setattr(CacheReader, "ids", lambda self, split: [*real(self, split), real(self, "train")[0]] if split == "trainval" else real(self, split))
    monkeypatch.setattr(CacheReader, "check_meta", lambda self, split, purpose: None)
    refused(fx, "1 train.ids rows are in trainval.ids")


def test_refuses_wrong_train_rows(fx):
    refused(fx, "train.ids holds 120 rows", cfg={**fx.cfg, "expected_rows": {"train": 121}})
    refused(fx, "map to error groups", cfg={**fx.cfg, "train_cells": {**fx.cfg["train_cells"], "ordinary": "misses"}})


def test_refuses_memo_mismatch(fx):
    path = fx.processed / "reports" / "cell_acceptance.csv"
    path.write_text(path.read_text().replace("pipeline,60", "pipeline,61"))
    refused(fx, "memo_matches_build")


def test_refuses_config_mismatch(fx):
    refused(fx, "cv_folds", cfg={**fx.cfg, "cv_folds": 4})
    refused(fx, "tie_tolerance", cfg={**fx.cfg, "threshold": {**fx.cfg["threshold"], "tie_tolerance": 1e-9}})
    assert not fx.paths.folds.exists()


def test_refuses_changed_cache(fx):
    path = fx.cache / "manifest.json"
    path.write_text(path.read_text() + "\n")
    refused(fx, "manifest.json does not match sha256.txt")


def test_refuses_dirty_tree(fx):
    (fx.repo / "stray.txt").write_text("x\n")
    refused(fx, "the code tree is dirty")
    assert not fx.paths.folds.exists()


def test_refuses_protected_output(fx):
    moved = probe_paths({**fx.cfg, "output_root": str(fx.processed / "probes")}, fx.data)
    with pytest.raises(PreflightError, match="resolves under"):
        run_preflight(repo=fx.repo, paths=moved, cfg=fx.cfg, log=lambda line: None)
    assert not (fx.processed / "probes").exists()
    moved = probe_paths({**fx.cfg, "reports_dir": str(fx.processed / "r")}, fx.data)
    with pytest.raises(PreflightError, match="resolves under"):
        run_preflight(repo=fx.repo, paths=moved, cfg=fx.cfg, log=lambda line: None)
    assert not (fx.processed / "r").exists()


def test_refuses_unset_threads(fx, monkeypatch):
    monkeypatch.delenv(THREAD_VARIABLES[0])
    refused(fx, f"{THREAD_VARIABLES[0]} is unset")
    monkeypatch.setenv(THREAD_VARIABLES[0], "8")
    refused(fx, f"{THREAD_VARIABLES[0]} is 8")


def test_amendment_draft_cites_commits_and_pins_folds(fx):
    with pytest.raises(PreflightError, match="run scripts/04a_check_memo.py first"):
        write_amendment_draft(fx.repo, fx.paths.reports_dir, fx.cfg)
    write_json(fx.paths.reports_dir / "memo_check.json", check_tagged_memo(fx.repo, fx.processed))
    report = run(fx)
    with pytest.raises(PreflightError, match="0 commits are named 'Step 04 T2:'"):
        write_amendment_draft(fx.repo, fx.paths.reports_dir, fx.cfg)
    for task in ("T2", "T3", "T4"):
        git(fx.repo, "commit", "-q", "--allow-empty", "-m", f"Step 04 {task}: done")
    text = write_amendment_draft(fx.repo, fx.paths.reports_dir, fx.cfg).read_text()
    for task in ("T2", "T3", "T4"):
        assert task_commit(fx.repo, task) in text
    digest = report["checks"][5]["sha256"]
    assert f"\n{digest}  folds.parquet\n" in text
    assert sha256_file(fx.paths.reports_dir / "memo_check.json") in text
    assert "Pending: T10's scan" in text
    # Committed as drafted, the preflight reads its pin.
    (fx.repo / "prereg" / "amendments" / "2026-12-15-step04.md").write_text(text)
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "amendment")
    assert step04_amendment(fx.repo)["folds_sha256"] == digest
    assert run(fx, "run")["pass"]


def test_amendment_draft_carries_its_date():
    folds = {"sha256": "a" * 64, "sizes": {"1": {"misses": 1, "hard_negatives": 1, "ordinary": 1, "total": 3}}}
    cfg = {"train_cells": {"a": "misses", "b": "hard_negatives", "c": "ordinary"}, "cv_folds": 5, "seed": 1, "salts": {"folds": "s"}, "build_commit": "c"}
    text = amendment_draft(commits={"T2": "2", "T3": "3", "T4": "4"}, memo_check={"pass": True, "compared": 1, "problems": []},
                           memo_check_sha256="b", folds=folds, cfg=cfg, today=date(2026, 12, 14))
    assert text.startswith("# Amendment 2026-12-14: step 04")
