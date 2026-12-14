"""Stage 04 end to end on the fixture cache, its stops, and the report-only views."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import amon.probe.stage as stage
from amon.config import configs_dir, load_config
from amon.probe import checks
from amon.probe.config import probe_paths
from amon.probe.preflight import run_preflight
from amon.probe.store import THREAD_VARIABLES
from amon.probe.train import TrainRows
from amon.provenance import sha256_file
from probe_fixture import HELD_OUT, build, build_cache, commit_amendment, config_for, git

WEIGHTS = {"misses": 5, "hard_negatives": 2, "ordinary": 50}


@pytest.fixture
def fx(tmp_path, monkeypatch):
    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = build_cache(build(tmp_path))
    fx.cfg = config_for(fx)
    # A fixture this small cannot meet the study's bars, which test their own code elsewhere.
    fx.cfg["bars"] = {**fx.cfg["bars"], "shuffled_auroc_tolerance": 0.5, "pipeline_recall": 0.0}
    fx.paths = probe_paths(fx.cfg, fx.data)
    run_preflight(repo=fx.repo, paths=fx.paths, cfg=fx.cfg, log=lambda line: None)
    commit_amendment(fx, sha256_file(fx.paths.folds))
    fx.lines = []
    return fx


def run(fx):
    return stage.run_stage(repo=fx.repo, paths=fx.paths, cfg=fx.cfg, weights=load_config("gate1.yaml")["weights"], log=fx.lines.append)


def test_stage_runs_end_to_end_on_fixture(fx):
    report = run(fx)
    assert report["pass"], [c for c in report["checks"] if not c["pass"]]
    store = fx.paths.store_dir
    assert {p.name for p in (store / "logits").iterdir()} == {f"{s}.npy" for s in ("train", "trainval", "tune", "pipeline")}
    twin = json.loads((store / "checks" / "determinism.json").read_text())
    assert all(twin["equal"].values()) and twin["pids"][0] == os.getpid() != twin["pids"][1]
    outcome = json.loads((store / "checks" / "sanity.json").read_text())
    largest = outcome["reports"]["largest_group"]
    assert largest["candidate"] and largest["rows"] == 2
    cv = json.loads((store / "cv" / "cv.json").read_text())
    chosen = next(r for r in cv["C_stage"]["candidates"] if r["candidate"] == largest["candidate"])
    assert largest["fold_error"] == pytest.approx(next(f["error"] for f in chosen["folds"] if f["fold"] == largest["fold"]))
    written = "".join(p.read_text() for p in store.rglob("*.json")) + "\n".join(fx.lines)
    assert "FIXTURE-TEXT" not in written and "i01" not in written
    with pytest.raises(stage.StageError, match="never overwrites"):
        run(fx)


def test_stage_reads_no_heldout_split(fx, monkeypatch):
    opened = []
    real = stage.CacheReader._file
    monkeypatch.setattr(stage.CacheReader, "_file", lambda self, name: (opened.append(name), real(self, name))[1])
    run(fx)
    manifest = json.loads((fx.paths.store_dir / "manifest.json").read_text())
    assert {r["split"] for r in manifest["reads"]} == {"train", "trainval", "tune", "pipeline"}
    assert {r["purpose"] for r in manifest["reads"]} == {"step04_fit"}
    assert opened and not [name for name in opened if name.split("/")[0] in HELD_OUT]


@pytest.mark.parametrize("bar, name", [({"pipeline_recall": 1.1}, "pipeline_replication"), ({"shuffled_auroc_tolerance": -1.0}, "shuffled_labels")])
def test_stage_stops_on_failed_sanity_check(fx, bar, name):
    fx.cfg["bars"].update(bar)
    with pytest.raises(stage.StageError, match=name):
        run(fx)
    store = fx.paths.store_dir
    assert json.loads((store / "checks" / "sanity.json").read_text())["checks"][name]["pass"] is False
    assert not (store / "logits").exists() and not (store / "manifest.json").exists()


def test_stage_stops_on_the_timing_check(fx):
    fx.cfg["bars"]["timing_hours"] = 0.0
    with pytest.raises(stage.StageError, match="timing check failed"):
        run(fx)
    assert not (fx.paths.store_dir / "cv" / "cv.json").exists()


def test_stage_writes_no_config(fx):
    before = {p.name: sha256_file(p) for p in Path(configs_dir()).glob("*.yaml")}
    run(fx)
    assert {p.name: sha256_file(p) for p in Path(configs_dir()).glob("*.yaml")} == before


def test_manifest_names_the_commit_the_run_started_from(fx, monkeypatch):
    started = git(fx.repo, "rev-parse", "HEAD").strip()
    real = stage.refit_and_score

    def land(name):
        (fx.repo / name).parent.mkdir(exist_ok=True)
        (fx.repo / name).write_text("x\n")
        git(fx.repo, "add", "-A")
        git(fx.repo, "commit", "-q", "-m", "lands mid-run")

    monkeypatch.setattr(stage, "refit_and_score", lambda *a: (land("notes.txt"), real(*a))[1])
    assert run(fx)["pass"]
    assert json.loads((fx.paths.store_dir / "manifest.json").read_text())["commits"]["code"] == started
    stage.check_code_unchanged(fx.repo, started)
    land("src/new.py")
    with pytest.raises(stage.StageError, match="changed since the run started"):
        stage.check_code_unchanged(fx.repo, started)


def test_group_makeup_counts_users_and_clusters():
    view = checks.group_makeup(["u1", "u1", "u1", "u2"], ["7", "8", "9", "9"])
    assert view["rows"] == 4 and view["clusters_shared_by_users"] == 1
    assert view["users"] == {"count": 2, "with_one_row": 1, "median_rows": 2.0, "largest_rows": 3, "rows_in_the_five_largest": 4}
    assert view["clusters"]["count"] == 3 and "u1" not in json.dumps(view)


def test_i01_view_aligns_by_id():
    matched = pd.DataFrame({"item_id": ["b", "x"], "split": ["train", "tune"]})
    out = checks.i01_view(matched, {"train": [1.0, 2.0], "tune": [-3.0]}, {"train": ["a", "b"], "tune": ["x"]}, {"train": [0.0, 2.5], "tune": [0.0]})
    assert out["z"].tolist() == [2.0, -3.0] and out["threshold"].tolist() == [2.5, 0.0] and out["above_threshold"].tolist() == [False, False]


def test_fpr_threshold_is_the_next_highest_score():
    benign = np.arange(250.0)
    found = checks.recall_at_fpr([246.0, 247.0, 247.5, 300.0], benign, 0.01)
    assert found["threshold"] == 247.0 and found["recall"] == 0.5 and found["realized_fpr"] == 2 / 250


def test_largest_group_view_by_hand():
    # Fold 1: one miss row, one hard negative, four ordinary rows, three of them one group and all wrong.
    frame = pd.DataFrame({"group_id": ["m1", "h1", "big", "big", "big", "o1", "m2", "h2", "o2"], "fold": [1] * 6 + [2] * 3})
    groups = np.array(["misses", "hard_negatives", "ordinary", "ordinary", "ordinary", "ordinary", "misses", "hard_negatives", "ordinary"])
    rows = TrainRows(tuple("abcdefghi"), (groups == "misses").astype(int), groups, frame["fold"].to_numpy())
    z = np.array([[1.0, -1, 1, 1, 1, -1, 1, -1, -1], [0.0] * 9])
    view = checks.largest_group_view(frame, rows, z, {"folds": [{"fold": 1, "threshold": 0.0}, {"fold": 2, "threshold": 0.0}]}, WEIGHTS)
    assert (view["group_id"], view["rows"], view["fold"], view["wrong_rows_in_group"]) == ("big", 3, 1, 3)
    assert view["fold_error"] == pytest.approx(37.5) and view["fold_error_without_group"] == 0.0


def test_out_of_fold_and_users_across_folds():
    z = np.array([[1.0, 2, 3, 4], [5, 6, 7, 8]])
    assert checks.out_of_fold(z, [1, 2], np.array([1, 2, 1, 2])).tolist() == [1, 6, 3, 8]
    assert checks.users_across_folds(["a", "a", "b", "", "b"], [1, 2, 1, 1, 1]) == {"users": 2, "users_in_more_than_one_fold": 1, "rows_of_those_users": 2}


def test_token_count_view_orients_to_harmful_longer():
    view = checks.token_count_view([9, 8, 1, 2, 9, 8], ["h", "h", "b", "b", "o", "o"], "h", ("b", "o"))
    assert view["auroc"] == {"h against b": 1.0, "h against o": 0.5, "h against both": 0.75}


def test_shuffle_spread_repeats_the_pinned_check(fx):
    """With the pinned salt it gives the stage's own number; another salt gives another draw."""
    run(fx)
    store = fx.paths.store_dir
    chosen = json.loads((store / "chosen.json").read_text())
    pinned = json.loads((store / "checks" / "sanity.json").read_text())["checks"]["shuffled_labels"]
    from probe_fixture import reader

    read = reader(fx)
    tables = {split: read.table(split, ["label"]) for split in ("train", "trainval")}
    X = {split: read.vectors(split, chosen["layer"], "step04_fit") for split in tables}
    out = checks.shuffle_spread(X["train"], read.ids("train"), tables["train"]["label"].to_numpy(), X["trainval"], tables["trainval"]["label"].to_numpy(),
                                chosen["C"], fx.cfg, ["probe_shuffle", "probe_shuffle_post_1"], log=lambda line: None)
    assert (out[0]["auroc"], out[0]["n_iter"]) == (pinned["auroc"], pinned["n_iter"]) and out[1]["auroc"] != out[0]["auroc"]
