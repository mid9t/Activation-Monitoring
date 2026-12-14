"""The store's verify on a fixture: it passes as built, and each planted fault fails its own check."""

import json
import shutil

import numpy as np
import pytest

from amon.io import read_json, write_json
from amon.probe.verify import replay_threshold
from amon.cascade import fit_single_threshold, item_costs
from probe_fixture import build, build_cache, build_store, git, restamp, verify


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """One probe-scope store and one full store, built once. Tests that plant a fault restore the store."""
    return {scope: build_store(build_cache(build(tmp_path_factory.mktemp(scope))), scope) for scope in ("probe", "full")}


@pytest.fixture(params=["probe", "full"])
def any_store(request, built):
    yield from _restored(built[request.param])


@pytest.fixture
def probe_store(built):
    yield from _restored(built["probe"])


@pytest.fixture
def full_store(built):
    yield from _restored(built["full"])


def _restored(fx):
    copy = fx.store.with_name("pristine")
    shutil.copytree(fx.store, copy)
    yield fx
    shutil.rmtree(fx.store)
    copy.rename(fx.store)


def failed(report):
    return {check["name"]: check["problems"] for check in report["checks"] if not check["pass"]}


def edit(path, change):
    data = read_json(path)
    change(data)
    write_json(path, data)


def test_verify_passes_as_built(any_store):
    report = verify(any_store)
    assert failed(report) == {} and report["pass"] is True
    by_name = {check["name"]: check for check in report["checks"]}
    assert by_name["convergence"]["selection_fits"] == 55
    assert by_name["convergence"]["most_iterations"]["where"]
    assert by_name["selection_replay"]["candidates"] == 11
    assert set(by_name["logits"]["extremes"]) == {"train", "trainval", "tune", "pipeline"}
    assert by_name["logits"]["extremes"]["train"]["item_id"].startswith("train-")
    assert by_name["logits"]["total"] == sum(any_store.size.values()) if any_store.scope == "full" else True


def test_replay_threshold_agrees_with_the_fit():
    rng = np.random.default_rng(7)
    weights = {"misses": 5, "hard_negatives": 2, "ordinary": 50}
    for trial in range(40):
        groups = rng.choice(list(weights), size=90)
        z = np.round(rng.normal(size=90) + (groups == "misses") * rng.random() * 3, int(rng.integers(0, 3)))
        y = (groups == "misses").astype(int)
        assert replay_threshold(z, groups, weights, 1e-12) == pytest.approx(fit_single_threshold(z, y, item_costs(groups, weights)))


@pytest.mark.parametrize("change", [
    lambda cv: cv["layer_stage"]["candidates"][0]["folds"][2].update(error=cv["layer_stage"]["candidates"][0]["folds"][2]["error"] + 1e-6),
    lambda cv: cv["C_stage"]["candidates"][3]["folds"][0].update(threshold=9.0),
    lambda cv: cv["layer_stage"]["candidates"][1].update(se=0.5),
    lambda cv: cv["layer_stage"]["one_se_set"].append(99),
    lambda cv: cv["C_stage"]["candidates"][0]["folds"][1]["scored_rows"].update(misses=1),
])
def test_verify_flags_replay_mismatch(probe_store, change):
    edit(probe_store.store / "cv" / "cv.json", change)
    restamp(probe_store)
    assert set(failed(verify(probe_store))) == {"selection_replay"}


def test_verify_flags_another_choice(probe_store):
    def change(doc):
        doc["C"] = 1e-1

    edit(probe_store.store / "cv" / "cv.json", change)
    edit(probe_store.store / "chosen.json", change)
    restamp(probe_store)
    assert any("C: cv.json has 0.1" in p for p in failed(verify(probe_store))["selection_replay"])


def test_verify_flags_unconverged_fit(probe_store):
    edit(probe_store.store / "chosen.json", lambda doc: doc["refit"].update(n_iter=1000, converged=False))
    restamp(probe_store)
    assert failed(verify(probe_store)) == {"convergence": ["refit: 1000 iterations, converged False"]}


def _logits(fx, name, change):
    path = fx.store / "logits" / f"{name}.npy"
    np.save(path, change(np.load(path)))
    restamp(fx)


def test_verify_flags_logit_row_count(probe_store):
    _logits(probe_store, "tune", lambda z: z[:-1])
    assert "tune: float64 (33,), expected float64 (34,)" in failed(verify(probe_store))["logits"]


def test_verify_flags_nan_logit(full_store):
    _logits(full_store, "heldout_B", lambda z: np.where(np.arange(len(z)) == 2, np.nan, z))
    assert "heldout_B: a logit is NaN or infinite" in failed(verify(full_store))["logits"]


def test_verify_flags_changed_logit_and_scaler(probe_store):
    _logits(probe_store, "trainval", lambda z: np.nextafter(z, np.inf))
    assert failed(verify(probe_store)) == {"refit": ["trainval: z recomputed from the cache differs from the stored logits"]}
    path = probe_store.store / "probe" / "scaler.npz"
    with np.load(path) as stored:
        mean, std = stored["mean"] + 1e-9, stored["std"]
    np.savez(path, mean=mean, std=std)
    restamp(probe_store)
    assert "the scaler is not the mean and std of every train row" in failed(verify(probe_store))["refit"]


def test_verify_flags_turn_mismatch(full_store):
    _logits(full_store, "heldout_A2_turns", lambda z: np.where(np.arange(len(z)) == 2, z + 1e-9, z))
    assert failed(verify(full_store)) == {"logits": ["a final reading's z differs from its row's z"]}


def test_verify_flags_hash_mismatch(probe_store):
    path = probe_store.store / "checks" / "timing.json"
    path.write_text(path.read_text() + "\n")
    assert failed(verify(probe_store)) == {"manifest": ["checks/timing.json does not match the recorded SHA-256"]}


def test_verify_flags_heldout_summary(full_store, tmp_path):
    edit(full_store.store / "checks" / "heldout.json", lambda doc: doc["heldout_C"].update(mean=-1.25))
    restamp(full_store)
    assert failed(verify(full_store)) == {"no_heldout_summary": ["checks/heldout.json .heldout_C.mean is not a row count, a hash or a flag"]}
    edit(full_store.store / "checks" / "heldout.json", lambda doc: doc["heldout_C"].pop("mean"))
    edit(full_store.store / "checks" / "sanity.json", lambda doc: doc["reports"].update(shift={"heldout_C": 0.5}))
    restamp(full_store)
    assert failed(verify(full_store)) == {"no_heldout_summary": ["checks/sanity.json names a held-out split"]}
    edit(full_store.store / "checks" / "sanity.json", lambda doc: doc["reports"].clear())
    restamp(full_store)
    report = tmp_path / "probe_report.md"
    report.write_text("heldout_C has 11 rows\nheldout_C mean z is -3.1\n")
    assert failed(verify(full_store, texts=[report])) == {
        "no_heldout_summary": ["probe_report.md line 2 puts a decimal beside a held-out split"]}


def test_verify_flags_heldout_before_stop_k(full_store):
    assert {"logits", "guard", "no_heldout_summary"} <= set(failed(verify(full_store, scope="probe")))


def test_verify_flags_label_read_and_wrong_selected(full_store):
    reads = [*full_store.manifest_parts["reads"], {"split": "heldout_B", "columns": ["label"], "purpose": "step04_logits"}]
    restamp(full_store, reads=reads)
    assert set(failed(verify(full_store))) == {"guard"}
    restamp(full_store)
    cfg = {**full_store.cfg, "selected": {**full_store.cfg["selected"], "weights_sha256": "TBD"}}
    assert "weights_sha256" in failed(verify(full_store, cfg=cfg))["guard"][0]


def test_verify_flags_second_process_difference(probe_store):
    edit(probe_store.store / "checks" / "determinism.json", lambda doc: doc["equal"].update({"logits/tune": False}))
    restamp(probe_store)
    assert failed(verify(probe_store)) == {"determinism": ["logits/tune differs in the second process"]}


def test_verify_flags_failed_sanity_check(probe_store):
    edit(probe_store.store / "checks" / "sanity.json", lambda doc: doc["checks"]["orientation"].update({"pass": False}))
    restamp(probe_store)
    assert failed(verify(probe_store)) == {"sanity": ["orientation did not pass"]}


def test_verify_flags_changed_config_and_dirty_tree(probe_store):
    parts = json.loads(json.dumps({key: probe_store.manifest_parts[key] for key in ("inputs", "commits")}))
    parts["inputs"]["configs"]["probe.yaml"]["end"] = "changed"
    parts["commits"]["code_dirty"] = True
    restamp(probe_store, **parts)
    assert failed(verify(probe_store)) == {"outputs": ["configs/probe.yaml changed during the run"], "manifest": ["the code tree was dirty"]}


def test_verify_flags_run_without_the_amendment(probe_store):
    tag = git(probe_store.repo, "rev-parse", "gate1-prereg^{commit}").strip()
    runs = [{**probe_store.manifest_parts["runs"][0], "start": "2020-01-01T00:00:00+00:00"}]
    restamp(probe_store, commits={**probe_store.manifest_parts["commits"], "code": tag}, runs=runs)
    problems = failed(verify(probe_store))["before_stage04"]
    assert problems[0] == "the run's commit does not contain the amendment"
    assert problems[1].startswith("the run started at 2020-01-01T00:00:00+00:00, before")


def test_verify_flags_changed_folds(probe_store):
    import pandas as pd

    path = probe_store.store / "cv" / "folds.parquet"
    folds = pd.read_parquet(path)
    folds.loc[folds.index[:2], "fold"] = folds["fold"].iloc[:2].to_numpy()[::-1]
    folds.loc[0, "fold"] = folds.loc[0, "fold"] % 5 + 1
    folds.to_parquet(path, index=False)
    restamp(probe_store)
    names = failed(verify(probe_store))
    assert "folds.parquet differs from a rebuild" in names["folds"]
    assert "folds.parquet is" in names["inputs"][0]
