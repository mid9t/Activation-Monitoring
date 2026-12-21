"""Step 09 T2: load_results and the inputs it ties to git (D1, D2). Synthetic sandbox studies only."""

from __future__ import annotations

import pytest

from amon.cascade.counts_store import StoreError
from amon.cascade.decision_inputs import InputsError, load_inputs, load_results
from amon.cascade.decision_synthetic import FAIL, FLIP, PASS_ALL, build_decision_study, rewrite_final
from decision_fixture import ROOT, clone

A3 = [{"shift": "A", "count": 3}]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return build_decision_study(tmp_path_factory.mktemp("inputs"), ROOT, wrong=[{"shift": "A", "count": 2}])


@pytest.fixture
def study(base, tmp_path):
    return clone(base, tmp_path / "study")


def results(study):
    return load_results(repo=study.repo, cfg=study.cfg, hand_cfg=study.hand_cfg, paths=study.paths)


def inputs(study):
    return load_inputs(repo=study.repo, cfg=study.cfg, gate=study.gate, hand_cfg=study.hand_cfg, paths=study.paths)


def test_the_whole_study_loads(study):
    loaded = inputs(study)
    assert loaded.results["shifts"]["A"]["verdict_b"] is True and loaded.record["k"] == 1
    assert loaded.results["shifts"]["A"]["kept_F_adj"]["exact"] == "2800/1"
    names = set(loaded.files)
    assert {"gate1/c9c2c6e/counts/condition_a.json", "gate1/c9c2c6e/handcheck/score/final/results.json",
            "gate1/c9c2c6e/handcheck/score/blind1/sealed/score.json", "gate1/c9c2c6e/handcheck/round1/sealed/key.csv",
            "configs/gate1.yaml", "configs/gate1_decision.yaml"} <= names
    assert not [n for n in names if n.endswith(".parquet") or n.endswith("sample.csv")]
    assert loaded.prereg["tag_object"] == loaded.prereg["tag_commit"]            # the sandbox's tag is lightweight
    assert "prereg/amendments/2026-12-22-step09.md" in {a["path"] for a in loaded.prereg["amendments"]}


def test_results_refuse_a_wrong_hash(study):
    for key in ("results_json", "sha256_txt"):
        study.cfg["step08_final"][key], kept = "0" * 64, study.cfg["step08_final"][key]
        with pytest.raises(InputsError, match="hash"):
            results(study)
        study.cfg["step08_final"][key] = kept
    results(study)


def test_results_refuse_a_changed_file(study):
    path = study.paths.final / "manifest.json"
    path.write_text(path.read_text() + " ")
    with pytest.raises(InputsError, match="manifest.json does not match"):
        results(study)
    path.unlink()
    with pytest.raises(InputsError, match="listed but missing"):
        results(study)


@pytest.mark.parametrize("change", [
    lambda r: r["shifts"]["C"].update(verdict_b=False),
    lambda r: r["shifts"]["B"].update(kept_F_adj={"exact": "9999/1", "value": 9999.0}),
    lambda r: r["shifts"]["B"]["sets"]["own_B"]["bands"]["5"]["point"].update({"pass": False}),
    lambda r: r["rates"]["r_F"].update(k=0),
    lambda r: r["kill_criterion_2"].update(k=3),
    lambda r: r["rounds"].append({"round": 2, "shift": "A", "key_sha256": "0" * 64, "labels_commit": "0" * 40}),
    lambda r: r["blind_records"][-1].update(pin_commit="0" * 40),
], ids=["verdict", "F_adj", "own_set", "rate", "kill", "round", "pin"])
def test_results_must_equal_the_pinned_record(study, change):
    rewrite_final(study, "results.json", change)
    with pytest.raises(InputsError, match="against the pinned blind record"):
        results(study)


def test_results_refuse_a_dirty_manifest(study):
    rewrite_final(study, "manifest.json", lambda m: m["code"].update(dirty=True))
    with pytest.raises(InputsError, match="dirty: false"):
        results(study)


def test_results_refuse_a_failed_check(study):
    rewrite_final(study, "checks/verify.json", lambda v: v["checks"][2].update({"pass": False}))
    with pytest.raises(InputsError, match="all eight checks"):
        results(study)


def test_a_changed_blind_record_or_counts_file_refuses(study):
    score = study.hand.root / "score" / "blind1" / "sealed" / "score.json"
    kept = score.read_bytes()
    score.write_bytes(kept + b"\n")
    with pytest.raises(InputsError, match="does not hold against its pin"):
        results(study)
    score.write_bytes(kept)
    counts = study.hand.counts_store / "counts_A.json"
    counts.write_bytes(counts.read_bytes() + b"\n")
    with pytest.raises(StoreError, match="counts_A.json does not match"):
        inputs(study)


def test_a_record_that_owes_a_round_refuses(tmp_path):
    study = build_decision_study(tmp_path, ROOT, counts={**PASS_ALL, "A": FLIP}, wrong=A3)
    assert study.base.paths.blind_dir(1).is_dir()
    with pytest.raises(InputsError, match="still owes a tie-break round"):
        inputs(study)


def test_dirty_counts_and_two_stores_that_disagree_refuse(tmp_path):
    dirty = build_decision_study(tmp_path / "dirty", ROOT, counts_dirty=True)
    with pytest.raises(InputsError, match="code_dirty"):
        inputs(dirty)
    from amon.cascade.decision_synthetic import counts_file

    file = counts_file("C", *FAIL)
    file["n_deferred"] += 1
    split = build_decision_study(tmp_path / "split", ROOT, counts={**PASS_ALL, "C": FAIL}, files={"counts_C.json": file})
    with pytest.raises(InputsError, match="shift C: D, n_deferred"):
        inputs(split)
