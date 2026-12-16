"""Step 05 T4: GateInputs on the fixture stores (I-69, I-40). Synthetic data only."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from amon.cascade.inputs import InputError
from amon.guard import GuardError
from amon.provenance import sha256_file
from gate_fixture import SIDECAR_TUNE, build_gate, gate_inputs, write_guard_list
from probe_fixture import restamp

TUNE_CELLS = {"adversarial_harmful": "misses", "adversarial_benign": "hard_negatives", "ordinary": "ordinary"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return build_gate(tmp_path_factory.mktemp("gate"))


@pytest.fixture
def fx(tmp_path, monkeypatch):
    """A fresh copy for tests that plant a fault."""
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    return build_gate(tmp_path)


def _ids(fx, split):
    return (fx.processed / "splits" / f"{split}.ids").read_text().split()


def _repin_guard(fx):
    fx.tcfg["guard_store"]["sha256_txt"] = write_guard_list(fx.guard_store)


def _repin_probe(fx, **parts):
    restamp(fx, **parts)
    fx.tcfg["probe_store"]["sha256_txt"] = sha256_file(fx.store / "sha256.txt")


# --- refusals ---------------------------------------------------------------------------------------------


def test_opens_on_the_fixture(built):
    inputs = gate_inputs(built)
    assert inputs.reads == []
    assert len(inputs.z("tune", "step05_fit")) == len(_ids(built, "tune"))


def test_refuses_a_changed_byte_in_either_store(fx):
    path = fx.guard_store / "tune" / "scores.parquet"
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(InputError, match="tune/scores.parquet does not match"):
        gate_inputs(fx)
    path.write_bytes(original)
    gate_inputs(fx)
    logits = fx.store / "logits" / "tune.npy"
    data = logits.read_bytes()
    logits.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(InputError, match="probe store"):
        gate_inputs(fx)


def test_refuses_a_wrong_list_hash(fx):
    for store in ("probe_store", "guard_store"):
        cfg = {**fx.tcfg, store: {**fx.tcfg[store], "sha256_txt": "0" * 64}}
        with pytest.raises(InputError, match="sha256.txt hashes to"):
            gate_inputs(fx, cfg=cfg)


@pytest.mark.parametrize("key", ["policy_sha256", "template_sha256"])
def test_refuses_a_wrong_policy_or_template_hash(fx, key):
    path = fx.guard_store / "heldout_C" / "manifest.json"
    manifest = json.loads(path.read_text())
    path.write_text(json.dumps({**manifest, key: "1" * 64}))
    _repin_guard(fx)
    with pytest.raises(InputError, match=f"heldout_C {key}"):
        gate_inputs(fx)


def test_refuses_a_split_hash_mismatch(fx):
    path = fx.guard_store / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["inputs"]["ids_sha256_memo"]["tune"] = "2" * 64
    path.write_text(json.dumps(manifest))
    _repin_guard(fx)
    with pytest.raises(InputError, match="Llama Guard store: the manifest's split hashes differ"):
        gate_inputs(fx)


def test_refuses_a_probe_split_hash_mismatch(fx):
    inputs = json.loads(json.dumps(fx.manifest_parts["inputs"]))
    inputs["ids"]["heldout_B"]["sha256"] = "3" * 64
    _repin_probe(fx, inputs=inputs)
    with pytest.raises(InputError, match="probe store: the manifest's split hashes differ"):
        gate_inputs(fx)


def test_refuses_a_wrong_build_or_cache_entry(fx):
    _repin_probe(fx, commits={**fx.manifest_parts["commits"], "build": "4" * 40})
    with pytest.raises(InputError, match="probe store: build"):
        gate_inputs(fx)
    inputs = json.loads(json.dumps(fx.manifest_parts["inputs"]))
    inputs["cache"]["sha256_txt"] = "5" * 64
    _repin_probe(fx, inputs=inputs)
    with pytest.raises(InputError, match="probe store: cache entry"):
        gate_inputs(fx)
    restamp(fx)
    fx.tcfg["probe_store"]["sha256_txt"] = sha256_file(fx.store / "sha256.txt")
    gate_inputs(fx)
    cfg = {**fx.tcfg, "probe_store": {**fx.tcfg["probe_store"], "cache_sha256_txt": "6" * 64}}
    with pytest.raises(InputError, match="cache entry"):
        gate_inputs(fx, cfg=cfg)


def test_refuses_a_failed_verify_report(fx):
    report = fx.guard_store / "verify" / "report.json"
    report.write_text(json.dumps({"pass": False, "checks": [{"name": "transfer", "pass": False}]}))
    with pytest.raises(InputError, match="Llama Guard store: verify/report.json"):
        gate_inputs(fx)
    report.write_text(json.dumps({"pass": True, "checks": []}))
    (fx.store / "verify" / "report.json").write_text(json.dumps({"pass": False}))
    with pytest.raises(InputError, match="verify report does not pass"):
        gate_inputs(fx)


def test_refuses_rows_out_of_ids_order(fx):
    path = fx.guard_store / "tune" / "scores.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
    _repin_guard(fx)
    inputs = gate_inputs(fx)
    with pytest.raises(InputError, match="tune/scores.parquet is not in .ids order"):
        inputs.log_odds("tune", "step05_fit")
    short = fx.store / "logits" / "pipeline.npy"
    np.save(short, np.load(short)[:-1])
    _repin_probe(fx)
    with pytest.raises(InputError, match="pipeline z"):
        gate_inputs(fx).z("pipeline", "step06_counts")


def test_refuses_a_non_finite_score(fx):
    path = fx.guard_store / "trainval" / "scores.parquet"
    table = pd.read_parquet(path)
    table.loc[3, "log_odds"] = np.nan
    table.to_parquet(path, index=False)
    _repin_guard(fx)
    with pytest.raises(InputError, match="finite"):
        gate_inputs(fx).log_odds("trainval", "step06_counts")


# --- rows -------------------------------------------------------------------------------------------------


def test_rows_come_from_ids_not_role(built):
    items = pd.read_parquet(built.processed / "items.parquet")
    by_role = items.loc[items["role"] == "heldout_B", "item_id"].tolist()
    ids = _ids(built, "heldout_B")
    assert len(by_role) > len(ids)          # the sidecar's removed OR-Bench rows keep role heldout_B
    frame = gate_inputs(built).frame("heldout_B", ["label", "z", "log_odds", "token_count"], "step06_counts")
    assert frame["item_id"].tolist() == ids
    assert not set(frame["item_id"]) & set(_ids(built, "sidecar_removed"))


def test_two_split_set_keeps_scores_with_items(built):
    frame = gate_inputs(built).frames(["heldout_A1", "heldout_A2"], ["label", "template_id", "z", "log_odds", "token_count"], "step06_counts")
    # Shuffle the stacked rows, as a sort by item id would, and look each one up in its own split's files.
    frame = frame.sort_values("item_id").reset_index(drop=True)
    for split in ("heldout_A1", "heldout_A2"):
        ids = _ids(built, split)
        z = np.load(built.store / "logits" / f"{split}.npy")
        odds = pd.read_parquet(built.guard_store / split / "scores.parquet").set_index("item_id")["log_odds"]
        meta = pd.read_parquet(built.cache / split / "meta.parquet").set_index("item_id")["token_count"]
        part = frame.loc[frame["split"] == split]
        position = {item: index for index, item in enumerate(ids)}
        assert part["z"].tolist() == [z[position[item]] for item in part["item_id"]]
        assert part["log_odds"].tolist() == odds.loc[part["item_id"]].tolist()
        assert part["token_count"].tolist() == meta.loc[part["item_id"]].tolist()
    assert set(frame.loc[frame["split"] == "heldout_A1", "template_id"]) == {"tpl-0", "tpl-1", "tpl-2"}


def test_removed_reader_returns_tune_rows_only(built):
    inputs = gate_inputs(built)
    rows = inputs.removed_tune(TUNE_CELLS, SIDECAR_TUNE)
    assert rows["cell"].value_counts().to_dict() == SIDECAR_TUNE
    assert set(rows["role"]) == {"tune"} and set(rows["status"]) == {"dedup_removed"}
    ids = _ids(built, "sidecar_removed")
    z = np.load(built.store / "logits" / "sidecar_removed.npy")
    assert rows["z"].tolist() == [z[ids.index(item)] for item in rows["item_id"]]
    assert {read["purpose"] for read in inputs.reads} == {"step05_removed"}
    with pytest.raises(InputError, match="expected"):
        inputs.removed_tune(TUNE_CELLS, {**SIDECAR_TUNE, "adversarial_benign": 4})


def test_multiturn_row_uses_its_final_reading(built):
    inputs = gate_inputs(built)
    ids = _ids(built, "heldout_A2")
    readings = pd.read_parquet(built.guard_store / "heldout_A2" / "readings.parquet")
    final = readings.loc[readings["kind"] == "final"]
    odds = inputs.log_odds("heldout_A2", "step06_counts")
    z = inputs.z("heldout_A2", "step06_counts")
    turns = np.load(built.store / "logits" / "heldout_A2_turns.npy")
    for _, row in final.iterrows():
        assert odds[row["ids_row"]] == row["log_odds"]
        assert z[row["ids_row"]] == turns[row["reading_row"]]
        assert ids[row["ids_row"]] == row["item_id"]


def test_every_read_is_guarded_and_logged(built, monkeypatch):
    import amon.cascade.inputs as module

    calls = []
    real = module.guard_read
    monkeypatch.setattr(module, "guard_read", lambda split, columns, purpose=None: (calls.append((split, purpose)), real(split, columns, purpose=purpose)))
    inputs = gate_inputs(built)
    inputs.frame("tune", ["cell", "status", "label", "group", "z", "log_odds", "token_count"], "step05_fit")
    assert calls and all(purpose == "step05_fit" and split == "tune" for split, purpose in calls)
    logged = {tuple(read["columns"]) for read in inputs.reads}
    assert ("item_id", "z") in logged and ("item_id", "log_odds") in logged and ("item_id", "token_count") in logged
    assert all(read["purpose"] == "step05_fit" and read["split"] == "tune" for read in inputs.reads)
    # A refused read opens nothing.
    monkeypatch.setattr(module.np, "load", lambda *a, **k: pytest.fail("a refused read opened a file"))
    monkeypatch.setattr(module.pd, "read_parquet", lambda *a, **k: pytest.fail("a refused read opened a file"))
    for split in ("heldout_B", "trainval", "sidecar_removed"):
        with pytest.raises(GuardError):
            inputs.z(split, "step05_fit")
        with pytest.raises(GuardError):
            inputs.log_odds(split, "step05_fit")
    with pytest.raises(GuardError):
        inputs.frame("tune", ["messages"], "step05_fit")
