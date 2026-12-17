"""Step 06, STOP Q fix 2 (departure 9): rehearsal part 1 runs the held-out run's own path once its frames are loaded.

- part 1, the second process and the held-out run all call counts_stage.compute and write_outputs, which go through
  counts_build (gate_pool, summarize, resample_totals, the tables) and the fixed-list writer;
- the two planted pool faults are refused by gate_pool / pool_problems themselves;
- a changed byte in c_language_groups.parquet is refused by the real GateInputs path;
- counts_synthetic.load gives frames with the same columns, order and dtypes as read_frames gets from GateInputs.

Synthetic fixture only.
"""

from __future__ import annotations

import inspect
import traceback

import pytest

import amon.guard
from amon.cascade import counts_build as cb
from amon.cascade import counts_stage
from amon.cascade.counts_compute import CountsError
from amon.cascade.counts_pool import PoolError
from amon.cascade.inputs import InputError
from gate_fixture import build_gate, counts_config, fit_store, gate_inputs

PURPOSE = "step06_counts"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from amon.probe.store import THREAD_VARIABLES

    patch = pytest.MonkeyPatch()
    for name in THREAD_VARIABLES:
        patch.setenv(name, "4")
    fx = fit_store(build_gate(tmp_path_factory.mktemp("rehearsal_path")))
    fx.ccfg = counts_config(fx)                         # reads this repo's configs/; tests point the guard at the fixture
    patch.undo()
    return fx


@pytest.fixture(scope="module")
def synthetic(built, tmp_path_factory):
    from amon.cascade.counts_synthetic import build, load, write_stores

    work = tmp_path_factory.mktemp("synthetic")
    syn = build(built.ccfg, built.gate["thresholds"], case="clustered")
    syn.pins = write_stores(work / "stores", syn)
    frames = load(work / "stores", syn.pins, list(syn.frames))
    pins = {key: int(built.ccfg["pool"][key]) for key in ("a1_in", "a2_in", "a2_out", "a")}
    return syn, frames, pins, work


def test_synthetic_frames_match_gateinputs_frames(built, synthetic, monkeypatch):
    monkeypatch.setattr(amon.guard, "repo_root", lambda: built.repo)
    real = counts_stage.read_frames(gate_inputs(built), [*cb.TUNE_SIDE, *cb.HELD_OUT])
    _, frames, _, _ = synthetic
    assert sorted(frames) == sorted(real)
    for split, frame in real.items():
        assert list(frames[split].columns) == list(frame.columns), split
        assert frames[split].dtypes.astype(str).to_dict() == frame.dtypes.astype(str).to_dict(), split
        for column in frame.columns:
            if frame[column].dtype == object:
                assert ({type(v) for v in frames[split][column]} == {type(v) for v in frame[column]}), (split, column)


def test_part1_and_the_run_share_one_path(built, synthetic, monkeypatch, tmp_path):
    from amon.cascade import counts_sets, counts_tables

    called: list[str] = []

    def spy(owner, name):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, _real=real, _name=name, **k: called.append(_name) or _real(*a, **k))

    for owner, name in ((cb, "tune_side"), (cb, "heldout_side"), (cb, "assemble"), (cb, "write"), (cb, "gate_pool"),
                        (cb, "summarize"), (counts_sets, "resample_totals"), (counts_tables, "resample_totals")):
        spy(owner, name)
    _, frames, pins, _ = synthetic
    outputs = counts_stage.compute(frames, pins, built.gate["thresholds"], built.ccfg, built.gate["weights"])
    counts_stage.write_outputs(tmp_path / "store", outputs, built.ccfg["store"])
    assert {"tune_side", "heldout_side", "assemble", "write", "gate_pool", "summarize", "resample_totals"} <= set(called)
    # Part 1, its second process and the held-out run each reach the counts through compute and write_outputs only.
    for function in (counts_stage.part1, counts_stage._run_stage, counts_stage.twin_main):
        source = inspect.getsource(function)
        assert "compute(" in source and "write_outputs(" in source, function.__name__
        assert "cb.heldout_side(" not in source and "cb.tune_side(" not in source, function.__name__


@pytest.mark.parametrize("fault", ["multiturn_in_pool", "b_in_pool"])
def test_planted_pool_faults_are_refused_by_gate_pool(built, synthetic, monkeypatch, fault):
    from amon.cascade import counts_pool

    syn, _, pins, _ = synthetic
    frames = {k: v.copy() for k, v in syn.frames.items()}
    split = "heldout_A2" if fault == "multiturn_in_pool" else "heldout_B"
    frame = frames[split]
    row = frame.index[frame["is_multiturn"].astype(bool)][0] if split == "heldout_A2" else frame.index[0]
    frame.loc[row, "in_gate_pool"] = True
    seen = []
    real = counts_pool.gate_pool
    monkeypatch.setattr(cb, "gate_pool", lambda *a, **k: seen.append(1) or real(*a, **k))
    with pytest.raises(PoolError) as error:
        cb.heldout_side(frames, pins, built.gate["thresholds"], built.ccfg, built.gate["weights"])
    assert seen == [1]
    where = [(frame_.filename.rsplit("/", 1)[-1], frame_.name) for frame_ in traceback.extract_tb(error.value.__traceback__)]
    assert ("counts_pool.py", "gate_pool") in where
    words = "disagree" if fault == "multiturn_in_pool" else "heldout_B: in_gate_pool is true"
    assert words in str(error.value)


def test_planted_faults_rest_on_gate_pool(built, synthetic, monkeypatch, tmp_path):
    """With gate_pool's checks taken away, the rehearsal's planted pool faults would no longer be caught: the
    rehearsal relies on the real function, not a copy of it."""
    import shutil

    from amon.cascade import counts_pool

    syn, _, pins, work = synthetic
    shutil.copytree(work / "stores", tmp_path / "stores")
    found = counts_stage.planted_faults(tmp_path, syn, pins, built.gate["thresholds"], built.ccfg, built.gate["weights"])
    assert found["fault_multiturn_in_pool"] is True and found["fault_b_in_pool"] is True

    def unchecked(frame, pins_, *, turns=True):
        split = frame["split"].astype(str).to_numpy()
        keep = ~((split == "heldout_A2") & ~frame["in_gate_pool"].astype(bool).to_numpy())
        return frame.loc[keep]

    monkeypatch.setattr(cb, "gate_pool", unchecked)
    monkeypatch.setattr(counts_pool, "gate_pool", unchecked)
    # The multi-turn row then reaches set A, whose size check stops it as a CountsError, not as a pool fault: the
    # rehearsal's check would fail rather than pass. The true flag on a B row is not caught at all.
    with pytest.raises(CountsError, match="set A holds"):
        counts_stage.planted_faults(tmp_path, syn, pins, built.gate["thresholds"], built.ccfg, built.gate["weights"])

    def b_only(work, syn_, pins_, thresholds, cfg, weights):
        frames = {k: v.copy() for k, v in syn_.frames.items()}
        frames["heldout_B"].loc[frames["heldout_B"].index[0], "in_gate_pool"] = True
        try:
            cb.heldout_side(frames, pins_, thresholds, cfg, weights)
            return False
        except PoolError:
            return True

    assert b_only(tmp_path, syn, pins, built.gate["thresholds"], built.ccfg, built.gate["weights"]) is False


def test_language_file_changed_byte_is_refused_by_gateinputs(tmp_path, monkeypatch):
    """One flipped byte in c_language_groups.parquet stops the real GateInputs read, as for the probe and Llama Guard
    stores (test_gate_inputs.test_refuses_a_changed_byte_in_either_store)."""
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = build_gate(tmp_path)
    monkeypatch.setattr(amon.guard, "repo_root", lambda: fx.repo)
    assert gate_inputs(fx).frame("heldout_C", ["lg_group", "language"], PURPOSE)["lg_group"].notna().all()
    path = fx.data / "guard_inputs" / "llama-guard-3-8b@7327bd9" / "c9c2c6e" / "c_language_groups.parquet"
    original = path.read_bytes()
    changed = bytearray(original)
    changed[len(changed) // 2] ^= 0x01
    path.write_bytes(bytes(changed))
    with pytest.raises(InputError, match="c_language_groups.parquet is [0-9a-f]{64}, the pin is"):
        gate_inputs(fx).frame("heldout_C", ["lg_group"], PURPOSE)
    path.write_bytes(original)
    gate_inputs(fx).frame("heldout_C", ["lg_group"], PURPOSE)
