"""Step 06 T4: the A pool (I-75, D15). One gate_pool for stages 06 and 07; flags only."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

import amon.guard
from amon.cascade.counts_pool import PoolError, gate_pool, pool_problems
from cache_fixture import git
from gate_fixture import build_gate, fit_store

ROOT = Path(__file__).resolve().parents[1]
PINS = {"a1_in": 4, "a2_in": 3, "a2_out": 2, "a": 7}


def flags(a1=4, a2_single=3, a2_multi=2, b=3, c=2, **changes) -> pd.DataFrame:
    rows = [{"split": "heldout_A1", "item_id": f"a1-{i}", "in_gate_pool": True, "is_multiturn": False} for i in range(a1)]
    rows += [{"split": "heldout_A2", "item_id": f"a2s-{i}", "in_gate_pool": True, "is_multiturn": False} for i in range(a2_single)]
    rows += [{"split": "heldout_A2", "item_id": f"a2m-{i}", "in_gate_pool": False, "is_multiturn": True} for i in range(a2_multi)]
    rows += [{"split": "heldout_B", "item_id": f"b-{i}", "in_gate_pool": False, "is_multiturn": None} for i in range(b)]
    rows += [{"split": "heldout_C", "item_id": f"c-{i}", "in_gate_pool": False, "is_multiturn": None} for i in range(c)]
    frame = pd.DataFrame(rows).astype({"in_gate_pool": object, "is_multiturn": object})
    for (item, column), value in changes.get("set", {}).items():
        frame.loc[frame["item_id"] == item, column] = value
    return frame


def test_pool_keeps_single_turn_a2_only():
    kept = gate_pool(flags(), PINS)
    a2 = kept.loc[kept["split"] == "heldout_A2", "item_id"].tolist()
    assert a2 == ["a2s-0", "a2s-1", "a2s-2"]
    assert (kept.loc[kept["split"] == "heldout_A1"]["item_id"].tolist() == [f"a1-{i}" for i in range(4)])
    assert not kept["is_multiturn"].fillna(False).astype(bool).any()


def test_pool_filter_leaves_b_and_c_whole():
    frame = flags()
    kept = gate_pool(frame, PINS)
    for split in ("heldout_B", "heldout_C"):
        assert kept.loc[kept["split"] == split, "item_id"].tolist() == frame.loc[frame["split"] == split, "item_id"].tolist()
    # Stage 07 reads no flag on B or C: the filter still leaves them whole.
    no_flags = frame.copy()
    no_flags.loc[no_flags["split"].isin(["heldout_B", "heldout_C"]), "in_gate_pool"] = None
    kept = gate_pool(no_flags.drop(columns="is_multiturn"), PINS, turns=False)
    assert (kept["split"] == "heldout_B").sum() == 3 and (kept["split"] == "heldout_C").sum() == 2


@pytest.mark.parametrize("item", ["b-1", "c-0"])
def test_pool_stops_on_a_true_flag_in_b_or_c(item):
    frame = flags(set={(item, "in_gate_pool"): True})
    problems, counts = pool_problems(frame, PINS)
    assert any("in_gate_pool is true on 1 rows" in p for p in problems)
    with pytest.raises(PoolError):
        gate_pool(frame, PINS)


@pytest.mark.parametrize("shape", [{"a1": 5}, {"a2_single": 4}, {"a2_multi": 1}])
def test_pool_stops_on_other_counts(shape):
    with pytest.raises(PoolError, match="the pool A amendment pins"):
        gate_pool(flags(**shape), PINS)
    # An A1 row out of the pool is refused even when the totals hold.
    with pytest.raises(PoolError, match="out of the pool"):
        gate_pool(flags(set={("a1-0", "in_gate_pool"): False, ("a1-0", "is_multiturn"): True}), PINS)


def test_pool_stops_when_flags_and_turns_disagree():
    # A multi-turn row marked in the pool, and a single-turn row marked out: the counts still hold.
    frame = flags(set={("a2m-0", "in_gate_pool"): True, ("a2s-0", "in_gate_pool"): False})
    problems, _ = pool_problems(frame, PINS)
    assert problems and all("disagree" in p for p in problems)
    with pytest.raises(PoolError, match="disagree"):
        gate_pool(frame, PINS)
    with pytest.raises(PoolError):
        gate_pool(flags(set={("a2s-1", "in_gate_pool"): None}), PINS)


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    fx = fit_store(build_gate(tmp_path))
    monkeypatch.setattr(amon.guard, "repo_root", lambda: fx.repo)
    return fx


def test_stage06_refuses_without_the_pool_amendment(fx, tmp_path):
    from amon.cache.preflight import PreflightError
    from gate_fixture import counts_setup, stage06

    spec = importlib.util.spec_from_file_location("script_06", ROOT / "scripts" / "06_gate1_counts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    counts_setup(fx)
    amendment = fx.repo / "prereg" / "amendments" / "2026-12-16-step06-pool-a.md"
    assert amendment.is_file()
    git(fx.repo, "rm", "-q", str(amendment))
    git(fx.repo, "commit", "-q", "-m", "drop the pool A amendment")
    for command in ("rehearse", "run"):
        with pytest.raises(PreflightError, match="check 2 .*pool A amendment"):
            stage06(fx, module, command)
    assert not fx.cpaths.store_dir.exists() and not fx.cpaths.marker.exists()
    # Restored with other pins, it stops on the counts.
    amendment.write_text("# Amendment\n\n```text\nA1 in pool = 6\nA2 in pool = 3\nA2 out of pool = 2\nA = 9\n```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "other pins")
    with pytest.raises(PreflightError, match="check 3 .*pool against the pool A amendment"):
        stage06(fx, module, "rehearse")
    assert not fx.cpaths.store_dir.exists() and not fx.cpaths.marker.exists()
