"""Step 05 T12: the fit with the removed tune rows (I-19), report only, on the fixture stores."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import amon.cascade.inputs as inputs_module
from amon.cascade.removed import RemovedError, run_removed, snapshot
from amon.cascade.store import ThresholdsError
from amon.cascade.thresholds import budget_k
from cache_fixture import git
from gate_fixture import SIDECAR_TUNE, build_gate, fit_store

DATA_COLUMNS = {"status", "label", "group", "z", "log_odds"}


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    return fit_store(build_gate(tmp_path))


def run(fx, **changes):
    return run_removed(repo=fx.repo, cfg=fx.tcfg, probe_cfg=fx.cfg, gate=changes.get("gate", fx.gate), paths=fx.paths, log=lambda line: None)


def sidecar(fx) -> tuple[list[str], set[str]]:
    """sidecar_removed's ids, and those of its tune rows."""
    ids = (fx.processed / "splits" / "sidecar_removed.ids").read_text().split()
    items = pd.read_parquet(fx.processed / "items.parquet", columns=["item_id", "role", "cell"]).set_index("item_id").loc[ids]
    tune = set(items.index[(items["role"] == "tune") & items["cell"].isin(list(SIDECAR_TUNE))])
    return ids, tune


def test_removed_fit_needs_the_second_amendment(fx, monkeypatch):
    git(fx.repo, "rm", "-q", "prereg/amendments/2026-12-17-step05-thresholds.md")
    git(fx.repo, "commit", "-q", "-m", "no second amendment")
    monkeypatch.setattr(inputs_module, "GateInputs", lambda *a, **k: pytest.fail("a store was opened"))
    with pytest.raises(ThresholdsError, match="second step 05 amendment"):
        run(fx)
    assert not (fx.paths.reports_dir / "removed_items.json").exists()


def test_removed_fit_recounts_groups_and_k(fx):
    report = run(fx)
    n = fx.tcfg["pool"]["rows"] + sum(SIDECAR_TUNE.values())
    assert report["pass"] and report["pool"]["rows"] == n and report["pool"]["removed_rows"] == sum(SIDECAR_TUNE.values())
    assert report["pool"]["removed_by_cell"] == SIDECAR_TUNE
    want = {fx.tcfg["pool"]["cells"][cell]: rows + SIDECAR_TUNE.get(cell, 0) for cell, rows in fx.tcfg["pool"]["cell_rows"].items()}
    assert report["pool"]["group_sizes"] == want
    assert report["pool"]["k"] == {"5": budget_k(5, n), "10": budget_k(10, n)}
    assert {int(p): k for p, k in report["pool"]["expected_k"].items()} == {5: budget_k(5, n), 10: budget_k(10, n)}
    assert all(entry["deferred"] == entry["k"] for entry in report["deferral_on_the_larger_pool"].values())
    assert [check["check"] for check in report["checks"]] == list(range(3, 11)) and all(c["pass"] for c in report["checks"])
    primary = report["on_the_primary_pool"]["policies"]
    for name, entry in primary.items():
        assert entry["changed"] == entry["benign_to_harmful"] + entry["harmful_to_benign"]
    written = json.loads((fx.paths.reports_dir / "removed_items.json").read_text())
    assert written["thresholds"].keys() == {"tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10"}
    with pytest.raises(RemovedError, match="runs once"):
        run(fx)


class Spy:
    """A memmap stand-in that records which positions are read."""

    def __init__(self, array, seen):
        self.array, self.seen = array, seen

    def __len__(self):
        return len(self.array)

    def __getitem__(self, key):
        self.seen.append(np.asarray(key).tolist())
        return self.array[key]


def test_removed_fit_opens_no_other_role(fx, monkeypatch):
    """status, label, group, z and log_odds are never read for a sidecar row that is not a removed tune row. Only
    item_id, role and cell are read for every sidecar row, to find the tune rows."""
    ids, tune = sidecar(fx)
    others = set(ids) - tune
    assert others and len(tune) == sum(SIDECAR_TUNE.values())
    parquet, positions = [], []
    real_read, real_load = pd.read_parquet, np.load

    def read(path, *args, **kwargs):
        filters = kwargs.get("filters")
        listed = set(filters[0][2]) if filters else None
        parquet.append((str(path), tuple(kwargs.get("columns") or ()), listed))
        return real_read(path, *args, **kwargs)

    def load(path, *args, **kwargs):
        array = real_load(path, *args, **kwargs)
        return Spy(array, positions) if "sidecar_removed" in str(path) else array

    monkeypatch.setattr(inputs_module.pd, "read_parquet", read)
    monkeypatch.setattr(inputs_module.np, "load", load)
    run(fx)
    sidecar_reads = [entry for entry in parquet if entry[2] is not None and entry[2] & set(ids)]
    assert sidecar_reads
    for path, columns, listed in sidecar_reads:
        if DATA_COLUMNS & set(columns):
            assert listed <= tune, (path, columns, sorted(listed & others))
        else:
            assert set(columns) <= {"item_id", "role", "cell"}, (path, columns)
    assert any(set(columns) == {"item_id", "role", "cell"} and listed == set(ids) for _, columns, listed in sidecar_reads)
    assert not [entry for entry in parquet if "sidecar_removed" in entry[0] and (entry[2] is None or entry[2] - tune)]
    order = {item: i for i, item in enumerate(ids)}
    assert positions == [sorted(order[item] for item in tune)]


def test_removed_fit_leaves_the_store_unchanged(fx):
    before = {"thresholds": snapshot(fx.paths.store_dir), "probe": snapshot(fx.paths.probe_store), "guard": snapshot(fx.paths.guard_store)}
    report = run(fx)
    after = {"thresholds": snapshot(fx.paths.store_dir), "probe": snapshot(fx.paths.probe_store), "guard": snapshot(fx.paths.guard_store)}
    assert before == after and report["stores_unchanged"]
    assert report["stores_before"]["thresholds_store"] == before["thresholds"] and report["stores_after"]["probe_store"] == before["probe"]
    assert (fx.paths.reports_dir / "removed_items.json").is_file()
