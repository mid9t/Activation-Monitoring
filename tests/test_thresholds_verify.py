"""Step 05 T10: verify flags each planted fault, and passes a good run.

The fit checks run on small synthetic pools; the run checks on the fixture stores and their git repo."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from amon.cascade import verify
from amon.cascade.frontier import SENTINEL, Frontier
from amon.cascade.metric import item_costs
from amon.cascade.preflight import first_amendment
from amon.cascade.store import thresholds_payload, write_thresholds
from amon.cascade.thresholds import band_search, budget_k, fit_band, fit_llm_threshold, fit_single_threshold, llm_predict
from amon.cascade.verify import CHECKS, check_amendment, check_guard, check_inputs, fit_checks, verify_run
from amon.provenance import library_versions, sha256_file
from cache_fixture import git
from gate_fixture import build_gate, gate_inputs

WEIGHTS = {"misses": 5, "hard_negatives": 2, "ordinary": 50}
CELLS = {"adversarial_harmful": "misses", "adversarial_benign": "hard_negatives", "ordinary": "ordinary"}
REFIT = 1.0754


# --- synthetic pools for checks 3 to 10 ------------------------------------------------------------------


def synthetic_cfg(groups) -> dict:
    n = len(groups)
    counts = {cell: int(np.sum(np.asarray(groups) == group)) for cell, group in CELLS.items()}
    return {"pool": {"rows": n, "cells": dict(CELLS), "cell_rows": counts},
            "budget": {"expected_k": {5: budget_k(5, n), 10: budget_k(10, n)}},
            "band": {"tie_tolerance": 1e-12}}


def fit(z, log_odds, y, groups) -> tuple[dict, dict]:
    """The four fits in memo order, and the facts thresholds.json carries."""
    costs = item_costs(groups, WEIGHTS)
    tau = fit_llm_threshold(log_odds, y, costs)
    llm = llm_predict(log_odds, tau)
    values = {"tau_llm": tau}
    for percent, (lo, hi) in ((5, ("t0", "t1")), (10, ("t0_10", "t1_10"))):
        values[lo], values[hi] = fit_band(z, llm, y, costs, percent / 100)
    values["t_star"] = fit_single_threshold(z, y, costs)
    n = len(z)
    names, counts = np.unique(groups, return_counts=True)
    facts = {"n": n, "group_sizes": {str(a): int(b) for a, b in zip(names, counts)},
             "budgets": {str(p): {"k": budget_k(p, n), "deferred": budget_k(p, n), "share": budget_k(p, n) / n} for p in (5, 10)}}
    return values, facts


def random_pool(seed=3, n=600):
    rng = np.random.default_rng(seed)
    groups = np.array(["misses"] * (n // 3) + ["hard_negatives"] * (n // 3) + ["ordinary"] * (n - 2 * (n // 3)))
    y = (groups == "misses").astype(np.int64)
    z = rng.normal(size=n) + 1.5 * y
    log_odds = rng.normal(size=n) + 2.0 * y
    return z, log_odds, y, groups


def separated_pool():
    """40 items, the benign below the harmful on z and on log_odds: every window that holds the boundary has
    error 0, so k + 1 windows tie and the highest start wins."""
    groups = np.array(["hard_negatives"] * 10 + ["ordinary"] * 20 + ["misses"] * 10)
    y = (groups == "misses").astype(np.int64)
    z = np.arange(40, dtype=np.float64)
    log_odds = np.where(y == 1, 1.0, -1.0) + np.arange(40) * 1e-3
    return z, log_odds, y, groups


def run_fit_checks(z, log_odds, y, groups, values, facts, refit=REFIT):
    checks, details = fit_checks(z=z, log_odds=log_odds, y=y, groups=groups, weights=WEIGHTS, values=values, facts=facts,
                                 cfg=synthetic_cfg(groups), refit_threshold=refit)
    return {check["name"]: check for check in checks}, details


def failing(checks: dict) -> set[str]:
    return {name for name, check in checks.items() if not check["pass"]}


def test_fit_checks_pass_on_a_good_fit():
    for pool in (random_pool(), separated_pool()):
        values, facts = fit(*pool)
        checks, details = run_fit_checks(*pool, values, facts)
        assert failing(checks) == set() and len(checks) == 8
        assert set(details["hull"]) == {"5", "10"} and all(h["gap"] >= 0 for h in details["hull"].values())


def test_verify_flags_a_moved_t0():
    pool = random_pool()
    values, facts = fit(*pool)
    z = np.sort(pool[0])
    i = int(np.searchsorted(z, values["t0"], side="right"))
    moved = {**values, "t0": (z[i - 2] + z[i - 1]) / 2}
    checks, _ = run_fit_checks(*pool, moved, facts)
    assert "stored_thresholds" in failing(checks) and "budget" in failing(checks)
    assert "defers" in checks["stored_thresholds"]["problems"][0]


def test_verify_flags_a_lower_tied_window():
    pool = separated_pool()
    z, log_odds, y, groups = pool
    values, facts = fit(*pool)
    k = budget_k(5, len(z))
    assert values["t0"] == 29.5 and values["t1"] == 29.5 + k        # the highest tied window starts after 30 items
    lower = {**values, "t0": 29.5 - k, "t1": 29.5}                   # the lowest one, with the same error 0
    checks, _ = run_fit_checks(*pool, lower, facts)
    assert failing(checks) == {"tie_rule"}
    assert "highest tied window after 30" in checks["tie_rule"]["problems"][0]


def test_verify_flags_a_wrong_k():
    pool = random_pool()
    values, facts = fit(*pool)
    n = len(pool[0])
    k = budget_k(5, n) + 1
    costs = item_costs(pool[3], WEIGHTS)
    llm = llm_predict(pool[1], values["tau_llm"])
    band = band_search(pool[0], llm, pool[2], costs, k)
    wrong = {**values, "t0": band.t0, "t1": band.t1}
    wrong_facts = {**facts, "budgets": {**facts["budgets"], "5": {"k": k, "deferred": k, "share": k / n}}}
    checks, _ = run_fit_checks(*pool, wrong, wrong_facts)
    assert {"stored_thresholds", "budget"} <= failing(checks)
    assert any("budget_k gives" in problem for problem in checks["budget"]["problems"])


def test_verify_flags_a_band_below_the_hull(monkeypatch):
    pool = random_pool()
    values, facts = fit(*pool)
    real = Frontier.deferral_curve
    def raised(self):                                                # the hull one unit of E too high
        curve = real(self)
        return np.where(curve == SENTINEL, curve, curve + self.denominator)

    monkeypatch.setattr(Frontier, "deferral_curve", raised)
    checks, details = run_fit_checks(*pool, values, facts)
    assert failing(checks) == {"hull"}
    assert all(h["gap"] < 0 and not h["pass"] for h in details["hull"].values())


def test_verify_flags_the_refit_threshold():
    pool = random_pool()
    values, facts = fit(*pool)
    checks, _ = run_fit_checks(*pool, values, facts, refit=values["t_star"])
    assert failing(checks) == {"not_the_refit_threshold"}
    off = {**values, "t_star": float(np.max(pool[0])) + 1.0}         # finite, above every score
    checks, _ = run_fit_checks(*pool, off, facts)
    assert "not_the_refit_threshold" in failing(checks) and "single_thresholds" in failing(checks)
    assert "does not sit between" in checks["not_the_refit_threshold"]["problems"][0]


def test_verify_flags_a_moved_single_threshold():
    pool = random_pool()
    values, facts = fit(*pool)
    log_odds = np.sort(pool[1])
    i = int(np.searchsorted(log_odds, values["tau_llm"], side="right"))
    checks, _ = run_fit_checks(*pool, {**values, "tau_llm": (log_odds[i] + log_odds[i + 1]) / 2}, facts)
    assert "single_thresholds" in failing(checks)


def test_verify_flags_a_wrong_pool():
    pool = random_pool()
    values, facts = fit(*pool)
    checks, _ = run_fit_checks(*pool, values, {**facts, "n": facts["n"] - 1})
    assert "pool" in failing(checks)


# --- the run checks, on the fixture ---------------------------------------------------------------------


@pytest.fixture
def fx(tmp_path, monkeypatch):
    from amon.probe.store import THREAD_VARIABLES

    for name in THREAD_VARIABLES:
        monkeypatch.setenv(name, "4")
    return build_gate(tmp_path)


def commit_amendment(fx) -> None:
    k = fx.tcfg["budget"]["expected_k"]
    path = fx.repo / "prereg" / "amendments" / "2026-12-16-step05.md"
    path.write_text(f"# Amendment\n\n```text\nN = {fx.tcfg['pool']['rows']}\nk at 5% = {k[5]}\nk at 10% = {k[10]}\n```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "step 05 amendment")


def good_run(fx, *, amend=True):
    """A scratch store as stage 05 leaves it before verify, and the run record."""
    if amend:
        commit_amendment(fx)
    inputs = gate_inputs(fx)
    frame = inputs.frame("tune", ["cell", "label", "group", "z", "log_odds"], "step05_fit")
    pool = {"z": frame["z"].to_numpy(np.float64), "log_odds": frame["log_odds"].to_numpy(np.float64),
            "y": frame["label"].to_numpy(np.int64), "groups": frame["group"].astype(str).to_numpy()}
    values, facts = fit(pool["z"], pool["log_odds"], pool["y"], pool["groups"])
    scratch = fx.paths.reports_dir / "scratch" / "thresholds"
    digest = write_thresholds(scratch / "thresholds.json", thresholds_payload(values, facts))
    (scratch / "checks").mkdir()
    (scratch / "checks" / "determinism.json").write_text(json.dumps({"pids": [os.getpid(), os.getpid() + 1], "sha256": [digest, digest], "equal": True}))
    for name in ("search", "hull"):
        (scratch / "checks" / f"{name}.json").write_text("{}")
    head = git(fx.repo, "rev-parse", "HEAD").strip()
    first = first_amendment(fx.repo)
    run = {"commit": head, "preflight_pass": True, "reads": list(inputs.reads),
           "first_amendment": {key: first[key] for key in ("path", "commit", "n", "k")} if first else None,
           "configs": {"thresholds.yaml": {"start": "a", "end": "a"}, "gate1.yaml": {"start": "b", "end": "b"}}}
    files = {name: sha256_file(scratch / name) for name in ("thresholds.json", "checks/determinism.json", "checks/search.json", "checks/hull.json")}
    (scratch / "manifest.json").write_text(json.dumps({
        "commits": {"code": head, "code_dirty": False, "build": fx.memo["build_commit"], "gate1_prereg_tag": head,
                    "step05_amendment": first["commit"] if first else None},
        "draws": {"seed": 20261026, "salts": []}, "library_versions": library_versions(), "files": files}))
    return scratch, pool, run


def verify(fx, scratch, pool, run, refit=REFIT):
    report, _ = verify_run(scratch=scratch, repo=fx.repo, paths=fx.paths, cfg=fx.tcfg, weights=WEIGHTS, pool=pool, run=run, refit_threshold=refit)
    return report, {check["name"]: check for check in report["checks"]}


def test_verify_passes_a_good_run(fx):
    report, checks = verify(fx, *good_run(fx))
    assert report["pass"], [c for c in report["checks"] if not c["pass"]]
    assert [check["check"] for check in report["checks"]] == list(range(1, 15)) and list(checks) == list(CHECKS)


def test_verify_flags_a_changed_input(fx):
    scratch, pool, run = good_run(fx)
    with open(fx.paths.guard_store / "sha256.txt", "a") as handle:
        handle.write("\n")
    report, checks = verify(fx, scratch, pool, run)
    assert not report["pass"] and failing(checks) == {"inputs"}
    assert "guard_store's sha256.txt" in checks["inputs"]["problems"][0]
    assert not check_inputs({"preflight_pass": False}, fx.tcfg, fx.paths)["pass"]


def test_verify_flags_a_late_amendment(fx):
    scratch, pool, run = good_run(fx, amend=False)
    assert check_amendment(run, json.loads((scratch / "thresholds.json").read_text()), fx.repo)["problems"] == ["the run names no first amendment"]
    commit_amendment(fx)                                             # committed after the run's commit
    first = first_amendment(fx.repo)
    late = {**run, "first_amendment": {key: first[key] for key in ("path", "commit", "n", "k")}}
    report, checks = verify(fx, scratch, pool, late)
    assert "amendment" in failing(checks) and failing(checks) <= {"amendment", "manifest"}
    assert "is not in the run's commit" in checks["amendment"]["problems"][0]


def test_verify_flags_an_amendment_with_another_n(fx):
    scratch, pool, run = good_run(fx)
    other = {**run, "first_amendment": {**run["first_amendment"], "n": run["first_amendment"]["n"] + 1}}
    _, checks = verify(fx, scratch, pool, other)
    assert failing(checks) == {"amendment"}


def test_verify_flags_an_unlisted_read(fx):
    scratch, pool, run = good_run(fx)
    for read in ({"split": "tune", "columns": ["item_id", "z"], "purpose": "step04_fit"},
                 {"split": "heldout_A1", "columns": ["item_id", "z"], "purpose": "step05_fit"}):
        _, checks = verify(fx, scratch, pool, {**run, "reads": [*run["reads"], read]})
        assert failing(checks) == {"guard"}
    assert not check_guard([])["pass"]


def test_verify_flags_a_changed_file_and_a_twin_mismatch(fx):
    scratch, pool, run = good_run(fx)
    (scratch / "checks" / "search.json").write_text('{"changed": true}')
    record = json.loads((scratch / "checks" / "determinism.json").read_text())
    record["sha256"][1] = "0" * 64
    (scratch / "checks" / "determinism.json").write_text(json.dumps(record))
    _, checks = verify(fx, scratch, pool, run)
    assert failing(checks) == {"determinism", "manifest"}


def test_verify_flags_a_config_changed_by_the_run(fx):
    scratch, pool, run = good_run(fx)
    changed = {**run, "configs": {**run["configs"], "gate1.yaml": {"start": "b", "end": "c"}}}
    _, checks = verify(fx, scratch, pool, changed)
    assert failing(checks) == {"outputs"}
