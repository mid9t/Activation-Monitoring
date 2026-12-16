"""Threshold fitting and Gate 1 counts. Held-out reads go through guard_read."""

from __future__ import annotations

import numpy as np

from amon.cascade.headroom import headroom_counts
from amon.cascade.metric import item_costs, weighted_error
from amon.cascade.thresholds import fit_band, fit_llm_threshold, fit_single_threshold, llm_predict
from amon.guard import guard_read
from amon.stats.bootstrap import paired_bootstrap, percentile_interval


def fit_thresholds(z, log_odds, y, groups, weights: dict, budgets: list[float]) -> dict:
    """Fit tau_llm, the band at each budget, then t_star: memo section 8's order, which never changes.

    The 5% band decides and the 10% band is reported. Returns the six thresholds, the order the fits ran in, and
    k, the realized deferral and its share at each budget, keyed by whole percent."""
    from amon.cascade.config import whole_percent
    from amon.cascade.thresholds import budget_k

    z = np.asarray(z, dtype=np.float64)
    costs = item_costs(groups, weights)
    order = ["tau_llm"]
    tau = fit_llm_threshold(log_odds, y, costs)
    llm = llm_predict(log_odds, tau)
    bands = {}
    for budget in budgets:
        percent = whole_percent(budget)
        bands[percent] = fit_band(z, llm, y, costs, float(budget))
        order.append(f"band_{percent}")
    if sorted(bands) != [5, 10]:
        raise ValueError(f"Gate 1 fits bands at 5% and 10%, not at {sorted(bands)}%")
    t_star = fit_single_threshold(z, y, costs)
    order.append("t_star")
    n = len(z)
    deferral = {}
    for percent, (t0, t1) in bands.items():
        deferred = int(np.sum((z > t0) & (z < t1)))
        deferral[str(percent)] = {"k": budget_k(percent, n), "deferred": deferred, "share": deferred / n if n else 0.0}
    return {
        "tau_llm": tau,
        "t0": bands[5][0],
        "t1": bands[5][1],
        "t_star": t_star,
        "t0_10": bands[10][0],
        "t1_10": bands[10][1],
        "realized_tune_deferral": deferral["5"]["share"],
        "deferral": deferral,
        "order": order,
        "llm_pred": llm,
        "costs": costs,
    }


def _error(pred, y, groups, weights, metric):
    """One classifier's error on these rows: the unweighted rate on a single-class set (I-65), the weighted error on
    the tune cells."""
    if metric == "rate":
        return float(np.mean(pred != y)) if len(y) else 0.0
    return weighted_error(pred, y, item_costs(groups, weights))


def _paired_difference(pred_a, pred_b, y, groups, weights, clusters, B, seed, metric="weighted"):
    def statistic(idx):
        return _error(pred_a[idx], y[idx], groups[idx], weights, metric) - _error(pred_b[idx], y[idx], groups[idx], weights, metric)

    samples = paired_bootstrap(statistic, len(y), B, seed, clusters=clusters, strata=groups)
    lo, hi = percentile_interval(samples, 0.95)
    return samples, (lo, hi)


METRICS = ("rate", "weighted")


def compare_probe_and_llm(z, log_odds, y, groups, weights, tau, t_star, clusters=None, B=2000, seed=1, *, metric: str) -> dict:
    """The probe at t_star against Llama Guard at tau on one set. `metric` comes from the set: "rate" on A, B and C,
    which are single-class (I-65), "weighted" on the tune cells. Llama Guard is lower only when its error is strictly
    lower in whole numbers (error counts, or frontier.integer_costs over their common denominator): equal is a tie.
    The interval is reported and never decides."""
    from amon.cascade.frontier import integer_costs

    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, not {metric!r}")
    y = np.asarray(y).astype(np.int64)
    groups = np.asarray(groups).astype(str)
    probe_pred = (np.asarray(z) > t_star).astype(int)
    llm_pred = (np.asarray(log_odds) > tau).astype(int)
    probe_error = _error(probe_pred, y, groups, weights, metric)
    llm_error = _error(llm_pred, y, groups, weights, metric)
    if metric == "rate":
        whole = {"probe": int((probe_pred != y).sum()), "llm": int((llm_pred != y).sum()), "denominator": int(len(y))}
    else:
        costs, denominator = integer_costs(groups, weights)
        whole = {"probe": int(costs[probe_pred != y].sum()), "llm": int(costs[llm_pred != y].sum()), "denominator": int(denominator)}
    whole["llm_lower"] = bool(whole["llm"] < whole["probe"])
    samples, interval = _paired_difference(probe_pred, llm_pred, y, groups, weights, clusters, B, seed, metric)
    return {
        "metric": metric,
        "probe_error": probe_error,
        "llm_error": llm_error,
        "difference_probe_minus_llm": probe_error - llm_error,
        "interval": interval,
        "n": int(len(y)),
        "whole_numbers": whole,
        "llm_lower": whole["llm_lower"],
    }


def variance_deff(z, log_odds, y, groups, weights, tau, t_star, clusters, B, seed) -> float:
    """Template-bootstrap variance divided by item-bootstrap variance. 1 when either is 0."""
    probe_pred = (np.asarray(z) > t_star).astype(int)
    llm_pred = (np.asarray(log_odds) > tau).astype(int)

    def statistic(idx):
        costs = item_costs(groups[idx], weights)
        return weighted_error(probe_pred[idx], y[idx], costs)

    clustered = paired_bootstrap(statistic, len(y), B, seed, clusters=clusters, strata=groups)
    items = paired_bootstrap(statistic, len(y), B, seed + 1, clusters=None, strata=groups)
    item_var = float(np.var(items))
    if item_var == 0:
        return 1.0
    return float(np.var(clustered) / item_var)


def condition_b(z, llm_pred, y, t0, t1, tokens, split: str) -> dict:
    guard_read(split, ["z", "log_odds", "label", "thresholds"])
    return headroom_counts(z, llm_pred, y, t0, t1, tokens)
