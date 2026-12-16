"""Step 06 statistics (design: Conditions (a) and (b); Intervals, DEFF and the detectable gain; T5 to T7).

Every number of a set comes from whole-number columns summed over rows, once on the full sample and once per
resample, so the point estimate is the full-sample value and every statistic of a resample shares its draws.

Calls. The probe alone calls harmful when z > t_star; Llama Guard when log_odds > tau_llm. At each budget the band
(t0, t1) is open: z <= t0 is called benign, z >= t1 harmful, and Llama Guard decides inside. Outside the band a wrong
call is F when Llama Guard is right and U when it is wrong; inside, Llama Guard's wrong call is I.
"""

from __future__ import annotations

import math

import numpy as np

BUDGETS = (5, 10)
BAND_KEYS = {5: ("t0", "t1"), 10: ("t0_10", "t1_10")}
REGIONS = ("below", "band", "above")
OUTCOMES = ("right", "F", "U", "I")


class CountsError(RuntimeError):
    """A count or statistic is not what the rules give. The stage stops."""


# --- calls ---------------------------------------------------------------------------------------------------


def calls(z, log_odds, y, thresholds: dict) -> dict:
    """Per-row calls and outcomes at both budgets. Regions and outcomes are strings, as the item tables hold them."""
    z = np.asarray(z, dtype=np.float64)
    log_odds = np.asarray(log_odds, dtype=np.float64)
    y = np.asarray(y).astype(np.int64)
    probe = (z > thresholds["t_star"]).astype(np.int64)
    llm = (log_odds > thresholds["tau_llm"]).astype(np.int64)
    out = {"probe_pred": probe, "llm_pred": llm}
    for budget in BUDGETS:
        lo, hi = (thresholds[key] for key in BAND_KEYS[budget])
        below, above = z <= lo, z >= hi
        band = ~(below | above)
        cascade = np.where(above, 1, np.where(below, 0, llm))
        wrong = cascade != y
        outcome = np.full(len(z), "right", dtype=object)
        outcome[~band & wrong & (llm == y)] = "F"
        outcome[~band & wrong & (llm != y)] = "U"
        outcome[band & wrong] = "I"
        out[f"region_{budget}"] = np.where(below, "below", np.where(above, "above", "band")).astype(object)
        out[f"outcome_{budget}"] = outcome
    return out


# --- columns and statistics ----------------------------------------------------------------------------------


def column_names(groups) -> list[str]:
    names = ["n", "tokens"]
    for group in sorted(set(map(str, groups))):
        names += [f"n:{group}", f"probe_err:{group}", f"llm_err:{group}"]
    for budget in BUDGETS:
        names += [f"D{budget}", f"F{budget}", f"U{budget}", f"I{budget}", f"tokens_D{budget}", f"probe_err_band{budget}"]
    return names


def set_columns(y, groups, tokens, called: dict) -> tuple[list[str], np.ndarray]:
    """The (n, q) int64 matrix of per-row whole numbers, and its column names."""
    y = np.asarray(y).astype(np.int64)
    groups = np.asarray(groups).astype(str)
    tokens = np.asarray(tokens).astype(np.int64)
    names = column_names(groups)
    probe_wrong = called["probe_pred"] != y
    llm_wrong = called["llm_pred"] != y
    cols = {"n": np.ones(len(y), dtype=np.int64), "tokens": tokens}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        cols[f"n:{group}"] = mask
        cols[f"probe_err:{group}"] = mask & probe_wrong
        cols[f"llm_err:{group}"] = mask & llm_wrong
    for budget in BUDGETS:
        band = called[f"region_{budget}"] == "band"
        outcome = called[f"outcome_{budget}"]
        cols[f"D{budget}"] = band
        cols[f"F{budget}"] = outcome == "F"
        cols[f"U{budget}"] = outcome == "U"
        cols[f"I{budget}"] = outcome == "I"
        cols[f"tokens_D{budget}"] = np.where(band, tokens, 0)
        cols[f"probe_err_band{budget}"] = band & probe_wrong
    return names, np.column_stack([np.asarray(cols[name]).astype(np.int64) for name in names])


def ratio_samples(num, den) -> tuple[np.ndarray, int]:
    """num / den, 0 where den is 0, and how many such resamples there were (F / R, as in headroom_counts)."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    zero = den == 0
    out = np.zeros(np.broadcast(num, den).shape, dtype=np.float64)
    np.divide(num, den, out=out, where=~zero)
    return out, int(np.sum(zero))


def _col(totals: np.ndarray, names: list[str], name: str) -> np.ndarray:
    return totals[..., names.index(name)]


def error_values(totals, names, metric: str, weights: dict, which: str) -> np.ndarray:
    """A classifier's error: the unweighted rate on a single-class set (I-65), else the weighted error with each
    group's size counted in the sample (a group absent from a resample contributes 0)."""
    groups = [name.split(":", 1)[1] for name in names if name.startswith("n:")]
    if metric == "rate":
        errors = sum(_col(totals, names, f"{which}_err:{g}") for g in groups)
        return ratio_samples(errors, _col(totals, names, "n"))[0]
    if metric != "weighted":
        raise CountsError(f"unknown metric {metric!r}")
    value = np.zeros(np.shape(_col(totals, names, "n")), dtype=np.float64)
    for g in groups:
        value = value + float(weights[g]) * ratio_samples(_col(totals, names, f"{which}_err:{g}"), _col(totals, names, f"n:{g}"))[0]
    return value


def statistics(totals, names, metric: str, weights: dict) -> tuple[dict, dict]:
    """Every statistic of a set from its totals (one row per resample, or one vector for the full sample).
    Returns (values, resamples where R = 0 per budget)."""
    totals = np.asarray(totals)
    out = {"probe_error": error_values(totals, names, metric, weights, "probe"),
           "llm_error": error_values(totals, names, metric, weights, "llm")}
    out["difference_probe_minus_llm"] = out["probe_error"] - out["llm_error"]
    n = _col(totals, names, "n")
    zeros = {}
    for budget in BUDGETS:
        f, u, i, d = (_col(totals, names, f"{key}{budget}") for key in ("F", "U", "I", "D"))
        r = f + u + i
        out[f"F_share_{budget}"] = ratio_samples(f, n)[0]
        out[f"U_share_{budget}"] = ratio_samples(u, n)[0]
        out[f"I_share_{budget}"] = ratio_samples(i, n)[0]
        out[f"R_share_{budget}"] = ratio_samples(r, n)[0]
        out[f"F_over_R_{budget}"], zeros[str(budget)] = ratio_samples(f, r)
        out[f"deferral_items_{budget}"] = ratio_samples(d, n)[0]
        out[f"deferral_tokens_{budget}"] = ratio_samples(_col(totals, names, f"tokens_D{budget}"), _col(totals, names, "tokens"))[0]
    return out, zeros


# --- condition (a): whole numbers ----------------------------------------------------------------------------


def errors_in_whole_numbers(y, groups, called: dict, metric: str, weights: dict) -> dict:
    """Both classifiers' errors as whole numbers over one denominator: error counts on a single-class set, step 05's
    integer costs (frontier.integer_costs) on the tune cells. Equal is not lower."""
    from amon.cascade.frontier import integer_costs

    y = np.asarray(y).astype(np.int64)
    probe_wrong = called["probe_pred"] != y
    llm_wrong = called["llm_pred"] != y
    if metric == "rate":
        probe, llm, denominator = int(probe_wrong.sum()), int(llm_wrong.sum()), int(len(y))
    elif metric == "weighted":
        costs, denominator = integer_costs(np.asarray(groups).astype(str), weights)
        probe, llm = int(costs[probe_wrong].sum()), int(costs[llm_wrong].sum())
    else:
        raise CountsError(f"unknown metric {metric!r}")
    return {"probe": probe, "llm": llm, "denominator": int(denominator), "llm_lower": bool(llm < probe)}


def condition_a_verdict(sets: dict, min_wins: int) -> dict:
    """(a) passes with at least min_wins sets where Llama Guard is strictly lower, compared in whole numbers."""
    wins = sorted(name for name, row in sets.items() if row["whole_numbers"]["llm_lower"])
    return {"wins": wins, "n_wins": len(wins), "min_wins": int(min_wins), "pass": len(wins) >= int(min_wins)}


# --- DEFF, the detectable gain and delta (D2, D11, D17) ------------------------------------------------------


def deff(clustered, items) -> dict:
    """Var over the clustered resamples divided by Var over the item resamples (ddof 0). 1 when either variance is 0,
    with the reason. A value below 1 is kept and flagged (D17)."""
    clustered = np.asarray(clustered, dtype=np.float64)
    items = np.asarray(items, dtype=np.float64)
    # Every resample equal is a variance of 0: np.var can leave a rounding residue of 1e-34 on equal values.
    var_c = 0.0 if np.all(clustered == clustered[0]) else float(np.var(clustered))
    var_i = 0.0 if np.all(items == items[0]) else float(np.var(items))
    if var_c == 0 or var_i == 0:
        which = "clustered" if var_c == 0 else "item"
        return {"deff": 1.0, "var_clustered": var_c, "var_items": var_i, "below_one": False,
                "zero_variance": f"the {which} variance is 0, so DEFF is 1"}
    value = var_c / var_i
    return {"deff": value, "var_clustered": var_c, "var_items": var_i, "below_one": bool(value < 1.0), "zero_variance": None}


def gain(D: int, F: int, deff_value: float, weight: float, N: int, factor: float = 2.8) -> dict:
    """m = D + min(F, D); gain = 2.8 sqrt(m DEFF) items; delta = w / N x gain, in weighted-error units."""
    D, F, N = int(D), int(F), int(N)
    if min(D, F) < 0 or N <= 0:
        raise CountsError(f"D {D}, F {F} and N {N} must be whole numbers, N positive")
    m = D + min(F, D)
    value = float(factor) * math.sqrt(m * float(deff_value))
    return {"m": m, "D": D, "F": F, "deff": float(deff_value), "gain": value, "weight": float(weight), "N": N,
            "delta": float(weight) / N * value}
