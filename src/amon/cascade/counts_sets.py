"""Step 06: one set's counts, intervals, DEFF and detectable gain (design: Conditions; Intervals; T5 to T7).

A set is a frame of rows with label, group, token_count, z and log_odds, and the split each row came from. Its
schemes are resampling plans. Every scheme starts from the config's seed (1), and every statistic of the set shares
each scheme's draws. The point estimate is the full sample's value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from amon.cascade.counts_compute import (BUDGETS, CountsError, calls, deff, errors_in_whole_numbers, gain, set_columns,
                                         statistics)
from amon.cascade.counts_resample import Plan, interval, mixed_plan, plan, resample_totals

COUNT_STATS = ("F", "U", "I", "R")


def arrays(frame: pd.DataFrame) -> dict:
    return {"z": frame["z"].to_numpy(dtype=np.float64), "log_odds": frame["log_odds"].to_numpy(dtype=np.float64),
            "y": frame["label"].to_numpy().astype(np.int64), "groups": frame["group"].astype(str).to_numpy(),
            "tokens": frame["token_count"].to_numpy().astype(np.int64), "split": frame["split"].astype(str).to_numpy()}


# --- schemes --------------------------------------------------------------------------------------------------


def item_plan(frame: pd.DataFrame) -> Plan:
    """Rows within each error group (memo section 13)."""
    return plan(len(frame), strata=frame["group"].astype(str).to_numpy())


def cluster_plan(frame: pd.DataFrame, column: str) -> Plan:
    """Whole clusters within each error group, first-seen order (report-only users or group ids, D3)."""
    return plan(len(frame), strata=frame["group"].astype(str).to_numpy(), clusters=frame[column].astype(str).to_numpy())


def a_plan(frame: pd.DataFrame, a1_column: str | None) -> Plan:
    """A: A1 by `a1_column` (template_id or request_id), or by item when None; A2 by item; drawn separately (D1)."""
    split = frame["split"].astype(str).to_numpy()
    spec = {name: None for name in np.unique(split)}
    if a1_column is not None and "heldout_A1" in spec:
        spec["heldout_A1"] = frame[a1_column].astype(str).to_numpy()
    return mixed_plan(len(frame), split, spec)


# --- one set ---------------------------------------------------------------------------------------------------


def summarize(name: str, frame: pd.DataFrame, thresholds: dict, weights: dict, *, metric: str, schemes: dict[str, Plan],
              decides: str, B: int, seed: int, label: str, note: str | None = None) -> tuple[dict, dict, dict]:
    """The set's counts and intervals. Returns (payload, boots {scheme: (B, q) totals}, per-row calls)."""
    if decides not in schemes:
        raise CountsError(f"{name}: the deciding scheme {decides!r} is not among {sorted(schemes)}")
    a = arrays(frame)
    n = len(frame)
    if n == 0:
        raise CountsError(f"{name} has no rows")
    called = calls(a["z"], a["log_odds"], a["y"], thresholds)
    names, columns = set_columns(a["y"], a["groups"], a["tokens"], called)
    full = columns.sum(axis=0)
    point, _ = statistics(full, names, metric, weights)
    whole = errors_in_whole_numbers(a["y"], a["groups"], called, metric, weights)
    budgets = {}
    for budget in BUDGETS:
        col = {key: int(full[names.index(f"{key}{budget}")]) for key in ("D", "F", "U", "I")}
        r = col["F"] + col["U"] + col["I"]
        budgets[str(budget)] = {"N": n, "D": col["D"], "F": col["F"], "U": col["U"], "I": col["I"], "R": r,
                                "F_over_R": float(point[f"F_over_R_{budget}"]),
                                "deferral_items": float(point[f"deferral_items_{budget}"]),
                                "deferral_tokens": float(point[f"deferral_tokens_{budget}"]),
                                "probe_errors_inside_band": int(full[names.index(f"probe_err_band{budget}")])}
    boots, intervals, counts, zeros = {}, {}, {}, {}
    for scheme, p in schemes.items():
        if p.n != n:
            raise CountsError(f"{name}: scheme {scheme} covers {p.n} rows, the set {n}")
        totals = resample_totals(p, columns, B, seed)
        boots[scheme] = totals
        values, zero = statistics(totals, names, metric, weights)
        intervals[scheme] = {stat: interval(sample) for stat, sample in values.items()}
        counts[scheme] = {f"{key}_{budget}": [bound * n for bound in intervals[scheme][f"{key}_share_{budget}"]]
                          for budget in BUDGETS for key in COUNT_STATS}
        zeros[scheme] = zero
    five = budgets["5"]
    payload = {
        "set": name, "label": label, "metric": metric, "n": n,
        "rows_by_split": {str(k): int(v) for k, v in zip(*np.unique(a["split"], return_counts=True))},
        "condition_a": {"probe_error": float(point["probe_error"]), "llm_error": float(point["llm_error"]),
                        "difference_probe_minus_llm": float(point["difference_probe_minus_llm"]), "whole_numbers": whole},
        "budgets": budgets,
        "decides_scheme": decides,
        "intervals": intervals,
        "count_intervals": counts,
        "zero_R_resamples": zeros,
        "resamples": {scheme: {"B": int(B), "seed": int(seed), "clustered": bool(p.clustered),
                               "strata": len(p.strata), "units": [int(s.n_clusters) for s in p.strata]} for scheme, p in schemes.items()},
        "boot_columns": names,
        # The keys stages 08 and 09 read keep their names: the 5% band's counts.
        "F": five["F"], "U": five["U"], "I": five["I"], "R": five["R"], "n_deferred": five["D"],
    }
    if note:
        payload["note"] = note
    return payload, boots, called


def share_samples(totals: np.ndarray, names: list[str], key: str) -> np.ndarray:
    """A count's share of N in each resample (F / N for DEFF)."""
    return totals[:, names.index(key)] / totals[:, names.index("n")]


def add_deff_and_gain(payload: dict, boots: dict, *, clustered: str, items: str, weight: float, factor: float,
                      budget: int = 5) -> dict:
    """DEFF on F / N at the 5% band (D2): the clustered scheme's variance over the item scheme's, both drawn the same
    way apart from A1. Then m, the gain and delta (D11). Writes them into the payload and returns them."""
    names = payload["boot_columns"]
    key = f"F{budget}"
    d = deff(share_samples(boots[clustered], names, key), share_samples(boots[items], names, key))
    d["schemes"] = {"clustered": clustered, "items": items}
    d["statistic"] = f"F / N at the {budget}% band"
    row = payload["budgets"][str(budget)]
    g = gain(row["D"], row["F"], d["deff"], weight, payload["n"], factor)
    payload.update(deff=d["deff"], deff_detail=d, deff_below_one=d["below_one"], m=g["m"], gain=g["gain"], delta=g["delta"],
                   gain_detail=g)
    return payload


def deff_beside(payload: dict, boots: dict, *, clustered: str, items: str, key: str, label: str) -> dict:
    """A DEFF reported beside the deciding one, never used (A1's own, or pooled A on the probe's error rate)."""
    names = payload["boot_columns"]
    if key == "probe_error":
        groups = [n_.split(":", 1)[1] for n_ in names if n_.startswith("n:")]

        def rate(totals):
            return sum(totals[:, names.index(f"probe_err:{g}")] for g in groups) / totals[:, names.index("n")]

        d = deff(rate(boots[clustered]), rate(boots[items]))
    else:
        d = deff(share_samples(boots[clustered], names, key), share_samples(boots[items], names, key))
    d.update(label=label, statistic=key, schemes={"clustered": clustered, "items": items})
    return d


SENSITIVITY = "sensitivity, not a decision"


def sensitivity_payload(frame: pd.DataFrame, thresholds: dict, weights: dict, *, B: int, seed: int) -> tuple[dict, dict]:
    """(a) and (b) for A with every A2 row (I-75, pool A amendment section 4): A1 by template and all A2 rows by item,
    drawn separately. No DEFF, detectable gain or discount: no multi-turn row is in the hand-check draw."""
    payload, boots, _ = summarize("A_all", frame, thresholds, weights, metric="rate", schemes={"templates": a_plan(frame, "template_id")},
                                  decides="templates", B=B, seed=seed, label=SENSITIVITY, note="100 templates on A1")
    return payload, boots
