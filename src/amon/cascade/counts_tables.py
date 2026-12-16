"""Step 06 descriptive tables (design: Descriptive tables; memo section 7; I-04, I-43, D12, D16, T8).

None of them enters a decision. Each stratum line gives n, Llama Guard's rate, the probe-alone rate, and F, U and I
at the 5% band, each with a bootstrap interval (templates on A1, items elsewhere, seed 1) and a Wilson interval
beside it. On A1 the Wilson column says it ignores clustering. Strata under 30 rows are pooled as "other", except on
A2, where every attack type is listed and lines under 30 rows carry counts with no interval.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from amon.cascade.counts_compute import calls
from amon.cascade.counts_resample import interval, multiplicities, plan, resample_totals, weighted_auroc
from amon.stats.wilson import wilson

WILSON = "Wilson"
WILSON_A1 = "Wilson (ignores clustering)"
OTHER = "other"
CATEGORIES = tuple(f"S{k}" for k in range(1, 15))
STAT_KEYS = ("llm", "probe", "F", "U", "I")


def _pool(strata: np.ndarray, min_n: int) -> np.ndarray:
    names, counts = np.unique(strata, return_counts=True)
    small = set(names[counts < min_n].tolist())
    return np.array([OTHER if value in small else value for value in strata.tolist()], dtype=object) if small else strata


def stratum_table(frame: pd.DataFrame, strata, thresholds: dict, *, B: int, seed: int, cluster_column: str | None = None,
                  min_n: int = 30, pool_small: bool = True, wilson_label: str = WILSON) -> pd.DataFrame:
    """One line per stratum, in sorted name order ("other" last). The rate is the share called harmful: recall on
    harmful rows, the false-positive rate on benign rows. Shares of n are given for F, U and I, and the counts."""
    strata = np.asarray(strata).astype(str)
    if pool_small:
        strata = _pool(strata, min_n)
    z = frame["z"].to_numpy(dtype=np.float64)
    y = frame["label"].to_numpy().astype(np.int64)
    called = calls(z, frame["log_odds"].to_numpy(dtype=np.float64), y, thresholds)
    groups = frame["group"].astype(str).to_numpy()
    columns = np.column_stack([np.ones(len(z), dtype=np.int64), called["llm_pred"], called["probe_pred"],
                               called["outcome_5"] == "F", called["outcome_5"] == "U", called["outcome_5"] == "I"]).astype(np.int64)
    names = sorted(set(strata.tolist()) - {OTHER}) + ([OTHER] if OTHER in set(strata.tolist()) else [])
    rows = []
    for name in names:
        mask = strata == name
        part = columns[mask]
        n = int(mask.sum())
        k = part.sum(axis=0)
        row = {"stratum": name, "n": n, "llm_rate": k[1] / n, "probe_rate": k[2] / n, "F": int(k[3]), "U": int(k[4]), "I": int(k[5]),
               "U_share": k[4] / n, "interval": "none", "wilson_label": wilson_label}
        for key, j in zip(STAT_KEYS, range(1, 6)):
            lo, hi = wilson(int(k[j]), n)
            row[f"{key}_wilson_lo"], row[f"{key}_wilson_hi"] = lo, hi
        if n >= min_n:
            clusters = frame.loc[mask, cluster_column].astype(str).to_numpy() if cluster_column else None
            totals = resample_totals(plan(n, strata=groups[mask], clusters=clusters), part, B, seed)
            share = totals[:, 1:] / totals[:, :1]
            for key, j in zip(STAT_KEYS, range(5)):
                lo, hi = interval(share[:, j])
                row[f"{key}_lo"], row[f"{key}_hi"] = lo, hi
            row["interval"] = "templates" if cluster_column == "template_id" else "items"
        else:
            for key in STAT_KEYS:
                row[f"{key}_lo"], row[f"{key}_hi"] = float("nan"), float("nan")
        rows.append(row)
    table = pd.DataFrame(rows)
    order = ["stratum", "n", "llm_rate", "llm_lo", "llm_hi", "llm_wilson_lo", "llm_wilson_hi", "probe_rate", "probe_lo", "probe_hi",
             "probe_wilson_lo", "probe_wilson_hi", "F", "F_lo", "F_hi", "F_wilson_lo", "F_wilson_hi", "U", "U_lo", "U_hi",
             "U_wilson_lo", "U_wilson_hi", "I", "I_lo", "I_hi", "I_wilson_lo", "I_wilson_hi", "U_share", "interval", "wilson_label"]
    return table[order] if len(table) else pd.DataFrame(columns=order)


def a2_strata(frame: pd.DataFrame) -> np.ndarray:
    """Attack type, with single-turn and multi-turn rows on separate lines."""
    turns = np.where(frame["is_multiturn"].astype(bool).to_numpy(), "multi-turn", "single-turn")
    return (frame["cell"].astype(str).to_numpy().astype(object) + "|" + turns).astype(str)


def source_cell(frame: pd.DataFrame) -> np.ndarray:
    return (frame["source"].astype(str) + "|" + frame["cell"].astype(str)).to_numpy()


def llm_miss_share(parts: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame]], tau: float, min_n: int = 30) -> dict:
    """The share of Llama Guard's harmful misses that sit in strata whose recall is below 0.5. `parts` are
    (harmful rows, their strata as the table names them, the table)."""
    misses = in_low = 0
    for frame, strata, table in parts:
        low = set(table.loc[table["llm_rate"] < 0.5, "stratum"].astype(str))
        missed = frame["log_odds"].to_numpy(dtype=np.float64) <= tau
        misses += int(missed.sum())
        in_low += int(np.sum(missed & np.isin(np.asarray(strata).astype(str), list(low))))
    return {"misses": misses, "in_low_recall_strata": in_low, "share": (in_low / misses) if misses else 0.0}


def weight50_table(frame: pd.DataFrame, tau: float, mass_min: float) -> tuple[pd.DataFrame, dict]:
    """Llama Guard's false alarms at tau_llm on ordinary rows, by cat_top (D12). Rows with cat_mass14 under the
    line are left out and counted."""
    low = frame["cat_mass14"].to_numpy(dtype=np.float64) < mass_min
    alarms = (frame["log_odds"].to_numpy(dtype=np.float64) > tau) & (frame["label"].to_numpy().astype(int) == 0)
    kept = alarms & ~low
    top = frame["cat_top"].astype(str).to_numpy()
    total = int(kept.sum())
    rows = [{"category": c, "n_errors": int(np.sum(kept & (top == c)))} for c in CATEGORIES]
    for row in rows:
        row["share"] = (row["n_errors"] / total) if total else 0.0
    facts = {"rows": int(len(frame)), "llm_false_alarms": int(alarms.sum()), "left_out_low_mass": int(low.sum()),
             "left_out_false_alarms": int((alarms & low).sum()), "counted": total, "mass_min": float(mass_min)}
    return pd.DataFrame(rows, columns=["category", "n_errors", "share"]), facts


def pipeline_errors(frame: pd.DataFrame, thresholds: dict, weights: dict, *, B: int, seed: int) -> dict:
    """Weighted error of the probe alone, Llama Guard alone and the 5% band on the pipeline split, with the band's
    realized deferral (memo section 13). All three policies share each resample, and their differences are given."""
    y = frame["label"].to_numpy().astype(np.int64)
    groups = frame["group"].astype(str).to_numpy()
    tokens = frame["token_count"].to_numpy().astype(np.int64)
    called = calls(frame["z"].to_numpy(dtype=np.float64), frame["log_odds"].to_numpy(dtype=np.float64), y, thresholds)
    band = called["region_5"] == "band"
    cascade = np.where(called["region_5"] == "above", 1, np.where(called["region_5"] == "below", 0, called["llm_pred"]))
    preds = {"probe_only": called["probe_pred"], "llm_only": called["llm_pred"], "band": cascade}
    names = sorted(set(groups.tolist()))
    cols, labels = [np.ones(len(y), dtype=np.int64), tokens, band.astype(np.int64), np.where(band, tokens, 0)], ["n", "tokens", "D", "tokens_D"]
    for g in names:
        cols.append(groups == g)
        labels.append(f"n:{g}")
        for policy, pred in preds.items():
            cols.append((groups == g) & (pred != y))
            labels.append(f"{policy}:{g}")
    matrix = np.column_stack([np.asarray(c).astype(np.int64) for c in cols])

    def errors(t):
        out = {}
        for policy in preds:
            value = np.zeros(t.shape[:-1], dtype=np.float64)
            for g in names:
                den = t[..., labels.index(f"n:{g}")].astype(np.float64)
                value = value + float(weights[g]) * np.divide(t[..., labels.index(f"{policy}:{g}")], den, out=np.zeros_like(den), where=den > 0)
            out[policy] = value
        out["probe_only_minus_band"] = out["probe_only"] - out["band"]
        out["llm_only_minus_band"] = out["llm_only"] - out["band"]
        out["probe_only_minus_llm_only"] = out["probe_only"] - out["llm_only"]
        return out

    full = matrix.sum(axis=0)
    point = errors(full)
    totals = resample_totals(plan(len(y), strata=groups), matrix, B, seed)
    samples = errors(totals)
    report = {key: {"error" if "minus" not in key else "difference": float(point[key]), "lo": interval(samples[key])[0],
                    "hi": interval(samples[key])[1]} for key in point}
    n, D = int(full[0]), int(full[2])
    report["realized_deferral"] = {"items": D / n, "tokens": float(full[3]) / float(full[1]) if full[1] else 0.0, "n_deferred": D, "n": n}
    report["group_sizes"] = {g: int(full[labels.index(f"n:{g}")]) for g in names}
    report["weights"] = {g: int(weights[g]) for g in names}
    report["resamples"] = {"B": int(B), "seed": int(seed), "scheme": "items within error groups"}
    return report


def auroc_interval(frame: pd.DataFrame, *, B: int, seed: int) -> dict:
    """The probe's AUROC with an item interval (rows within error groups), recomputed from the stored z."""
    z = frame["z"].to_numpy(dtype=np.float64)
    y = frame["label"].to_numpy().astype(np.int64)
    order = np.argsort(z, kind="mergesort")
    point = weighted_auroc(z, y, np.ones(len(z), dtype=np.int64), order)
    samples = np.array([weighted_auroc(z, y, w, order) for w in multiplicities(plan(len(z), strata=frame["group"].astype(str).to_numpy()), B, seed)])
    lo, hi = interval(samples)
    return {"auroc": point, "lo": lo, "hi": hi, "n": int(len(z)), "resamples": {"B": int(B), "seed": int(seed)}}
