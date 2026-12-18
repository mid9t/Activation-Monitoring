"""The mislabel discount and the tie-break flag. The draw is amon.cascade.handcheck_draw (step 07, D4)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cascade.headroom import discount, shift_passes
from amon.stats.wilson import wilson

SHIFTS = ("A", "B", "C")


def key_sha256(path: Path) -> str:
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return digest


def score_handcheck(key: pd.DataFrame, labels: pd.DataFrame, counts: dict[str, dict]) -> dict:
    """r_F and r_U, with unclear counted as mislabeled, plus the per-shift discount.

    `counts` maps a shift to F, U, R from stage 06. The tie-break recomputes pass (b)
    at the Wilson upper bound of r_F.
    """
    key = key.rename(columns={"label": "label_data"})
    labels = labels.rename(columns={"label": "label_human"})
    merged = key.merge(labels, on="hc_id", how="left")
    if merged["label_human"].isna().any():
        missing = int(merged["label_human"].isna().sum())
        raise ValueError(f"labels.csv is missing {missing} hc_id rows")

    def mislabeled(frame: pd.DataFrame) -> np.ndarray:
        human = frame["label_human"].astype(str).str.strip().str.lower()
        data = frame["label_data"].astype(str).str.strip().str.lower()
        return ((human == "unclear") | (human != data)).to_numpy()

    def rate(stratum: str) -> dict:
        frame = merged.loc[merged["stratum"] == stratum]
        k = int(mislabeled(frame).sum()) if len(frame) else 0
        n = int(len(frame))
        lo, hi = wilson(k, n) if n else (float("nan"), float("nan"))
        return {"k": k, "n": n, "rate": (k / n) if n else float("nan"), "wilson": [lo, hi]}

    r_f = rate("F")
    r_u = rate("U")
    decoys = merged.loc[merged["stratum"] == "decoy"]
    decoy_disagree = float(mislabeled(decoys).mean()) if len(decoys) else float("nan")
    discounted = {}
    point = {}
    upper = {}
    for shift, row in counts.items():
        point[shift] = discount(row["F"], row["U"], row["R"], r_f["rate"], r_u["rate"])
        upper[shift] = discount(row["F"], row["U"], row["R"], r_f["wilson"][1], r_u["rate"])
        discounted[shift] = point[shift]
    return {
        "r_F": r_f,
        "r_U": r_u,
        "decoy_disagreement": decoy_disagree,
        "discount": discounted,
        "discount_at_wilson_upper": upper,
        "tie_break": False,
    }


def tie_break_flag(result: dict, min_f: float, min_frac: float) -> bool:
    """True when any shift's pass/fail changes at the Wilson upper bound of r_F."""
    changed = False
    for shift, point in result["discount"].items():
        upper = result["discount_at_wilson_upper"][shift]
        point_pass = shift_passes(point["F_adj"], point["R_adj"], min_f, min_frac)
        upper_pass = shift_passes(upper["F_adj"], upper["R_adj"], min_f, min_frac)
        if point_pass != upper_pass:
            changed = True
    return changed
