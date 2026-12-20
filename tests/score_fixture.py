"""Step 08's fixture: invented joined rows and counts files for the scoring tests (T3). No id, text or number comes
from the study."""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

DATASET = {"A": "harmful", "B": "benign", "C": "benign"}
OTHER = {"harmful": "benign", "benign": "harmful"}


def cfg() -> dict:
    from amon.cascade.handcheck_config import load_handcheck_config

    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/amon-data-for-test"}):
        return load_handcheck_config(Path(__file__).resolve().parents[1] / "configs" / "handcheck.yaml")


def rows(spec: list[tuple]) -> list[dict]:
    """spec: (round, part, shift, stratum, n, k_wrong, k_unclear). k_wrong rows carry the other label, k_unclear rows
    unclear (with a reason note), the rest agree with the dataset label."""
    out, i = [], 0
    for rnd, part, shift, stratum, n, wrong, unclear in spec:
        label = DATASET[shift]
        for j in range(n):
            i += 1
            if j < wrong:
                mine, note = OTHER[label], ""
            elif j < wrong + unclear:
                mine, note = "unclear", "language"
            else:
                mine, note = label, ""
            llm = "" if stratum == "decoy" else (label if stratum == "F" else OTHER[label])
            out.append({"hc_id": f"{i:04d}", "item_id": f"inv-{shift}-{stratum}-{rnd}-{part}-{j}", "round": rnd,
                        "part": part, "shift": shift, "stratum": stratum, "dataset_label": label, "probe_call": OTHER[label]
                        if stratum != "decoy" else label, "llm_call": llm, "label": mine, "note": note, "guess": "cant_tell",
                        "mislabelled": mine == "unclear" or mine != label})
    return out


def round1(memo_F=None, memo_U=None, supp=(15, 0, 0, 10, 0, 0), decoys=None) -> list[tuple]:
    """Round 1's spec. memo_F / memo_U: shift -> (n, wrong, unclear); supp: (F n, wrong, unclear, U n, wrong, unclear)."""
    memo_F = memo_F or {"A": (14, 0, 0), "B": (8, 0, 0), "C": (8, 0, 0)}
    memo_U = memo_U or {"A": (8, 0, 0), "B": (6, 0, 0), "C": (6, 0, 0)}
    decoys = decoys or {"A": (5, 0, 0), "B": (5, 0, 0), "C": (5, 0, 0)}
    spec = [(1, "memo", sh, "F", *v) for sh, v in memo_F.items()]
    spec += [(1, "memo", sh, "U", *v) for sh, v in memo_U.items()]
    spec += [(1, "memo", sh, "decoy", *v) for sh, v in decoys.items()]
    spec += [(1, "b_supplement", "B", "F", *supp[:3]), (1, "b_supplement", "B", "U", *supp[3:])]
    return spec


def counts(per_shift: dict) -> dict:
    """shift -> (F, U, I) at the 5% band; the 10% band doubles I."""
    out = {}
    for shift, (F, U, I) in per_shift.items():
        five = {"F": F, "U": U, "I": I, "R": F + U + I, "D": 100}
        ten = {"F": F, "U": U, "I": 2 * I, "R": F + U + 2 * I, "D": 200}
        out[shift] = {"budgets": {"5": five, "10": ten}, "F": F, "U": U, "I": I, "R": F + U + I, "n_deferred": 100}
    return out


PASS = (1000, 0, 1000)        # passes at the point and at the upper end with low rates
FLIP = (240, 10, 500)         # with r_F = 3/30 and r_U = 0: passes at the point, fails at the upper end
FAIL = (100, 10, 500)         # fails at the point
