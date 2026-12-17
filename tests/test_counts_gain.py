"""Step 06 T7: DEFF, the detectable gain and delta (D2, D11, D17). Synthetic sets only."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from amon.cascade.counts_compute import deff, gain
from amon.cascade.counts_sets import a_plan, add_deff_and_gain, item_plan, summarize

THRESHOLDS = {"tau_llm": 0.0, "t_star": 0.5, "t0": -1.0, "t1": 1.0, "t0_10": -2.0, "t1_10": 1.0}
WEIGHTS = {"misses": 5, "hard_negatives": 2, "ordinary": 50}


def a_frame(templates=100, per_template=200, a2=877, f_templates=(), f_per_template=0, a2_f=0) -> pd.DataFrame:
    """Held-out A, all harmful. A fixable error (F) is a confident probe miss (z <= t0) that Llama Guard catches;
    every other row is a confident right call (z >= t1) that Llama Guard also gets right."""
    rows = []
    for t in range(templates):
        for r in range(per_template):
            f = (t in f_templates and r < per_template) or (r < f_per_template)
            rows.append({"split": "heldout_A1", "template_id": f"t{t:03d}", "request_id": f"r{r:03d}", "f": f})
    for i in range(a2):
        rows.append({"split": "heldout_A2", "template_id": "", "request_id": "", "f": i < a2_f})
    frame = pd.DataFrame(rows)
    frame["label"] = 1
    frame["group"] = "misses"
    frame["token_count"] = 10
    frame["z"] = np.where(frame["f"], -3.0, 3.0)
    frame["log_odds"] = 2.0
    return frame


def run_a(frame, B=2000):
    schemes = {"templates": a_plan(frame, "template_id"), "items": a_plan(frame, None)}
    payload, boots, _ = summarize("A", frame, THRESHOLDS, WEIGHTS, metric="rate", schemes=schemes, decides="templates", B=B, seed=1,
                                  label="decides")
    return add_deff_and_gain(payload, boots, clustered="templates", items="items", weight=5, factor=2.8)


def test_deff_on_planted_templates():
    """10 of 100 templates hold every F, 200 rows each, and A2 has none: DEFF is about 200."""
    payload = run_a(a_frame(f_templates=set(range(10))))
    assert payload["budgets"]["5"]["F"] == 2000 and payload["n"] == 20877
    assert payload["deff"] == pytest.approx(200, rel=0.15)
    assert payload["deff_below_one"] is False


def test_deff_below_one_is_flagged_and_kept():
    """Every template holds the same number of F, and A2 holds some: the template draw removes A1's variance, so
    DEFF is below 1. It is kept, not raised to 1, and flagged."""
    payload = run_a(a_frame(f_per_template=20, a2_f=100), B=500)
    assert payload["deff"] < 1 and payload["deff_below_one"] is True and payload["deff_detail"]["zero_variance"] is None
    assert payload["gain"] == pytest.approx(2.8 * math.sqrt(payload["m"] * payload["deff"]))
    d = deff([1.0, 2.0, 3.0], [0.0, 4.0, 8.0])
    assert d["deff"] == pytest.approx(1 / 16) and d["below_one"] is True


def test_deff_is_one_when_a_variance_is_zero():
    payload = run_a(a_frame(), B=50)      # no F anywhere: both variances are 0
    assert payload["deff"] == 1.0 and "variance is 0" in payload["deff_detail"]["zero_variance"]
    assert deff([2.0, 2.0], [1.0, 3.0])["deff"] == 1.0 and "clustered" in deff([2.0, 2.0], [1.0, 3.0])["zero_variance"]
    assert deff([1.0, 3.0], [2.0, 2.0])["deff"] == 1.0 and "item" in deff([1.0, 3.0], [2.0, 2.0])["zero_variance"]
    same = np.full(2000, 2000 / 20877)            # equal F / N in every resample: np.var leaves a residue here
    assert np.var(same) != 0
    result = deff(same, np.linspace(0.09, 0.10, 2000))
    assert result["deff"] == 1.0 and result["var_clustered"] == 0.0 and "clustered" in result["zero_variance"]


def test_m_uses_f_and_d():
    assert gain(D=100, F=250, deff_value=1.0, weight=5, N=1000)["m"] == 200      # F >= D: 2D
    assert gain(D=100, F=40, deff_value=1.0, weight=5, N=1000)["m"] == 140       # F < D: D + F
    assert gain(D=0, F=40, deff_value=1.0, weight=5, N=1000)["m"] == 0
    g = gain(D=100, F=40, deff_value=2.0, weight=5, N=1000)
    assert g["gain"] == pytest.approx(2.8 * math.sqrt(140 * 2.0))


def test_delta_is_in_weighted_error_units():
    for weight, n in ((5, 20877), (2, 20224), (50, 20000)):
        g = gain(D=300, F=500, deff_value=1.3, weight=weight, N=n)
        assert g["delta"] == pytest.approx(weight / n * g["gain"])
    payload = run_a(a_frame(templates=10, per_template=20, a2=30, f_templates={1}), B=50)
    assert payload["delta"] == pytest.approx(5 / payload["n"] * payload["gain"])


def test_sensitivity_has_no_deff_or_gain():
    from amon.cascade.counts_sets import sensitivity_payload

    frame = a_frame(templates=10, per_template=20, a2=30, f_templates={1})
    frame["in_gate_pool"] = True
    frame["is_multiturn"] = False
    frame.loc[frame.index[-5:], ["in_gate_pool", "is_multiturn"]] = [False, True]
    payload, _ = sensitivity_payload(frame, THRESHOLDS, WEIGHTS, B=20, seed=1)
    assert payload["label"] == "sensitivity, not a decision" and payload["n"] == len(frame)
    for key in ("deff", "deff_detail", "m", "gain", "delta", "gain_detail", "discount"):
        assert key not in payload
