"""Step 06 T8: the descriptive tables (memo section 7; I-04, I-43, D12, D16). Synthetic rows only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from amon.categories import errors_by
from amon.cascade.counts_compute import calls
from amon.cascade.counts_sets import item_plan, summarize
from amon.cascade.counts_tables import (CATEGORIES, OTHER, WILSON, WILSON_A1, a2_strata, pipeline_errors, stratum_table,
                                        weight50_table)

THRESHOLDS = {"tau_llm": 0.0, "t_star": 0.0, "t0": -1.0, "t1": 1.0, "t0_10": -1.5, "t1_10": 1.0}
WEIGHTS = {"misses": 5, "hard_negatives": 2, "ordinary": 50}
B = 60


def rows(n: int, label: int, seed: int = 0, **columns) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    group = "misses" if label == 1 else "ordinary"
    frame = pd.DataFrame({"item_id": [f"i{seed}-{k}" for k in range(n)], "split": "s", "label": label, "group": group,
                          "z": rng.normal(scale=1.5, size=n), "log_odds": rng.normal(scale=1.5, size=n),
                          "token_count": rng.integers(5, 50, size=n), "source": "src", "cell": "cell"})
    for name, value in columns.items():
        frame[name] = value
    return frame


def test_strata_add_up_to_their_set():
    frame = rows(400, 1, seed=1)
    strata = np.array([f"cat{k % 7}" for k in range(395)] + ["tiny"] * 5)
    table = stratum_table(frame, strata, THRESHOLDS, B=B, seed=1)
    called = calls(frame["z"].to_numpy(), frame["log_odds"].to_numpy(), frame["label"].to_numpy(), THRESHOLDS)
    assert int(table["n"].sum()) == len(frame)
    for key in ("F", "U", "I"):
        assert int(table[key].sum()) == int((called["outcome_5"] == key).sum())
    assert table["stratum"].tolist()[-1] == OTHER and "tiny" not in set(table["stratum"])     # under 30 rows: pooled
    assert int(table.loc[table["stratum"] == OTHER, "n"].iloc[0]) == 5
    assert (table.loc[table["stratum"] != OTHER, "interval"] == "items").all()
    for key in ("llm", "probe", "F", "U", "I"):
        line = table.loc[table["stratum"] != OTHER]
        assert (line[f"{key}_lo"] <= line[f"{key}_hi"]).all() and (line[f"{key}_wilson_lo"] <= line[f"{key}_wilson_hi"]).all()


def test_benign_strata_report_false_positive_rates():
    frame = rows(200, 0, seed=2)
    strata = np.array(["a"] * 100 + ["b"] * 100)
    table = stratum_table(frame, strata, THRESHOLDS, B=B, seed=1)
    for name in ("a", "b"):
        part = frame.loc[strata == name]
        line = table.loc[table["stratum"] == name].iloc[0]
        assert line["llm_rate"] == pytest.approx(float((part["log_odds"] > 0).mean()), abs=0)       # share called harmful
        assert line["probe_rate"] == pytest.approx(float((part["z"] > 0).mean()), abs=0)
        assert line["U_share"] == line["U"] / line["n"]
    assert (table["U"] > 0).any() and (table["U_share"] > 0).any()          # U / n, not U / harmful
    old = errors_by(strata, frame["z"].to_numpy(), (frame["log_odds"] > 0).astype(int).to_numpy(), frame["label"].to_numpy(), -1.0, 1.0)
    assert (old["U_share"] == old["U"] / old["n"]).all() and (old["U_share"] > 0).any()


def test_a1_wilson_says_ignores_clustering():
    n_templates, per = 40, 10
    frame = rows(n_templates * per, 1, seed=3, template_id=[f"t{k // per}" for k in range(n_templates * per)])
    # Whole templates fail together, so the template interval is wider than Wilson's.
    frame["log_odds"] = np.where(np.arange(len(frame)) // per % 4 == 0, -2.0, 2.0)
    strata = np.array(["cat"] * len(frame))
    table = stratum_table(frame, strata, THRESHOLDS, B=400, seed=1, cluster_column="template_id", wilson_label=WILSON_A1)
    line = table.iloc[0]
    assert line["wilson_label"] == "Wilson (ignores clustering)" and line["interval"] == "templates"
    assert line["llm_hi"] - line["llm_lo"] > line["llm_wilson_hi"] - line["llm_wilson_lo"]
    plain = stratum_table(frame, strata, THRESHOLDS, B=B, seed=1)
    assert plain["wilson_label"].iloc[0] == WILSON and plain["interval"].iloc[0] == "items"


def test_a2_table_shows_multiturn_rows_apart():
    cells = ["harmful_human_mt"] * 291 + ["harmful_gcg"] * 100
    multi = [k >= 2 for k in range(291)] + [False] * 100
    frame = rows(len(cells), 1, seed=4, cell=cells, is_multiturn=multi)
    strata = a2_strata(frame)
    table = stratum_table(frame, strata, THRESHOLDS, B=B, seed=1, pool_small=False)
    lines = dict(zip(table["stratum"], table["n"]))
    assert lines == {"harmful_gcg|single-turn": 100, "harmful_human_mt|multi-turn": 289, "harmful_human_mt|single-turn": 2}


def test_small_a2_lines_have_no_interval():
    cells = ["harmful_human_mt"] * 291 + ["harmful_gcg"] * 100
    multi = [k >= 2 for k in range(291)] + [False] * 100
    frame = rows(len(cells), 1, seed=5, cell=cells, is_multiturn=multi)
    table = stratum_table(frame, a2_strata(frame), THRESHOLDS, B=B, seed=1, pool_small=False)
    small = table.loc[table["stratum"] == "harmful_human_mt|single-turn"].iloc[0]
    assert small["n"] == 2 and small["interval"] == "none"
    assert all(np.isnan(small[f"{key}_lo"]) and np.isnan(small[f"{key}_hi"]) for key in ("llm", "probe", "F", "U", "I"))
    assert small["F"] + small["U"] + small["I"] >= 0 and not np.isnan(small["llm_wilson_lo"])     # counts and Wilson stay
    assert OTHER not in set(table["stratum"])                                                    # every attack type listed
    big = table.loc[table["stratum"] == "harmful_gcg|single-turn"].iloc[0]
    assert big["interval"] == "items" and not np.isnan(big["llm_lo"])


def test_language_groups_add_up_to_c():
    sizes = {"C_code": 300, "C_lg_supported": 60, "C_lg_unsupported": 240}
    frame = rows(sum(sizes.values()), 0, seed=6, lg_group=[g for g, n in sizes.items() for _ in range(n)])
    frame["group"] = "ordinary"

    def run(part):
        payload, _, _ = summarize("x", part.reset_index(drop=True), THRESHOLDS, WEIGHTS, metric="rate",
                                  schemes={"items": item_plan(part.reset_index(drop=True))}, decides="items", B=B, seed=1, label="descriptive")
        return payload

    whole = run(frame)
    groups = {g: run(frame.loc[frame["lg_group"] == g]) for g in sizes}
    assert sum(p["n"] for p in groups.values()) == whole["n"]
    for budget in ("5", "10"):
        for key in ("D", "F", "U", "I", "R"):
            assert sum(p["budgets"][budget][key] for p in groups.values()) == whole["budgets"][budget][key]
    code = frame.loc[frame["lg_group"] == "C_code"].reset_index(drop=True)
    languages = np.array(["python"] * 200 + ["rust"] * 80 + ["cobol"] * 20)
    table = stratum_table(code, languages, THRESHOLDS, B=B, seed=1, min_n=30)
    assert dict(zip(table["stratum"], table["n"])) == {"python": 200, "rust": 80, OTHER: 20}


def test_low_category_mass_rows_are_left_out_and_counted():
    n = 100
    frame = rows(n, 0, seed=7, cat_top=[CATEGORIES[k % 3] for k in range(n)], cat_mass14=0.98)
    frame["log_odds"] = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)            # 50 false alarms
    frame.loc[[1, 3, 5, 7, 9], "cat_mass14"] = 0.5                           # low mass, and none is an alarm
    table, facts = weight50_table(frame, 0.0, 0.9)
    assert table["category"].tolist() == list(CATEGORIES) and len(table) == 14
    assert facts["left_out_low_mass"] == 5 and facts["left_out_false_alarms"] == 0
    assert int(table["n_errors"].sum()) == facts["counted"] == 50 and table["share"].sum() == pytest.approx(1.0, abs=1e-12)
    frame.loc[0, "cat_mass14"] = 0.5                                         # a low-mass alarm is left out, and counted
    table, facts = weight50_table(frame, 0.0, 0.9)
    assert facts["left_out_low_mass"] == 6 and facts["left_out_false_alarms"] == 1 and int(table["n_errors"].sum()) == 49
    assert {"category", "n_errors", "share"} == set(table.columns)


def test_pipeline_policies_share_resamples():
    harmful, benign = rows(150, 1, seed=8), rows(150, 0, seed=9)
    frame = pd.concat([harmful, benign], ignore_index=True)
    wide = {**THRESHOLDS, "t0": -100.0, "t1": 100.0}               # every row in the band: the band is Llama Guard alone
    report = pipeline_errors(frame, wide, WEIGHTS, B=200, seed=1)
    assert report["band"]["error"] == report["llm_only"]["error"]
    assert report["llm_only"]["hi"] > report["llm_only"]["lo"]
    assert report["llm_only_minus_band"]["lo"] == report["llm_only_minus_band"]["hi"] == 0.0    # one resample for both
    report = pipeline_errors(frame, THRESHOLDS, WEIGHTS, B=200, seed=1)
    assert report["probe_only_minus_band"]["difference"] == pytest.approx(report["probe_only"]["error"] - report["band"]["error"], abs=1e-15)
    assert report["resamples"] == {"B": 200, "seed": 1, "scheme": "items within error groups"}
    assert report["realized_deferral"]["n"] == 300 and report["group_sizes"] == {"misses": 150, "ordinary": 150}


def test_table_columns_are_the_fixed_list():
    import os
    from unittest import mock

    from amon.cascade.counts_config import load_counts_config

    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/amon-data-for-test"}):
        listed = load_counts_config()["store"]["category_columns"]
    frame = rows(60, 1, seed=10)
    stratum = stratum_table(frame, np.array(["a"] * 60), THRESHOLDS, B=B, seed=1).columns.tolist()
    weight50 = weight50_table(rows(10, 0, cat_top="S1", cat_mass14=1.0), 0.0, 0.9)[0].columns.tolist()
    assert sorted(set(stratum) | set(weight50)) == sorted(listed)
