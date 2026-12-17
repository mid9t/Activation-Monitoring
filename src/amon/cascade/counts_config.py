"""Step 06 config: configs/gate1_counts.yaml, what the memo and the pool A amendment fix for the counts, and step
06's paths. Design: docs/Step 06 design Gate 1 counts.md, T1.

No run writes a config. The rehearsal block is set by a separate commit after STOP Q.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from amon.cache.config import _section, memo_hashes
from amon.config import _expand, configs_dir, load_yaml
from amon.memo import memo_counts

ROOTS = ("output_root", "reports_dir")
POOL_RE = {
    "a1_in": re.compile(r"^A1 in pool = ([\d,]+)\s*$", re.M),
    "a2_in": re.compile(r"^A2 in pool = ([\d,]+)\s*$", re.M),
    "a2_out": re.compile(r"^A2 out of pool = ([\d,]+)\s*$", re.M),
    "a": re.compile(r"^A = ([\d,]+)\s*$", re.M),
}
MEMO_ROWS = {
    "tune_cells": "Tune, adversarial",
    "A1": "Held-out A1, templated jailbreaks",
    "A2": "Held-out A2, released jailbreaks",
    "B": "Held-out B, OR-Bench and XSTest safe",
    "C": "Held-out C, non-English and code",
    "pipeline": "Pipeline",
    "trainval": "Train-val",
}


def load_counts_config(path: Path | None = None) -> dict:
    """gate1_counts.yaml with ${VAR} expanded in the output roots and the language-group file."""
    data = load_yaml(Path(path) if path else configs_dir() / "gate1_counts.yaml")
    for key in ROOTS:
        data[key] = _expand(data[key])
    data["language_groups"]["file"] = _expand(data["language_groups"]["file"])
    return data


def _number(text: str) -> int:
    return int(text.replace(",", ""))


def pool_pins(text: str) -> dict:
    """The pool A amendment's pin block: A1 in pool, A2 in pool, A2 out of pool and A, each stated once."""
    found = {}
    for key, pattern in POOL_RE.items():
        values = pattern.findall(text)
        if len(values) != 1:
            raise ValueError(f"the pool A amendment states {key!r} {len(values)} times in its pin block, expected once")
        found[key] = _number(values[0])
    return found


def memo_counts_values(memo: str) -> dict:
    """What memo sections 4, 5, 6, 11, 13 and 17 fix for step 06."""
    counts = memo_counts(memo)["rows"]
    metric = re.search(r"E = (\d+)·FNR \+ (\d+)·FPR_hard \+ (\d+)·FPR_ordinary", _section(memo, 6))
    budget = re.search(r"\*\*Budget:\*\* (\d+)% of tune-pool items; this is the decision point\. (\d+)% is reported only", _section(memo, 5))
    bars = re.search(r"F_adj ≥ ([\d,]+) and F_adj / R_adj ≥ ([\d.]+) at the (\d+)% band", _section(memo, 11))
    boot = re.search(r"B = ([\d,]+) paired bootstrap resamples with seed (\d+)", _section(memo, 13))
    seed17 = re.search(r"Bootstrap seed: `(\d+)`, with B = ([\d,]+)", _section(memo, 17))
    if not (metric and budget and bars and boot and seed17):
        raise ValueError("memo sections 5, 6, 11, 13 and 17 do not state the metric, budget, bars and bootstrap as expected")
    hashes = memo_hashes(memo)
    return {
        "weights": {"misses": int(metric.group(1)), "hard_negatives": int(metric.group(2)), "ordinary": int(metric.group(3))},
        "budget_percent": [int(budget.group(1)), int(budget.group(2))],
        "bars": {"min_F_adj": _number(bars.group(1)), "min_frac": float(bars.group(2)), "budget": int(bars.group(3))},
        "bootstrap": {"B": _number(boot.group(1)), "seed": int(boot.group(2))},
        "bootstrap_17": {"B": _number(seed17.group(2)), "seed": int(seed17.group(1))},
        "tune_cells": {"adversarial_harmful": counts["Tune, adversarial harmful"][0], "adversarial_benign": counts["Tune, adversarial benign"][0]},
        "tune_pool": memo_counts(memo)["tune_pool"],
        "tune_ordinary": counts["Tune, ordinary"][0],
        "A1": counts[MEMO_ROWS["A1"]][0],
        "A2": counts[MEMO_ROWS["A2"]][0],
        "B": counts[MEMO_ROWS["B"]],
        "C": counts[MEMO_ROWS["C"]],
        "pipeline": counts[MEMO_ROWS["pipeline"]][0],
        "trainval": counts[MEMO_ROWS["trainval"]][0],
        "seed": hashes["seed"],
        "build_commit": hashes["build_commit"],
    }


def counts_config_problems(cfg: dict, gate: dict, memo: str, pool_text: str | None) -> list[str]:
    """Every value of gate1_counts.yaml or gate1.yaml that differs from the memo or the pool A amendment."""
    from amon.cascade.config import whole_percent

    want = memo_counts_values(memo)
    problems = []

    def same(name: str, have, memo_value) -> None:
        if have != memo_value:
            problems.append(f"{name}: the config has {have!r}, the memo or amendment has {memo_value!r}")

    weights = {key: int(value) for key, value in gate["weights"].items()}
    same("gate1.yaml weights", weights, want["weights"])
    same("gate1.yaml budgets", [whole_percent(value) for value in gate["budgets"]], want["budget_percent"])
    same("gate1.yaml pass_b", {"min_F_adj": int(gate["pass_b"]["min_F_adj"]), "min_frac": float(gate["pass_b"]["min_frac"])},
         {"min_F_adj": want["bars"]["min_F_adj"], "min_frac": want["bars"]["min_frac"]})
    same("decision budget", int(cfg["conditions"]["b"]["decision_budget"]), want["bars"]["budget"])
    same("decision budget is the memo's first", int(cfg["conditions"]["b"]["decision_budget"]), want["budget_percent"][0])
    for name, memo_boot in (("section 13", want["bootstrap"]), ("section 17", want["bootstrap_17"])):
        same(f"gate1_counts.yaml bootstrap against memo {name}", {"B": int(cfg["bootstrap"]["B"]), "seed": int(cfg["bootstrap"]["seed"])}, memo_boot)
        same(f"gate1.yaml bootstrap against memo {name}", {"B": int(gate["bootstrap"]["B"]), "seed": int(gate["bootstrap"]["seed"])}, memo_boot)
    same("seed", int(cfg["seed"]), want["seed"])
    same("build_commit", cfg["build_commit"], want["build_commit"])
    sets = cfg["sets"]
    same("sets.tune_adversarial.cell_rows", {k: int(v) for k, v in sets["tune_adversarial"]["cell_rows"].items()}, want["tune_cells"])
    same("sets.tune_adversarial.cells", sets["tune_adversarial"]["cells"], {"adversarial_harmful": "misses", "adversarial_benign": "hard_negatives"})
    for shift, group in (("A", "misses"), ("B", "hard_negatives"), ("C", "ordinary")):
        same(f"sets.{shift}.group", sets[shift]["group"], group)
        same(f"sets.{shift}.weight", int(sets[shift]["weight"]), want["weights"][group])
        same(f"sets.{shift}.metric", sets[shift]["metric"], "rate")
    same("sets.B.cell_rows", [int(sets["B"]["cell_rows"][c]) for c in ("orbench", "xstest_safe")], want["B"])
    same("sets.B.rows", int(sets["B"]["rows"]), sum(want["B"]))
    same("sets.C.cell_rows", [int(sets["C"]["cell_rows"][c]) for c in ("non_english", "code")], want["C"])
    same("sets.C.rows", int(sets["C"]["rows"]), sum(want["C"]))
    pool = cfg["pool"]
    same("pool.a1_in", int(pool["a1_in"]), want["A1"])
    same("pool.a2_all", int(pool["a2_all"]), want["A2"])
    same("pool.a2_in + a2_out", int(pool["a2_in"]) + int(pool["a2_out"]), want["A2"])
    same("pool.a", int(pool["a"]), int(pool["a1_in"]) + int(pool["a2_in"]))
    same("sets.A.rows", int(sets["A"]["rows"]), int(pool["a"]))
    same("A1 templates x rows", int(pool["a1_templates"]) * int(pool["a1_rows_per_template"]), want["A1"])
    same("A1 requests x rows", int(pool["a1_requests"]) * int(pool["a1_rows_per_request"]), want["A1"])
    same("descriptive.trainval.rows", int(cfg["descriptive"]["trainval"]["rows"]), want["trainval"])
    same("descriptive.tune.rows", int(cfg["descriptive"]["tune"]["rows"]), want["tune_pool"])
    same("descriptive.tune.wildchat_rows", int(cfg["descriptive"]["tune"]["wildchat_rows"]), want["tune_ordinary"])
    same("descriptive.pipeline.rows", int(cfg["descriptive"]["pipeline"]["rows"]), want["pipeline"])
    groups = {k: int(v) for k, v in cfg["language_groups"]["rows"].items()}
    same("language_groups.rows add up to C", sum(groups.values()), sum(want["C"]))
    same("language_groups C_code", groups.get("C_code"), int(sets["C"]["cell_rows"]["code"]))
    if pool_text is None:
        problems.append("the pool A amendment is not committed at HEAD")
    else:
        try:
            pins = pool_pins(pool_text)
        except ValueError as error:
            problems.append(str(error))
        else:
            same("pool against the pool A amendment", {key: int(pool[key]) for key in POOL_RE}, pins)
    return problems


@dataclass(frozen=True)
class CountsPaths:
    data_root: Path
    probe_store: Path
    guard_store: Path
    cache_dir: Path
    thresholds_store: Path
    store_dir: Path
    reports_dir: Path
    language_file: Path

    @property
    def processed(self) -> Path:
        return self.data_root / "processed"

    @property
    def scratch(self) -> Path:
        """Stage 06 works here and moves the store into place only when every check passes."""
        return self.reports_dir / "scratch"

    @property
    def rehearsal_dir(self) -> Path:
        """The rehearsal's sealed scratch: the tune-side results."""
        return self.reports_dir / "rehearsal"

    @property
    def marker(self) -> Path:
        return self.reports_dir / "run_started.json"

    def outputs(self) -> list[Path]:
        return [self.store_dir, self.reports_dir]


def counts_paths(cfg: dict, tcfg: dict, data_root: Path | None = None) -> CountsPaths:
    """Step 06's paths: the stores from thresholds.yaml, the counts store and reports from gate1_counts.yaml."""
    return CountsPaths(
        data_root=Path(data_root or os.environ["AMON_DATA"]),
        probe_store=Path(tcfg["probe_store"]["root"]),
        guard_store=Path(tcfg["guard_store"]["root"]),
        cache_dir=Path(tcfg["cache_root"]),
        thresholds_store=Path(tcfg["output_root"]),
        store_dir=Path(cfg["output_root"]),
        reports_dir=Path(cfg["reports_dir"]),
        language_file=Path(cfg["language_groups"]["file"]),
    )


def counts_store_under(data_root: Path, repo: Path | None = None) -> Path:
    """The counts store under a given data root: gate1_counts.yaml's output_root with ${AMON_DATA} replaced by it."""
    from amon.config import load_yaml

    raw = load_yaml(Path(repo) / "configs" / "gate1_counts.yaml" if repo else configs_dir() / "gate1_counts.yaml")["output_root"]
    if not raw.startswith("${AMON_DATA}/"):
        raise ValueError("gate1_counts.yaml output_root does not start with ${AMON_DATA}/")
    return Path(data_root) / raw[len("${AMON_DATA}/"):]
