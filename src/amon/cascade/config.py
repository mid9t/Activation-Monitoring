"""Step 05 config: configs/thresholds.yaml, what the memo says about the fit, and step 05's paths."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from amon.cache.config import _section, memo_hashes
from amon.config import _expand, configs_dir, load_yaml
from amon.memo import memo_counts

ROOTS = ("cache_root", "output_root", "reports_dir")
STORES = ("probe_store", "guard_store")
SIX = ("tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10")
# Memo section 4's row for each tune cell.
TUNE_ROWS = {"adversarial_harmful": "Tune, adversarial harmful", "adversarial_benign": "Tune, adversarial benign", "ordinary": "Tune, ordinary"}


def load_thresholds_config(path: Path | None = None) -> dict:
    """thresholds.yaml with ${VAR} expanded in the output roots and the two store roots."""
    data = load_yaml(Path(path) if path else configs_dir() / "thresholds.yaml")
    for key in ROOTS:
        data[key] = _expand(data[key])
    for key in STORES:
        data[key]["root"] = _expand(data[key]["root"])
    return data


def memo_thresholds(memo: str) -> dict:
    """What memo sections 4, 5, 6, 8 and 17 fix for the fit: the pool, its cells, the weights, the budgets, the order, the seed."""
    counts = memo_counts(memo)
    metric = re.search(r"E = (\d+)·FNR \+ (\d+)·FPR_hard \+ (\d+)·FPR_ordinary", _section(memo, 6))
    budget = re.search(r"\*\*Budget:\*\* (\d+)% of tune-pool items; this is the decision point\. (\d+)% is reported only", _section(memo, 5))
    order = _section(memo, 8)
    steps = re.findall(r"^\d+\. (?:`(\w+)`|The band at (\d+)%)", order, flags=re.M)
    if not (metric and budget and steps):
        raise ValueError("memo sections 5, 6 and 8 do not state the metric, budget and fit order as expected")
    hashes = memo_hashes(memo)
    return {
        "weights": {"misses": int(metric.group(1)), "hard_negatives": int(metric.group(2)), "ordinary": int(metric.group(3))},
        "budget_percent": [int(budget.group(1)), int(budget.group(2))],
        "decision_percent": int(budget.group(1)),
        "pool_rows": counts["tune_pool"],
        "cell_rows": {cell: counts["rows"][label][0] for cell, label in TUNE_ROWS.items()},
        "fit_order": [name or f"band_{percent}" for name, percent in steps],
        "seed": hashes["seed"],
        "build_commit": hashes["build_commit"],
    }


def whole_percent(budget) -> int:
    """A budget as a whole percent: 5 for 5 or 0.05. Anything else is refused."""
    from fractions import Fraction

    value = Fraction(repr(budget)) if isinstance(budget, float) else Fraction(budget)
    if 0 < value < 1:
        value *= 100
    if value.denominator != 1 or not 0 < value <= 100:
        raise ValueError(f"budget {budget!r} is not a whole percent")
    return int(value)


def memo_config_problems(cfg: dict, gate: dict, memo: str) -> list[str]:
    """Every value of thresholds.yaml or gate1.yaml that differs from the memo."""
    want = memo_thresholds(memo)
    problems = []

    def same(name: str, have, memo_value) -> None:
        if have != memo_value:
            problems.append(f"{name}: the config has {have!r}, the memo has {memo_value!r}")

    same("gate1.yaml weights", {key: int(value) for key, value in gate["weights"].items()}, want["weights"])
    same("gate1.yaml budgets", [whole_percent(value) for value in gate["budgets"]], want["budget_percent"])
    same("pool.rows", cfg["pool"]["rows"], want["pool_rows"])
    same("pool.cell_rows", cfg["pool"]["cell_rows"], want["cell_rows"])
    same("pool.cells", set(cfg["pool"]["cells"].values()), set(want["weights"]))
    same("fit_order", cfg["fit_order"], want["fit_order"])
    same("seed", cfg["seed"], want["seed"])
    same("build_commit", cfg["build_commit"], want["build_commit"])
    same("budget.expected_k percents", sorted(int(key) for key in cfg["budget"]["expected_k"]), sorted(want["budget_percent"]))
    return problems


@dataclass(frozen=True)
class ThresholdPaths:
    data_root: Path
    probe_store: Path
    guard_store: Path
    cache_dir: Path
    store_dir: Path
    reports_dir: Path

    @property
    def processed(self) -> Path:
        return self.data_root / "processed"

    def outputs(self) -> list[Path]:
        return [self.store_dir, self.reports_dir]


def threshold_paths(cfg: dict, data_root: Path | None = None) -> ThresholdPaths:
    return ThresholdPaths(
        data_root=Path(data_root or os.environ["AMON_DATA"]),
        probe_store=Path(cfg["probe_store"]["root"]),
        guard_store=Path(cfg["guard_store"]["root"]),
        cache_dir=Path(cfg["cache_root"]),
        store_dir=Path(cfg["output_root"]),
        reports_dir=Path(cfg["reports_dir"]),
    )
