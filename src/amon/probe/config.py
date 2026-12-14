"""Step 04 config: configs/probe.yaml, what memo section 7 says about the probe, and step 04's paths."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from amon.cache.config import _section, memo_layers
from amon.config import _expand, configs_dir, load_yaml

ROOTS = ("cache_root", "output_root", "reports_dir")


def load_probe_config(path: Path | None = None) -> dict:
    """probe.yaml with ${VAR} expanded in the roots and in selected.store."""
    data = load_yaml(Path(path) if path else configs_dir() / "probe.yaml")
    for key in ROOTS:
        data[key] = _expand(data[key])
    data["selected"]["store"] = _expand(data["selected"]["store"])
    return data


def memo_probe(memo: str) -> dict:
    """Memo section 7's probe: layers, C grid, folds, class weight, position and the one-SE preferences."""
    text = _section(memo, 7)
    grid = re.search(r"The C grid is \{([^}]+)\}", text)
    folds = re.search(r"uses (\d+)-fold GroupKFold on train only", text)
    weight = re.search(r'`class_weight="(\w+)"` on the (last)-prompt-token activation', text)
    search = re.search(r"picks the layer at C = ([0-9.e-]+)\.", text)
    prefer = re.search(r"prefer layer (\d+), then the (smallest) C", text)
    if not (grid and folds and weight and search and prefer):
        raise ValueError("memo section 7 does not state the probe as expected")
    return {
        "layers": memo_layers(memo),
        "Cs": [float(part) for part in grid.group(1).split(",")],
        "layer_search_C": float(search.group(1)),
        "cv_folds": int(folds.group(1)),
        "class_weight": weight.group(1),
        "position": weight.group(2),
        "prefer_layer": int(prefer.group(1)),
        "prefer_C": prefer.group(2),
    }


def memo_config_problems(cfg: dict, memo: str) -> list[str]:
    """Every value of configs/probe.yaml that differs from memo section 7."""
    want = memo_probe(memo)
    have = {**{key: cfg.get(key) for key in want}, **{key: cfg["selection"].get(key) for key in ("prefer_layer", "prefer_C")}}
    return [f"{key}: configs/probe.yaml has {have[key]!r}, memo section 7 has {want[key]!r}" for key in want if have[key] != want[key]]


@dataclass(frozen=True)
class ProbePaths:
    data_root: Path
    cache_dir: Path
    store_dir: Path
    reports_dir: Path

    @property
    def folds(self) -> Path:
        return self.store_dir / "cv" / "folds.parquet"

    def outputs(self) -> list[Path]:
        return [self.store_dir, self.reports_dir]


def probe_paths(cfg: dict, data_root: Path | None = None) -> ProbePaths:
    key = Path(str(cfg["model_key"])) / str(cfg["build_commit"])[:7]
    return ProbePaths(
        data_root=Path(data_root or os.environ["AMON_DATA"]),
        cache_dir=Path(cfg["cache_root"]) / key,
        store_dir=Path(cfg["output_root"]) / key,
        reports_dir=Path(cfg["reports_dir"]),
    )
