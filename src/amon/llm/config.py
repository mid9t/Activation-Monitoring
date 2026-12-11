"""Step 03 config: configs/llm.yaml plus the pinned guard model, and the paths step 03 may write."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from amon.cache.config import _section
from amon.config import _expand, configs_dir, load_yaml

ROOTS = ("inputs_root", "output_root", "reports_dir")


def load_llm_config(path: Path | None = None, models_path: Path | None = None) -> dict:
    """llm.yaml with ${VAR} expanded in the output roots, and `guard` from models.yaml."""
    data = load_yaml(Path(path) if path else configs_dir() / "llm.yaml")
    for key in ROOTS:
        data[key] = _expand(data[key])
    guard = load_yaml(Path(models_path) if models_path else configs_dir() / "models.yaml")["guard"]
    data["guard"] = {"repo": str(guard["repo"]), "revision": str(guard["revision"])}
    return data


def generate_salt(cfg: dict, split: str) -> str:
    return str(cfg["salts"]["generate"]).replace("<split>", split)


def memo_second_stage(memo: str) -> dict:
    """Memo section 7's second stage: model, revision, policy, the commit that fixed it, and the gates."""
    text = _section(memo, 7)
    model = re.search(r"\*\*Second stage\.\*\* `([^`]+)` at revision `([0-9a-f]{40})`", text)
    policy = re.search(r"default S1–S14 categories with no custom category\. It was fixed by commit ([0-9a-f]+)", text)
    mass = re.search(r"at least ([0-9.]+) of the probability mass on at least (\d+)% of items", text)
    generate = re.search(r"greedy generation agrees with the scored label on at least (\d+)% of (\d+) seeded items", text)
    if not (model and policy and mass and generate):
        raise ValueError("memo section 7 does not state the second stage, its policy or its gates as expected")
    return {
        "repo": model.group(1),
        "revision": model.group(2),
        "policy": "default_s1_s14",
        "policy_commit": policy.group(1),
        "min_two_token_mass": float(mass.group(1)),
        "min_mass_share": int(mass.group(2)) / 100,
        "min_generate_agreement": int(generate.group(1)) / 100,
        "generate_check_n": int(generate.group(2)),
    }


@dataclass(frozen=True)
class LlmPaths:
    data_root: Path
    inputs_root: Path
    output_root: Path
    reports_dir: Path
    build: str
    model_key: str

    @property
    def inputs_dir(self) -> Path:
        return self.inputs_root / self.model_key / self.build

    @property
    def out_dir(self) -> Path:
        return self.output_root / self.model_key / self.build

    def outputs(self) -> list[Path]:
        return [self.inputs_root, self.output_root, self.reports_dir, self.inputs_dir, self.out_dir]


def llm_paths(cfg: dict, data_root: Path | None = None) -> LlmPaths:
    return LlmPaths(
        data_root=Path(data_root or os.environ["AMON_DATA"]),
        inputs_root=Path(cfg["inputs_root"]),
        output_root=Path(cfg["output_root"]),
        reports_dir=Path(cfg["reports_dir"]),
        build=str(cfg["build_commit"])[:7],
        model_key=str(cfg["model_key"]),
    )
