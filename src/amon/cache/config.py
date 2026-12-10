"""Step 02 cache config, the tagged memo, and the paths step 02 may write."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from amon.config import _expand, configs_dir, load_yaml, repo_root

TAG = "gate1-prereg"
MEMO_PATH = "prereg/gate1_memo.md"
FORBIDDEN_DATA_DIRS = ("processed", "raw", "processed_archive")
FORBIDDEN_REPO_DIRS = ("prereg",)


def load_cache_config(path: Path | None = None) -> dict:
    """configs/cache.yaml with ${VAR} expanded in the three output roots."""
    data = load_yaml(Path(path) if path else configs_dir() / "cache.yaml")
    for key in ("output_root", "inputs_root", "reports_dir"):
        data[key] = _expand(data[key])
    return data


def tagged_file(rel: str, root: Path | None = None, tag: str = TAG) -> str:
    """A file as the tag holds it, never as the working tree holds it."""
    out = subprocess.run(
        ["git", "show", f"{tag}:{rel}"],
        cwd=root or repo_root(),
        capture_output=True,
        text=True,
        check=False,
    )
    if out.returncode != 0:
        raise RuntimeError(f"cannot read {rel} at {tag}: {out.stderr.strip()}")
    return out.stdout


def _section(memo: str, number: int) -> str:
    match = re.search(rf"^## {number}\. .*?(?=^## \d+\. |\Z)", memo, flags=re.M | re.S)
    if not match:
        raise ValueError(f"memo has no section {number}")
    return match.group(0)


def memo_layers(memo: str) -> list[int]:
    """The layer set in memo section 7: `hidden_states[L]` ... for L ∈ {8, 12, ...}."""
    match = re.search(r"L\s*∈\s*\{([0-9,\s]+)\}", _section(memo, 7))
    if not match:
        raise ValueError("memo section 7 names no layer set")
    return [int(part) for part in match.group(1).split(",")]


def memo_store_dtype(memo: str) -> str:
    match = re.search(r"cached for L[^.]*?,\s*in (float16|bfloat16|float32)", _section(memo, 7))
    if not match:
        raise ValueError("memo section 7 names no cache dtype")
    return match.group(1)


def memo_hashes(memo: str) -> dict:
    """Section 17: build commit, items.parquet SHA-256 and the 13 split hashes."""
    text = _section(memo, 17)
    commit = re.search(r"Stage 01 build commit: `([0-9a-f]{40})`", text)
    items = re.search(r"`items.parquet` SHA-256: `([0-9a-f]{64})`", text)
    seed = re.search(r"Data seed[^`]*`(\d+)`", text)
    splits = dict(re.findall(r"^- ([A-Za-z0-9_]+): `([0-9a-f]{64})`", text, flags=re.M))
    if not (commit and items and seed and splits):
        raise ValueError("memo section 17 is missing the commit, items hash, seed or split hashes")
    return {
        "build_commit": commit.group(1),
        "items_sha256": items.group(1),
        "seed": int(seed.group(1)),
        "splits": splits,
    }


@dataclass(frozen=True)
class CachePaths:
    data_root: Path
    output_root: Path
    inputs_root: Path
    reports_dir: Path
    build: str
    model_key: str

    @property
    def cache_dir(self) -> Path:
        return self.output_root / self.model_key / self.build

    @property
    def inputs_dir(self) -> Path:
        return self.inputs_root / self.build

    def outputs(self) -> list[Path]:
        return [self.output_root, self.inputs_root, self.reports_dir, self.cache_dir, self.inputs_dir]


def cache_paths(cfg: dict, data_root: Path | None = None) -> CachePaths:
    root = Path(data_root or os.environ["AMON_DATA"])
    return CachePaths(
        data_root=root,
        output_root=Path(cfg["output_root"]),
        inputs_root=Path(cfg["inputs_root"]),
        reports_dir=Path(cfg["reports_dir"]),
        build=str(cfg["build_commit"])[:7],
        model_key=str(cfg["model_key"]),
    )


def _under(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def forbidden_output(path: Path, data_root: Path, repo: Path | None = None) -> str | None:
    """The protected directory `path` resolves under, or None. Symlinks are followed."""
    resolved = Path(path).resolve()
    for name in FORBIDDEN_DATA_DIRS:
        if _under(resolved, (Path(data_root) / name).resolve()):
            return f"{data_root}/{name}"
    repo = repo or repo_root()
    for name in FORBIDDEN_REPO_DIRS:
        if _under(resolved, (Path(repo) / name).resolve()):
            return f"{repo}/{name}"
    return None
