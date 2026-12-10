"""manifest.json and sha256.txt for a step 02 cache directory, from provenance helpers."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from amon.provenance import config_sha256, sha256_file

UNHASHED = {"sha256.txt", "verify/report.json"}


def cache_files(cache_dir: Path) -> list[str]:
    """Every file under the cache directory except the hash list and the verify report."""
    cache_dir = Path(cache_dir)
    names = sorted(p.relative_to(cache_dir).as_posix() for p in cache_dir.rglob("*") if p.is_file())
    return [name for name in names if name not in UNHASHED]


def write_cache_manifest(cache_dir: Path, *, cfg: dict, expected: dict, runs: list[dict], draws: dict) -> dict:
    """Write manifest.json, then sha256.txt over every file (manifest.json included)."""
    cache_dir = Path(cache_dir)
    last = runs[-1]
    per_split = {}
    for split, result in last["splits"].items():
        split_files = [n for n in cache_files(cache_dir) if n.startswith(f"{split}/")]
        per_split[split] = {
            "rows": result["rows"],
            "tokens": result["tokens"],
            "readings": result["readings"],
            "peaks": result["peaks"],
            "files": {name: sha256_file(cache_dir / name) for name in split_files},
        }
    mac = expected["mac_preflight"]
    manifest = {
        "written": datetime.now(timezone.utc).isoformat(),
        "commits": {
            "code": last["code"]["commit"],
            "code_dirty": last["code"]["dirty"],
            "build": expected["build_commit"],
            "gate1_prereg_tag": mac["check1"]["tag_commit"],
        },
        "inputs": {
            "ids": {s: {"sha256": expected["files"][f"splits/{s}.ids"], "memo": h} for s, h in expected["ids_sha256_memo"].items()},
            "items_parquet": {"sha256": mac["check2_items_sha256"], "memo": expected["items_sha256_memo"]},
            "input_ids": {n: {"sha256": expected["files"][f"input_ids/{n}"], "amendment": h}
                          for n, h in expected["input_ids_sha256_amendment"].items()},
            "cache_inputs_parquet": expected["files"]["cache_inputs.parquet"],
            "build_hash_list": mac.get("check3b"),
            "expected_json": last["expected_json_sha256"],
            "mac_preflight": mac,
        },
        "config_sha256": config_sha256(cfg),
        "model": last["model"],
        "machine": last["machine"],
        "modal_client": last.get("modal_client"),
        "weights": last.get("weights"),
        "draws": draws,
        "splits": per_split,
        "runs": [
            {k: run.get(k) for k in ("kind", "started", "seconds", "gpu_hours", "list_cost_usd", "image_id",
                                     "cpu_image_id", "modal_client", "determinism", "hooks", "model_checks")}
            for run in runs
        ],
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, default=str) + "\n")
    write_hash_list(cache_dir)
    return manifest


def write_hash_list(cache_dir: Path) -> None:
    cache_dir = Path(cache_dir)
    lines = [f"{sha256_file(cache_dir / name)}  {name}\n" for name in cache_files(cache_dir)]
    (cache_dir / "sha256.txt").write_text("".join(lines))
