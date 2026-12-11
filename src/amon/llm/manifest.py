"""manifest.json for step 03's scores: what they were made from, by what, and on which machine."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from amon.cache.manifest import write_hash_list
from amon.provenance import config_sha256


def write_json(path: Path, payload) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")


def write_llm_manifest(out_dir: Path, *, cfg: dict, expected: dict, pins: dict[str, str] | None, mac: dict | None, runs: list[dict]) -> dict:
    """Write manifest.json, then sha256.txt over every file. Hashes of inputs sit beside the
    memo or amendment value they were checked against."""
    out_dir = Path(out_dir)
    last = runs[-1]
    mac, pins = mac or {}, pins or {}
    manifest = {
        "written": datetime.now(timezone.utc).isoformat(),
        "commits": {"code": last["code"]["commit"], "code_dirty": last["code"]["dirty"], "build": expected["build_commit"],
                    "gate1_prereg_tag": mac.get("tag_commit"), "policy": cfg["policy_commit"]},
        "inputs": {
            "ids_sha256_memo": expected["ids_sha256_memo"],
            "items_sha256_memo": expected["items_sha256_memo"],
            "guard_inputs": {name: {"sha256": digest, "amendment": pins.get(name)} for name, digest in expected["files"].items()},
            "amendment": mac.get("amendment"),
            "expected_json": last["expected_json_sha256"],
            "weights": last["weights"],
        },
        "config_sha256": config_sha256(cfg),
        "model": last["model"],
        "machine": last["machine"],
        "image_id": last["image_id"],
        "modal_client": last["modal_client"],
        "draws": last["draws"],
        "splits": last["splits"],
        "runs": [{k: run.get(k) for k in ("kind", "started", "ended", "seconds", "gpu_hours", "list_cost_usd", "image_id", "cpu_image_id",
                                          "determinism", "model_checks", "rows", "readings", "tokens", "tokens_per_second",
                                          "peak_gpu_memory_bytes")} for run in runs],
    }
    write_json(out_dir / "manifest.json", manifest)
    write_hash_list(out_dir)
    return manifest
