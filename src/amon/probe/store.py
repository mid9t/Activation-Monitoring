"""The probe store's layout and manifest (design: Outputs). Later steps read it, and nothing here reads held-out data."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from amon.cache.manifest import cache_files, write_hash_list
from amon.io import write_json
from amon.provenance import library_versions, sha256_file

THREAD_VARIABLES = ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
FIT_SPLITS = ("train", "trainval", "tune", "pipeline")
TURN_LOGITS = "heldout_A2_turns"
SANITY_CHECKS = ("shuffled_labels", "orientation", "pipeline_replication", "determinism", "convergence")


def _sysctl(name: str) -> str | None:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def machine_record() -> dict:
    """CPU, memory, OS, the BLAS numpy and scipy are built on, and the thread settings."""
    import numpy
    import scipy
    from threadpoolctl import threadpool_info

    def blas(module) -> str | None:
        return module.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {}).get("name")

    return {
        "cpu": _sysctl("machdep.cpu.brand_string") or platform.processor(),
        "cores": os.cpu_count(),
        "performance_cores": _sysctl("hw.perflevel0.physicalcpu"),
        "memory_bytes": _sysctl("hw.memsize"),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "blas": {"numpy": blas(numpy), "scipy": blas(scipy)},
        "threadpools": [{key: pool.get(key) for key in ("user_api", "internal_api", "num_threads", "version")} for pool in threadpool_info()],
        "threads": {name: os.environ.get(name) for name in THREAD_VARIABLES},
    }


def write_store_manifest(store_dir: Path, *, commits: dict, inputs: dict, method: dict, machine: dict, draws: dict,
                         runs: list[dict], reads: list[dict]) -> dict:
    """manifest.json over every other file in the store, then sha256.txt over every file, manifest.json included.

    commits: code, code_dirty, build, gate1_prereg_tag, step04_amendment.
    inputs: ids and items_parquet ({sha256, memo}), cache ({sha256_txt, manifest, files}), folds ({sha256, amendment}),
        configs ({name: {start, end}}).
    runs: one entry per stage: stage, commit, start, end, seconds, preflight_pass.
    reads: CacheReader.reads of every stage.
    """
    store_dir = Path(store_dir)
    manifest = {
        "written": datetime.now(timezone.utc).isoformat(), "commits": commits, "inputs": inputs, "method": method, "machine": machine,
        "library_versions": library_versions(), "draws": draws, "runs": runs, "reads": reads,
        "files": {name: sha256_file(store_dir / name) for name in cache_files(store_dir) if name != "manifest.json"},
    }
    write_json(store_dir / "manifest.json", manifest)
    write_hash_list(store_dir)
    return manifest
