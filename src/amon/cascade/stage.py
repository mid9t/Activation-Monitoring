"""Stage 05 (T8, T11): preflight, the four fits, the second process, the checks and verify, in that order.

Reads the tune pool only, through GateInputs under step05_fit. Works in a scratch folder under the reports folder
and moves the store into place only when every check passes; after a failure the scratch folder stays for the
stop report and no store exists. No run writes a config (D10), and nothing is drawn at random.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from amon.cache.config import MEMO_PATH, TAG, memo_hashes, tagged_file
from amon.cache.preflight import _git
from amon.cascade.config import SIX, ThresholdPaths, threshold_paths, whole_percent
from amon.cascade.inputs import GateInputs
from amon.cascade.preflight import FIT, first_amendment, run_preflight
from amon.cascade.store import publish_store, thresholds_payload, write_hash_list, write_thresholds
from amon.cascade.verify import fit_checks, verify_run
from amon.config import configs_dir
from amon.gate import fit_thresholds
from amon.io import write_json
from amon.provenance import git_state, library_versions, sha256_file

CONFIGS = ("thresholds.yaml", "gate1.yaml")
COLUMNS = ["cell", "label", "group", "z", "log_odds"]
SCRATCH = "scratch"


class StageError(RuntimeError):
    """A check failed or a store exists. The run stops where it stands, and Ryu reads why."""


def _paths(spec: dict) -> ThresholdPaths:
    return threshold_paths(spec["cfg"], Path(spec["data_root"]))


def pool_from(inputs: GateInputs, cfg: dict) -> dict:
    frame = inputs.frame(cfg["pool"]["split"], COLUMNS, FIT)
    return {"item_id": frame["item_id"].to_numpy(), "z": frame["z"].to_numpy(dtype=np.float64),
            "log_odds": frame["log_odds"].to_numpy(dtype=np.float64), "y": frame["label"].to_numpy(dtype=np.int64),
            "groups": frame["group"].astype(str).to_numpy()}


def fit_payload(inputs: GateInputs, spec: dict) -> tuple[dict, dict]:
    """The four fits on the pool, and thresholds.json's payload. The run and its twin both call this."""
    cfg, paths = spec["cfg"], inputs.paths
    pool = pool_from(inputs, cfg)
    fitted = fit_thresholds(pool["z"], pool["log_odds"], pool["y"], pool["groups"], spec["weights"], spec["budgets"])
    n = len(pool["z"])
    names, counts = np.unique(pool["groups"], return_counts=True)
    split = cfg["pool"]["split"]
    facts = {
        "n": n,
        "group_sizes": {str(name): int(count) for name, count in zip(names, counts)},
        "weights": {name: int(value) for name, value in spec["weights"].items()},
        "budgets": {str(percent): entry for percent, entry in fitted["deferral"].items()},
        "decision_budget": f"{whole_percent(spec['budgets'][0])}%",
        "fit_order": fitted["order"],
        "rule": {"rounding": cfg["budget"]["rounding"], **{key: cfg["band"][key] for key in ("window", "cuts", "outer_cuts", "ties", "tie_tolerance")}},
        "inputs": {
            f"splits/{split}.ids": sha256_file(paths.processed / "splits" / f"{split}.ids"),
            "items.parquet": sha256_file(paths.processed / "items.parquet"),
            f"probe_store/logits/{split}.npy": sha256_file(paths.probe_store / "logits" / f"{split}.npy"),
            f"guard_store/{split}/scores.parquet": sha256_file(paths.guard_store / split / "scores.parquet"),
            "probe_store/sha256.txt": sha256_file(paths.probe_store / "sha256.txt"),
            "guard_store/sha256.txt": sha256_file(paths.guard_store / "sha256.txt"),
        },
    }
    return thresholds_payload({name: fitted[name] for name in SIX}, facts), pool


def twin_main(spec_path: str, out: str) -> None:
    """The second process: it checks the inputs again and refits from the files."""
    spec = json.loads(Path(spec_path).read_text())
    inputs = GateInputs(spec["cfg"], spec["probe_cfg"], _paths(spec), spec["memo"])
    payload, _ = fit_payload(inputs, spec)
    out = Path(out)
    write_thresholds(out / "thresholds.json", payload)
    write_json(out / "facts.json", {"pid": os.getpid(), "reads": inputs.reads})


def run_twin(spec: dict, folder: Path) -> Path:
    folder.mkdir(parents=True)
    write_json(folder / "spec.json", spec)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    code = "import sys; from amon.cascade.stage import twin_main; twin_main(sys.argv[1], sys.argv[2])"
    subprocess.run([sys.executable, "-c", code, str(folder / "spec.json"), str(folder / "out")], env=env, check=True)
    return folder / "out"


def check_code_unchanged(repo: Path, commit: str) -> None:
    """The twin loads the code from disk, so it must still be the code the run started from."""
    if _git(["diff", "--quiet", commit, "--", "src", "scripts", "configs"], repo).returncode != 0:
        raise StageError(f"src, scripts or configs changed since the run started at {commit}")


def _config_hashes() -> dict[str, str]:
    return {name: sha256_file(configs_dir() / name) for name in CONFIGS}


def machine() -> dict:
    from amon.probe.store import machine_record

    return machine_record()


def run_stage(*, repo: Path, paths: ThresholdPaths, cfg: dict, gate: dict, probe_cfg: dict, state: dict | None = None, log=print) -> dict:
    """The whole of T11. Returns verify's report. Raises StageError on the first failure."""
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    git = state or git_state(repo)
    configs = _config_hashes()
    scratch_root = paths.reports_dir / SCRATCH
    if scratch_root.exists():
        raise StageError(f"{scratch_root} remains from an earlier run; read it, then move it aside")
    if paths.store_dir.exists():
        raise StageError(f"{paths.store_dir} exists; stage 05 runs once")
    preflight, inputs = run_preflight(repo=repo, paths=paths, cfg=cfg, gate=gate, probe_cfg=probe_cfg, stage="run", state=git, log=log)
    first = first_amendment(repo)
    memo = memo_hashes(tagged_file(MEMO_PATH, repo))
    spec = {"cfg": cfg, "probe_cfg": probe_cfg, "weights": gate["weights"], "budgets": gate["budgets"], "memo": memo,
            "data_root": str(paths.data_root)}
    laps: dict[str, float] = {}

    def lap(name: str) -> None:
        laps[name] = time.perf_counter() - clock - sum(laps.values())
        log(f"{name}: {laps[name]:.1f} s")

    lap("preflight")
    payload, pool = fit_payload(inputs, spec)
    scratch = scratch_root / "thresholds"
    own = write_thresholds(scratch / "thresholds.json", payload)
    lap("fits")
    check_code_unchanged(repo, git["commit"])
    twin = run_twin(spec, scratch_root / "twin")
    twin_facts = json.loads((twin / "facts.json").read_text())
    determinism = {"pids": [os.getpid(), twin_facts["pid"]], "sha256": [own, sha256_file(twin / "thresholds.json")],
                   "equal": (scratch / "thresholds.json").read_bytes() == (twin / "thresholds.json").read_bytes(),
                   "twin_reads": twin_facts["reads"]}
    write_json(scratch / "checks" / "determinism.json", determinism)
    lap("second_process")
    refit = float(json.loads((paths.probe_store / "chosen.json").read_text())["refit"]["threshold"])
    from amon.cascade.store import read_thresholds

    values = read_thresholds(scratch / "thresholds.json")
    _, details = fit_checks(z=pool["z"], log_odds=pool["log_odds"], y=pool["y"], groups=pool["groups"], weights=gate["weights"],
                            values=values, facts=json.loads((scratch / "thresholds.json").read_text()), cfg=cfg, refit_threshold=refit)
    write_json(scratch / "checks" / "search.json", details["search"])
    write_json(scratch / "checks" / "hull.json", details["hull"])
    lap("searches")
    ended = _config_hashes()
    reads = [*inputs.reads, *(read for read in twin_facts["reads"] if read not in inputs.reads)]
    run = {"stage": "run", "commit": git["commit"], "code_dirty": git["dirty"], "preflight_pass": preflight["pass"],
           "first_amendment": {key: first[key] for key in ("path", "commit", "n", "k")} if first else None, "reads": reads,
           "configs": {name: {"start": configs[name], "end": ended[name]} for name in CONFIGS},
           "start": started.isoformat(), "end": datetime.now(timezone.utc).isoformat(), "seconds": time.perf_counter() - clock, "laps": dict(laps)}
    files = {name: sha256_file(scratch / name) for name in ("thresholds.json", "checks/determinism.json", "checks/search.json", "checks/hull.json")}
    write_json(scratch / "manifest.json", {
        "commits": {"code": git["commit"], "code_dirty": git["dirty"], "build": memo["build_commit"],
                    "gate1_prereg_tag": _git(["rev-parse", f"{TAG}^{{commit}}"], repo).stdout.strip(),
                    "step05_amendment": first["commit"] if first else None},
        "inputs": {"files": payload["inputs"], "ids": {split: {"memo": digest} for split, digest in memo["splits"].items()},
                   "items_parquet": {"sha256": payload["inputs"]["items.parquet"], "memo": memo["items_sha256"]},
                   "cache": {"sha256_txt": sha256_file(paths.cache_dir / "sha256.txt"), "files": dict(inputs.cache.hashed)},
                   "probe_store": {"root": str(paths.probe_store), "sha256_txt": sha256_file(paths.probe_store / "sha256.txt")},
                   "guard_store": {"root": str(paths.guard_store), "sha256_txt": sha256_file(paths.guard_store / "sha256.txt")},
                   "configs": run["configs"]},
        "method": {"rounding": "k = floor((b * N + 50) / 100), b in whole percent", "band": cfg["band"], "fit_order": cfg["fit_order"],
                   "single_threshold": "fit_single_threshold, amendment 2026-12-14-step04.md section 1", "second_search": "frontier.py, whole-number costs"},
        "machine": {**machine(), "platform": platform.platform()}, "library_versions": library_versions(),
        "draws": {"seed": int(cfg["seed"]), "salts": list(cfg["salts"]), "draws": 0},
        "runs": [run], "reads": reads, "files": files,
    })
    report, _ = verify_run(scratch=scratch, repo=repo, paths=paths, cfg=cfg, weights=gate["weights"], pool=pool, run=run, refit_threshold=refit)
    write_json(scratch / "verify" / "report.json", report)
    lap("verify")
    for check in report["checks"]:
        log(f"verify {check['check']} {check['name']}: {'pass' if check['pass'] else 'FAIL ' + '; '.join(check['problems'][:3])}")
    if not report["pass"]:
        raise StageError(f"verify failed: {[c['name'] for c in report['checks'] if not c['pass']]}; the scratch store is {scratch}")
    write_hash_list(scratch)
    publish_store(scratch, paths.store_dir)
    shutil.rmtree(scratch_root)
    log(f"thresholds store written: {paths.store_dir}")
    return report
