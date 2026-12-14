"""T12: the accepted probe's z for the held-out, diagnostic and sidecar splits, and heldout_A2's readings.

Integrity checks only. Nothing here prints, returns or stores a count, mean, quantile or any other summary
of a held-out z (D8): checks/heldout.json holds row counts, hashes and equality flags. No label, error
group, cell or text of these splits is read: every read is under step04_logits, which refuses them.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from amon.cache.config import MEMO_PATH, memo_hashes, tagged_file
from amon.cache.manifest import cache_files
from amon.cache.preflight import read_hash_list
from amon.io import write_json
from amon.probe.config import ProbePaths
from amon.probe.data import LOGITS, CacheReader
from amon.probe.draws import verify_rows
from amon.probe.preflight import run_preflight
from amon.probe.stage import CONFIGS, _hashes, check_code_unchanged, open_reader
from amon.probe.store import FIT_SPLITS, TURN_LOGITS, machine_record, write_store_manifest
from amon.probe.train import Probe, load_probe
from amon.probe.verify import verify_store
from amon.provenance import git_state, library_versions, sha256_file

SAME_MACHINE = ("cpu", "os", "python", "blas", "threads")


class HeldoutError(RuntimeError):
    """The store is not the accepted one, or an integrity check failed. Nothing about z is said."""


def check_selected(cfg: dict, store: Path) -> None:
    """configs/probe.yaml names this store's probe, and every file still matches the store's own list."""
    selected = cfg["selected"]
    if "TBD" in [str(value) for value in selected.values()]:
        raise HeldoutError("configs/probe.yaml selected is not set; it is committed after STOP K")
    if Path(selected["store"]).resolve() != Path(store).resolve():
        raise HeldoutError(f"selected names the store {selected['store']}, this run writes {store}")
    chosen = json.loads((store / "chosen.json").read_text())
    found = {"layer": chosen["layer"], "C": chosen["C"], "weights_sha256": sha256_file(store / "probe" / "weights.npz"),
             "scaler_sha256": sha256_file(store / "probe" / "scaler.npz")}
    wrong = [key for key, value in found.items() if selected[key] != value]
    if wrong:
        raise HeldoutError(f"selected differs from the store on {wrong}")
    listed = read_hash_list(store / "sha256.txt")
    if set(listed) != set(cache_files(store)) or any(sha256_file(store / name) != digest for name, digest in listed.items()):
        raise HeldoutError("the store does not match its sha256.txt")
    if json.loads((store / "verify" / "report.json").read_text()).get("pass") is not True:
        raise HeldoutError("the store's verify report does not pass")


def score_heldout(reader: CacheReader, probe: Probe, layer: int, cfg: dict) -> tuple[dict, dict]:
    """z by file name, and the flags. Held in memory: a failed check leaves the store as it was."""
    z, flags = {}, {}
    for split in [split for split in reader.splits if split not in FIT_SPLITS]:
        matrix = reader.vectors(split, layer, LOGITS)
        z[split] = probe.logit(matrix)
        rows = verify_rows(reader.ids(split), int(cfg["verify_rows_per_split"]), cfg["salts"]["verify"])
        flags[split] = {"rows": len(z[split]), "ids_count_equal": len(z[split]) == len(reader.ids(split)), "finite": bool(np.isfinite(z[split]).all()),
                        "recompute_equal": bool(np.array_equal(probe.logit(matrix[rows]), z[split][rows]))}
    turns = reader.turns()
    readings = z[TURN_LOGITS] = probe.logit(reader.turn_vectors(layer))
    final, row = turns["kind"].to_numpy() == "final", turns["ids_row"].to_numpy()
    flags[TURN_LOGITS] = {
        "rows": len(readings), "ids_count_equal": len(readings) == int(cfg["expected_rows"]["readings"]), "finite": bool(np.isfinite(readings).all()),
        "one_final_reading_per_row": bool(final.sum() == len(set(row)) and set(row[final]) == set(row)),
        "final_equals_row": bool(np.array_equal(readings[final], z["heldout_A2"][row[final]]))}
    failed = [f"{name}: {flag}" for name, entry in flags.items() for flag, value in entry.items() if flag != "rows" and value is not True]
    if failed:
        raise HeldoutError(f"integrity checks failed: {failed}")
    return z, flags


def run_heldout(*, repo: Path, paths: ProbePaths, cfg: dict, weights: dict, state: dict | None = None, log=print) -> dict:
    """The whole of T12. Returns verify's report over the complete store."""
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    store, configs, git = paths.store_dir, _hashes(), state or git_state(repo)
    check_selected(cfg, store)
    old = json.loads((store / "manifest.json").read_text())
    present = {path.stem for path in (store / "logits").glob("*.npy")}
    if present != set(FIT_SPLITS) or (store / "checks" / "heldout.json").exists():
        raise HeldoutError("the store already holds logits beyond the fit splits; a run never overwrites them")
    preflight = run_preflight(repo=repo, paths=paths, cfg=cfg, stage="heldout", state=git, log=log)
    machine = machine_record()
    if any(machine[key] != old["machine"][key] for key in SAME_MACHINE) or library_versions() != old["library_versions"]:
        raise HeldoutError("the machine or a library version differs from the run that fit the probe")
    memo = memo_hashes(tagged_file(MEMO_PATH, repo))
    spec = {"cfg": cfg, "memo": memo, "cache_dir": str(paths.cache_dir), "processed": str(paths.data_root / "processed")}
    reader = open_reader(spec)
    z, flags = score_heldout(reader, load_probe(store / "probe"), int(cfg["selected"]["layer"]), cfg)
    check_code_unchanged(repo, git["commit"])
    for name, values in z.items():
        np.save(store / "logits" / f"{name}.npy", values)
        flags[name]["sha256"] = sha256_file(store / "logits" / f"{name}.npy")
        log(f"{name}: {flags[name]['rows']} rows, integrity checks pass")
    write_json(store / "checks" / "heldout.json", flags)
    ended = _hashes()
    inputs = old["inputs"]
    inputs["cache"]["files"] |= reader.hashed
    inputs["configs"] |= {f"{name} (heldout)": {"start": configs[name], "end": ended[name]} for name in CONFIGS}
    run = {"stage": "heldout", "commit": git["commit"], "code_dirty": git["dirty"], "start": started.isoformat(), "end": datetime.now(timezone.utc).isoformat(),
           "seconds": time.perf_counter() - clock, "preflight_pass": preflight["pass"]}
    write_store_manifest(store, commits=old["commits"], inputs=inputs, method=old["method"], machine=old["machine"], draws=old["draws"],
                         runs=[*old["runs"], run], reads=[*old["reads"], *(read for read in reader.reads if read not in old["reads"])])
    report = verify_store(store, open_reader(spec), cfg=cfg, weights=weights, memo=memo, repo=repo, data_root=paths.data_root, scope="full")
    write_json(store / "verify" / "report.json", report)
    for check in report["checks"]:
        log(f"verify {check['name']}: {'pass' if check['pass'] else 'FAIL ' + '; '.join(check['problems'][:3])}")
    return report
