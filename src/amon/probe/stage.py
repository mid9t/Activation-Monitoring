"""Stage 04 (T11): timing check, selection, refit and its second-process twin, sanity checks, logits, verify.

Reads train, train-val, tune and pipeline only. Writes the probe store and reports/step04/. A failed
check stops the run where it stands, and nothing already written is overwritten by a later run.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cache.config import MEMO_PATH, TAG, memo_hashes, tagged_file
from amon.cache.preflight import _git
from amon.cascade.metric import item_costs
from amon.cascade.thresholds import fit_single_threshold
from amon.config import configs_dir
from amon.io import write_json
from amon.probe import checks
from amon.probe.amendment import step04_amendment
from amon.probe.config import ProbePaths
from amon.probe.data import FIT, CacheReader, LayerSource
from amon.probe.draws import draws_record, shuffled_labels
from amon.probe.preflight import run_preflight
from amon.probe.store import FIT_SPLITS, SANITY_CHECKS, machine_record, write_store_manifest
from amon.probe.train import (
    Probe, TrainRows, _fit, candidate_name, refit, save_candidate, save_probe, select_probe, train_rows,
)
from amon.probe.verify import verify_store
from amon.provenance import git_state, sha256_file

CONFIGS = ("probe.yaml", "gate1.yaml")
PROBE_PARTS = ("w", "b", "mean", "std")


class StageError(RuntimeError):
    """A bar failed or the store is not empty. The run stops, and Ryu reads why."""


def open_reader(spec: dict) -> CacheReader:
    cfg = spec["cfg"]
    return CacheReader(Path(spec["cache_dir"]), Path(spec["processed"]), spec["memo"], list_sha256=cfg["cache_list_sha256"], hidden=int(cfg["hidden"]))


def load_train(reader: CacheReader, spec: dict) -> tuple[TrainRows, pd.DataFrame, pd.DataFrame]:
    table = reader.table("train", ["label", "group", "group_id", "cell", "user_id"])
    folds = pd.read_parquet(spec["folds"])
    return train_rows(table, folds, reader.ids("train"), spec["weights"]), table, folds


def refit_and_score(reader: CacheReader, rows: TrainRows, spec: dict, out: Path) -> tuple[Probe, dict]:
    """The frozen probe's arrays and its z on the four fit splits, as .npy files under `out`.
    The run and its twin both call this, so the two processes do the same work."""
    layer, cfg = int(spec["layer"]), spec["cfg"]
    probe, z_train, cut = refit(reader.vectors("train", layer, FIT), rows, float(spec["C"]), cfg, spec["weights"])
    out = Path(out)
    (out / "logits").mkdir(parents=True, exist_ok=True)
    for name in PROBE_PARTS:
        np.save(out / f"{name}.npy", np.asarray(getattr(probe, name)))
    for split in FIT_SPLITS:
        np.save(out / "logits" / f"{split}.npy", z_train if split == "train" else probe.logit(reader.vectors(split, layer, FIT)))
    facts = {"threshold": cut, "n_iter": probe.n_iter, "converged": probe.converged, "pid": os.getpid()}
    write_json(out / "facts.json", facts)
    return probe, facts


def twin_main(spec_path: str, out: str) -> None:
    """The second process's entry point."""
    spec = json.loads(Path(spec_path).read_text())
    reader = open_reader(spec)
    rows, _, _ = load_train(reader, spec)
    refit_and_score(reader, rows, spec, Path(out))


def run_twin(spec: dict, folder: Path) -> Path:
    folder.mkdir(parents=True)
    write_json(folder / "spec.json", spec)
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    code = "import sys; from amon.probe.stage import twin_main; twin_main(sys.argv[1], sys.argv[2])"
    subprocess.run([sys.executable, "-c", code, str(folder / "spec.json"), str(folder / "out")], env=env, check=True)
    return folder / "out"


def compare_twin(own: Path, twin: Path) -> dict:
    """Arrays bit for bit, and the logit files byte for byte."""
    def bits(path: Path) -> tuple:
        array = np.load(path)
        return array.dtype.str, array.shape, array.tobytes()

    equal = {name: bits(own / f"{name}.npy") == bits(twin / f"{name}.npy") for name in PROBE_PARTS}
    equal |= {f"logits/{split}": sha256_file(own / "logits" / f"{split}.npy") == sha256_file(twin / "logits" / f"{split}.npy") for split in FIT_SPLITS}
    facts = [json.loads((folder / "facts.json").read_text()) for folder in (own, twin)]
    return {"pids": [fact["pid"] for fact in facts], "equal": equal, "threshold_equal": facts[0]["threshold"] == facts[1]["threshold"],
            "n_iter": [fact["n_iter"] for fact in facts]}


def timing_check(reader: CacheReader, rows: TrainRows, cfg: dict, weights: dict, log) -> dict:
    """Fold 1 at the preferred layer: the largest C, then the layer stage's C. Projects the whole run, with
    every fit above the layer stage's C as slow as the largest C."""
    layer, search, top = int(cfg["selection"]["prefer_layer"]), float(cfg["layer_search_C"]), max(float(C) for C in cfg["Cs"])
    started = time.perf_counter()
    X = reader.vectors("train", layer, FIT)
    load_seconds = time.perf_counter() - started
    fit, fits = rows.folds != 1, []
    for C in (top, search):
        started = time.perf_counter()
        probe = _fit(X[fit], rows.y[fit], C, cfg)
        fitted = time.perf_counter()
        z = probe.logit(X)
        fit_single_threshold(z[fit], rows.y[fit], item_costs(rows.groups[fit], weights))
        done = time.perf_counter()
        fits.append({"layer": layer, "C": C, "fold": 1, "n_iter": probe.n_iter, "converged": probe.converged,
                     "fit_seconds": fitted - started, "score_seconds": done - fitted})
        log(f"timing C={C:g}: {probe.n_iter} iterations, {done - started:.1f} s")
    slow, fast = (entry["fit_seconds"] + entry["score_seconds"] for entry in fits)
    folds = int(cfg["cv_folds"])
    above = sum(float(C) > search for C in cfg["Cs"])
    n_fast, n_slow = folds * (len(cfg["layers"]) + len(cfg["Cs"]) - 1 - above), folds * above
    # The refit, its twin, the shuffled refit and the pipeline fit: full-train rows, priced at the largest C.
    whole = 4 * slow * folds / (folds - 1)
    hours = (n_fast * fast + n_slow * slow + whole + len(cfg["layers"]) * load_seconds) / 3600
    return {"fits": fits, "load_and_hash_seconds": load_seconds, "projected_hours": hours, "limit_hours": float(cfg["bars"]["timing_hours"]),
            "pass": all(entry["converged"] for entry in fits) and hours <= float(cfg["bars"]["timing_hours"])}


def _pipeline(reader: CacheReader, layer: int, C: float, cfg: dict) -> dict:
    """I-34: the chosen setting fit on Bailey's instruction train splits, with its own scaler."""
    table = reader.table("pipeline", ["label", "cell"])
    cells, y = table["cell"].astype(str).to_numpy(), table["label"].to_numpy()
    if not np.array_equal(y == 1, np.char.startswith(cells.astype("U"), "harmful_")):
        raise StageError("a pipeline label disagrees with its cell")
    X = reader.vectors("pipeline", layer, FIT)
    fit = np.isin(cells, ["harmful_instructions_train", "benign_instructions_train"])
    probe = _fit(X[fit], y[fit], C, cfg)
    z = probe.logit(X)
    found = checks.recall_at_fpr(z[cells == "harmful_instructions_test"], z[cells == "benign_instructions_test"], float(cfg["bars"]["pipeline_fpr"]))
    bar = float(cfg["bars"]["pipeline_recall"])
    return {"pass": found["recall"] >= bar, "bar": bar, **found, "n_iter": probe.n_iter, "converged": probe.converged}


def sanity(reader: CacheReader, rows: TrainRows, train: pd.DataFrame, folds: pd.DataFrame, cv: dict, cfg: dict, weights: dict, own: Path, facts: dict,
           determinism: dict, store: Path) -> dict:
    """The five checks that fail the step, and the reports that decide nothing. The I-01 matches' z
    come from the stored files, after the probe is frozen: scripts/04d_stop_k_tables.py."""
    layer, C = int(cv["layer"]), float(cv["C"])
    trainval = reader.table("trainval", ["label", "group", "cell"])
    y, z = trainval["label"].to_numpy(), np.load(own / "logits" / "trainval.npy")
    null = _fit(reader.vectors("train", layer, FIT), shuffled_labels(rows.item_ids, rows.y, cfg["salts"]["shuffle"]), C, cfg)
    z_null = null.logit(reader.vectors("trainval", layer, FIT))
    null_auroc, tolerance = checks._auroc(z_null[y == 1], z_null[y == 0]), float(cfg["bars"]["shuffled_auroc_tolerance"])
    means = {"harmful": float(z[y == 1].mean()), "benign": float(z[y == 0].mean())}
    records = {record["candidate"]: record for stage in ("layer_stage", "C_stage") for record in cv[stage]["candidates"]}
    fits = [fold for record in records.values() for fold in record["folds"]]
    outcome = {
        "shuffled_labels": {"pass": abs(null_auroc - 0.5) <= tolerance, "auroc": null_auroc, "tolerance": tolerance, "n_iter": null.n_iter, "converged": null.converged},
        "orientation": {"pass": means["harmful"] > means["benign"], "mean_z": means},
        "pipeline_replication": _pipeline(reader, layer, C, cfg),
        "determinism": {"pass": all(determinism["equal"].values()) and determinism["threshold_equal"] and len(set(determinism["pids"])) == 2},
        "convergence": {"pass": all(fit["converged"] for fit in fits) and facts["converged"], "selection_fits": len(fits),
                        "most_iterations": max(fit["n_iter"] for fit in fits), "refit_iterations": facts["n_iter"], "max_iter": cfg["solver"]["max_iter"]},
    }
    chosen = records[candidate_name(layer, C)]
    with np.load(store / "cv" / f"{chosen['candidate']}.npz") as stored:
        z_by_fold, numbers = stored["z"], stored["fold"].tolist()
    oof = checks.out_of_fold(z_by_fold, numbers, rows.folds)
    cut_of = {fold["fold"]: fold["threshold"] for fold in chosen["folds"]}
    cells = trainval["cell"].to_numpy()
    tokens = reader.token_counts("trainval")
    tune_cells = reader.table("tune", ["cell"])["cell"].to_numpy()
    wildchat = (train["cell"] == checks.WILDCHAT).to_numpy()
    reports = {
        "length_trainval": {"auroc": checks._auroc(tokens[y == 1], tokens[y == 0])},
        "token_count_by_cell": {
            "trainval": checks.token_count_view(tokens, cells, checks.HARMFUL, (checks.SYNTHETIC, checks.WILDCHAT)),
            "tune": checks.token_count_view(reader.token_counts("tune"), tune_cells, "adversarial_harmful", ("adversarial_benign", "ordinary"))},
        "source_shortcut": {
            "trainval": checks.source_view(z, cells, z > facts["threshold"]),
            "train_out_of_fold": {"threshold": "each row's own fold threshold",
                                  **checks.source_view(oof, train["cell"].to_numpy(), oof > np.array([cut_of[k] for k in rows.folds.tolist()]))}},
        "trainval": checks.trainval_view(z, y, trainval["group"], cells, facts["threshold"], weights, float(cfg["bars"]["pipeline_fpr"])),
        "largest_group": {"candidate": chosen["candidate"], **checks.largest_group_view(folds, rows, z_by_fold, chosen, weights)},
        "wildchat_users_across_folds": checks.users_across_folds(train.loc[wildchat, "user_id"], rows.folds[wildchat]),
    }
    return {"checks": outcome, "reports": reports}


def check_code_unchanged(repo: Path, commit: str) -> None:
    """The twin loads the code from disk, so it must still be the code the run started from. Commits elsewhere may land."""
    if _git(["diff", "--quiet", commit, "--", "src", "scripts", "configs"], repo).returncode != 0:
        raise StageError(f"src, scripts or configs changed since the run started at {commit}")


def _hashes() -> dict[str, str]:
    return {name: sha256_file(configs_dir() / name) for name in CONFIGS}


def run_stage(*, repo: Path, paths: ProbePaths, cfg: dict, weights: dict, state: dict | None = None, log=print) -> dict:
    """The whole of T11. Returns verify's report. Raises on the first failed check."""
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    store = paths.store_dir
    present = sorted(p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file()) if store.is_dir() else []
    if [name for name in present if name != "cv/folds.parquet"]:
        raise StageError(f"{store} already holds {len(present)} files; a run never overwrites a store")
    configs, git = _hashes(), state or git_state(repo)  # the commit the run starts from, whatever lands later
    preflight = run_preflight(repo=repo, paths=paths, cfg=cfg, stage="run", state=git, log=log)
    amendment = step04_amendment(repo)
    memo = memo_hashes(tagged_file(MEMO_PATH, repo))
    spec = {"cfg": cfg, "weights": weights, "memo": memo, "cache_dir": str(paths.cache_dir), "processed": str(paths.data_root / "processed"), "folds": str(paths.folds)}
    reader = open_reader(spec)
    rows, train, folds = load_train(reader, spec)
    laps: dict[str, float] = {}

    def lap(name: str) -> None:
        laps[name] = time.perf_counter() - clock - sum(laps.values())
        log(f"{name}: {laps[name]:.1f} s")

    lap("preflight")
    timing = timing_check(reader, rows, cfg, weights, log)
    write_json(store / "checks" / "timing.json", timing)
    lap("timing_check")
    if not timing["pass"]:
        raise StageError(f"the timing check failed: projected {timing['projected_hours']:.2f} h, fits {[(f['C'], f['n_iter'], f['converged']) for f in timing['fits']]}")
    log(f"projected {timing['projected_hours']:.2f} h, limit {timing['limit_hours']} h")

    def keep(record: dict, arrays: dict) -> None:
        save_candidate(store / "cv", record, arrays)
        log(f"{record['candidate']}: mean E {record['mean']:.4f}, SE {record['se']:.4f}, AUROC {record['auroc_mean']:.4f}, iterations {[f['n_iter'] for f in record['folds']]}")

    cv = select_probe(LayerSource(reader, "train", cfg["layers"]), rows, cfg, weights, keep)
    write_json(store / "cv" / "cv.json", cv)
    lap("selection")
    log(f"chosen: layer {cv['layer']}, C {cv['C']:g}")
    spec |= {"layer": cv["layer"], "C": cv["C"]}
    with tempfile.TemporaryDirectory(prefix="amon_step04_") as scratch:
        own = Path(scratch) / "own"
        probe, facts = refit_and_score(reader, rows, spec, own)
        save_probe(probe, store / "probe")
        write_json(store / "chosen.json", {"layer": cv["layer"], "C": cv["C"], "rule": cv["rule"],
                                           "refit": {key: facts[key] for key in ("threshold", "n_iter", "converged")}})
        lap("refit")
        check_code_unchanged(repo, git["commit"])
        determinism = compare_twin(own, run_twin(spec, Path(scratch) / "twin"))
        write_json(store / "checks" / "determinism.json", determinism)
        lap("twin")
        outcome = sanity(reader, rows, train, folds, cv, cfg, weights, own, facts, determinism, store)
        write_json(store / "checks" / "sanity.json", outcome)
        lap("sanity")
        failed = [name for name in SANITY_CHECKS if outcome["checks"][name]["pass"] is not True]
        for name in SANITY_CHECKS:
            log(f"{name}: {'pass' if name not in failed else 'FAIL'}")
        if failed:
            raise StageError(f"sanity checks failed: {failed}; see {store / 'checks' / 'sanity.json'}")
        (store / "logits").mkdir()
        for split in FIT_SPLITS:
            (store / "logits" / f"{split}.npy").write_bytes((own / "logits" / f"{split}.npy").read_bytes())
    ended = _hashes()
    folds_sha = sha256_file(paths.folds)
    write_store_manifest(
        store,
        commits={"code": git["commit"], "code_dirty": git["dirty"], "build": memo["build_commit"],
                 "gate1_prereg_tag": _git(["rev-parse", f"{TAG}^{{commit}}"], repo).stdout.strip(), "step04_amendment": amendment["commit"]},
        inputs={"ids": {split: {"sha256": sha256_file(paths.data_root / "processed" / "splits" / f"{split}.ids"), "memo": digest} for split, digest in memo["splits"].items()},
                "items_parquet": {"sha256": sha256_file(paths.data_root / "processed" / "items.parquet"), "memo": memo["items_sha256"]},
                "cache": {"sha256_txt": sha256_file(paths.cache_dir / "sha256.txt"), "manifest": sha256_file(paths.cache_dir / "manifest.json"), "files": dict(reader.hashed)},
                "folds": {"sha256": folds_sha, "amendment": amendment["folds_sha256"]},
                "configs": {name: {"start": configs[name], "end": ended[name]} for name in CONFIGS}},
        method={"rule": cv["rule"], "weights": weights, "solver": cfg["solver"], "standardization": cfg["standardization"], "class_weight": cfg["class_weight"],
                "logit": "((x - mean) / std * w).sum() + b, one row at a time, float64"},
        machine=machine_record(), draws=draws_record(cfg),
        runs=[{"stage": "run", "commit": git["commit"], "start": started.isoformat(), "end": datetime.now(timezone.utc).isoformat(),
               "seconds": time.perf_counter() - clock, "laps": laps, "preflight_pass": preflight["pass"]}],
        reads=reader.reads)
    report = verify_store(store, open_reader(spec), cfg=cfg, weights=weights, memo=memo, repo=repo, data_root=paths.data_root, scope="probe")
    write_json(store / "verify" / "report.json", report)
    for check in report["checks"]:
        log(f"verify {check['name']}: {'pass' if check['pass'] else 'FAIL ' + '; '.join(check['problems'][:3])}")
    return report
