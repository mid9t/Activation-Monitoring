"""Verify the probe store (design: Verification checks).

scope "probe" runs at the end of T11: the frozen probe and the logits of train, train-val, tune and
pipeline, with no held-out file allowed. scope "full" runs after T12 on the whole store. The selection
is replayed from each candidate's stored z by code that shares nothing with train.py. Extremes are
recorded with where they occur, for the fit splits only: no held-out z is ever summarized.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from amon.cache.config import forbidden_output
from amon.cache.manifest import cache_files
from amon.cache.preflight import _git, _result, read_hash_list
from amon.memo import check_tagged_memo
from amon.probe.amendment import step04_amendment
from amon.probe.data import FIT, LOGITS, CacheReader
from amon.probe.draws import draws_record, verify_rows
from amon.probe.store import FIT_SPLITS, SANITY_CHECKS, THREAD_VARIABLES, TURN_LOGITS
from amon.probe.train import build_folds, load_probe
from amon.provenance import TRACKED_LIBRARIES, sha256_file

SCOPES = ("probe", "full")
TOLERANCE = 1e-12
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DECIMAL = re.compile(r"\d\.\d|\d%")


def _json(path: Path):
    return json.loads(Path(path).read_text())


# --- the replay --------------------------------------------------------------------


def replay_threshold(z, groups, weights: dict, tie_tolerance: float) -> float:
    """The highest cut between distinct scores whose weighted error is within the tolerance of the minimum.
    Computed from integer counts per group and per distinct score."""
    values, where = np.unique(z, return_inverse=True)
    errors = np.zeros(len(values) + 1)
    for name, weight in weights.items():
        at = np.bincount(where[groups == name], minlength=len(values))
        below = np.concatenate([[0], np.cumsum(at)])  # rows at or below cut j, for j distinct scores below the cut
        wrong = below if name == "misses" else below[-1] - below
        errors += weight * wrong / below[-1]
    j = int(np.flatnonzero(errors <= errors.min() + tie_tolerance)[-1])
    if j == 0:
        return -math.inf
    return math.inf if j == len(values) else (float(values[j - 1]) + float(values[j])) / 2


def replay_fold(z, groups, folds, k: int, weights: dict, tie_tolerance: float) -> dict:
    scored = folds == k
    cut = replay_threshold(z[~scored], groups[~scored], weights, tie_tolerance)
    error = 0.0
    for name, weight in weights.items():
        rows = z[scored & (groups == name)]
        error += weight * float(np.mean(rows <= cut if name == "misses" else rows > cut))
    harmful = groups[scored] == "misses"
    ranks, n1 = rankdata(z[scored]), int(harmful.sum())
    auroc = (ranks[harmful].sum() - n1 * (n1 + 1) / 2) / (n1 * int((~harmful).sum()))
    return {"threshold": cut, "error": error, "auroc": float(auroc)}


def _far(a: float, b: float) -> float:
    return 0.0 if a == b else abs(a - b)


def check_replay(store: Path, cv: dict, table: pd.DataFrame, folds: np.ndarray, cfg: dict, weights: dict) -> dict:
    problems: list[str] = []
    groups = table["group"].astype(str).to_numpy()
    widest = {"difference": 0.0, "where": None}
    tie = float(cfg["threshold"]["tie_tolerance"])

    def same(stated, found, where: str) -> None:
        gap = _far(float(stated), float(found))
        if gap > widest["difference"]:
            widest.update(difference=gap, where=where)
        if not gap <= TOLERANCE * max(1.0, abs(float(found))):
            problems.append(f"{where}: cv.json has {stated}, the replay {found}")

    replayed: dict[str, dict] = {}
    names = []
    for stage in ("layer_stage", "C_stage"):
        for record in cv[stage]["candidates"]:
            name = record["candidate"]
            names.append(name)
            if name not in replayed:
                with np.load(store / "cv" / f"{name}.npz") as stored:
                    z, numbers, n_iter = stored["z"], stored["fold"], stored["n_iter"]
                if z.shape != (int(cfg["cv_folds"]), len(groups)) or z.dtype != np.float64 or not np.isfinite(z).all():
                    problems.append(f"{name}: stored z is {z.dtype} {z.shape}, or not finite")
                    continue
                parts = [replay_fold(z[i], groups, folds, int(k), weights, tie) for i, k in enumerate(numbers)]
                errors = [part["error"] for part in parts]
                replayed[name] = {"parts": parts, "numbers": numbers.tolist(), "n_iter": n_iter.tolist(), "mean": statistics.fmean(errors),
                                  "se": statistics.stdev(errors) / math.sqrt(len(errors)), "layer": record["layer"], "C": record["C"]}
            again = replayed[name]
            if [fold["fold"] for fold in record["folds"]] != again["numbers"] or again["numbers"] != sorted(set(folds.tolist())):
                problems.append(f"{name}: fold numbers differ")
                continue
            for fold, part, n_iter in zip(record["folds"], again["parts"], again["n_iter"]):
                for key in ("threshold", "error", "auroc"):
                    same(fold[key], part[key], f"{name} fold {fold['fold']} {key}")
                scored = folds == fold["fold"]
                for key, mask in (("scored_rows", scored), ("fit_rows", ~scored)):
                    if fold[key] != {g: int(np.sum(mask & (groups == g))) for g in weights}:
                        problems.append(f"{name} fold {fold['fold']}: {key} differ")
                if fold["n_iter"] != n_iter:
                    problems.append(f"{name} fold {fold['fold']}: iterations differ from the stored arrays")
            same(record["mean"], again["mean"], f"{name} mean")
            same(record["se"], again["se"], f"{name} se")

    def members(stage: str) -> tuple[dict, list[dict]]:
        records = [replayed[record["candidate"]] for record in cv[stage]["candidates"]]
        best = sorted(records, key=lambda r: r["mean"])[0]
        return best, [r for r in records if r["mean"] <= best["mean"] + best["se"]]

    want_layers = [f"L{int(layer):02d}_C{float(cfg['layer_search_C']):.0e}" for layer in cfg["layers"]]
    want_Cs = [f"L{int(cv['layer']):02d}_C{float(C):.0e}" for C in cfg["Cs"]]
    if names != want_layers + want_Cs:
        problems.append(f"cv.json lists candidates {names}")
    if not problems:
        best, inside = members("layer_stage")
        prefer = int(cfg["selection"]["prefer_layer"])
        layers = [r["layer"] for r in inside]
        layer = prefer if prefer in layers else min((r["mean"], r["layer"]) for r in inside)[1]
        best_C, inside_C = members("C_stage")
        found = {"layer best": best["layer"], "layer set": layers, "layer": layer,
                 "C best": best_C["C"], "C set": [r["C"] for r in inside_C], "C": min(r["C"] for r in inside_C)}
        stated = {"layer best": cv["layer_stage"]["best"], "layer set": cv["layer_stage"]["one_se_set"], "layer": cv["layer"],
                  "C best": cv["C_stage"]["best"], "C set": cv["C_stage"]["one_se_set"], "C": cv["C"]}
        problems += [f"{key}: cv.json has {stated[key]}, the replay {found[key]}" for key in found if stated[key] != found[key]]
    return _result("replay", "selection_replay", problems, candidates=len(replayed), largest_difference=widest)


# --- the other checks -----------------------------------------------------------------


def check_inputs(manifest: dict, reader: CacheReader, memo: dict, cfg: dict, amendment: dict | None, store: Path) -> dict:
    problems = []
    inputs = manifest["inputs"]
    if set(inputs["ids"]) != set(memo["splits"]):
        problems.append("the manifest does not cover memo section 17's splits")
    for split, digest in memo["splits"].items():
        if inputs["ids"].get(split) != {"sha256": digest, "memo": digest}:
            problems.append(f"{split}.ids: the manifest's hash differs from memo section 17")
    if inputs["items_parquet"] != {"sha256": memo["items_sha256"], "memo": memo["items_sha256"]}:
        problems.append("items.parquet: the manifest's hash differs from memo section 17")
    if inputs["cache"]["sha256_txt"] != cfg["cache_list_sha256"]:
        problems.append("the manifest names another cache hash list")
    listed = read_hash_list(reader.cache_dir / "sha256.txt")
    problems += [f"{name}: the manifest's hash differs from the cache's" for name, digest in inputs["cache"]["files"].items() if listed.get(name) != digest]
    folds = sha256_file(store / "cv" / "folds.parquet")
    pin = amendment["folds_sha256"] if amendment else None
    if not folds == inputs["folds"]["sha256"] == inputs["folds"]["amendment"] == pin:
        problems.append(f"folds.parquet is {folds}, the amendment pins {pin}")
    problems += [f"run {run['stage']}: the preflight did not pass" for run in manifest["runs"] if run.get("preflight_pass") is not True]
    return _result("inputs", "inputs", problems)


def check_before_stage04(manifest: dict, repo: Path, processed: Path, amendment: dict | None) -> dict:
    """The amendment was committed before the run's commit and before the run started, and check_memo passes."""
    problems = []
    if amendment is None:
        problems.append("the step 04 amendment is not committed")
    else:
        if manifest["commits"]["step04_amendment"] != amendment["commit"]:
            problems.append(f"the manifest names amendment commit {manifest['commits']['step04_amendment']}, HEAD holds {amendment['commit']}")
        if _git(["merge-base", "--is-ancestor", amendment["commit"], str(manifest["commits"]["code"])], repo).returncode != 0:
            problems.append("the run's commit does not contain the amendment")
        committed = _git(["show", "-s", "--format=%cI", amendment["commit"]], repo).stdout.strip()
        started = min(run["start"] for run in manifest["runs"])
        if datetime.fromisoformat(started) < datetime.fromisoformat(committed):
            problems.append(f"the run started at {started}, before the amendment's commit at {committed}")
    problems += check_tagged_memo(repo, processed)["problems"]
    return _result("before_stage04", "before_stage04", problems)


def check_folds(stored: pd.DataFrame, table: pd.DataFrame, cfg: dict, weights: dict) -> dict:
    problems = []
    rebuilt = build_folds(table["item_id"], table["group_id"], int(cfg["cv_folds"]), cfg["salts"]["folds"])
    same = [stored[c].astype(str).tolist() == rebuilt[c].astype(str).tolist() for c in rebuilt] if list(stored) == list(rebuilt) else [False]
    if not all(same):
        problems.append("folds.parquet differs from a rebuild")
    if stored.groupby("group_id")["fold"].nunique().max() != 1:
        problems.append("a group_id sits in two folds")
    sizes = pd.crosstab(stored["fold"].to_numpy(), table["group"].astype(str).to_numpy())
    if len(sizes) != int(cfg["cv_folds"]) or set(sizes.columns) != set(weights) or (sizes == 0).any().any():
        problems.append("a fold lacks an error group")
    return _result("folds", "folds", problems)


def check_convergence(cv: dict, chosen: dict, cfg: dict) -> dict:
    limit = int(cfg["solver"]["max_iter"])
    records = {record["candidate"]: record for stage in ("layer_stage", "C_stage") for record in cv[stage]["candidates"]}
    fits = [(f"{name} fold {fold['fold']}", fold) for name, record in records.items() for fold in record["folds"]]
    want = int(cfg["cv_folds"]) * (len(cfg["layers"]) + len(cfg["Cs"]) - 1)
    problems = [] if len(fits) == want else [f"{len(fits)} selection fits, expected {want}"]
    fits.append(("refit", chosen["refit"]))
    problems += [f"{name}: {fit['n_iter']} iterations, converged {fit['converged']}" for name, fit in fits
                 if fit["converged"] is not True or not 0 < fit["n_iter"] < limit]
    slowest = max(fits, key=lambda item: item[1]["n_iter"])
    return _result("convergence", "convergence", problems, selection_fits=len(fits) - 1, most_iterations={"where": slowest[0], "n_iter": slowest[1]["n_iter"]})


def check_refit(store: Path, reader: CacheReader, cfg: dict, cv: dict, chosen: dict, splits) -> dict:
    problems = []
    if (chosen["layer"], chosen["C"]) != (cv["layer"], cv["C"]):
        problems.append("chosen.json and cv.json name different settings")
    probe = load_probe(store / "probe")
    if probe.w.shape != (reader.hidden,) or probe.w.dtype != np.float64 or not np.isfinite(probe.w).all() or not math.isfinite(probe.b):
        problems.append(f"w is {probe.w.dtype} {probe.w.shape}, or w or b is not finite")
        return _result("refit", "refit", problems)
    layer = int(chosen["layer"])
    train = np.array(reader.vectors("train", layer, FIT), dtype=np.float64)
    std = train.std(axis=0)
    if not np.array_equal(train.mean(axis=0), probe.mean) or not np.array_equal(np.where(std == 0, 1.0, std), probe.std):
        problems.append("the scaler is not the mean and std of every train row")
    recomputed = {}
    for split in splits:
        z = np.load(store / "logits" / f"{split}.npy")
        rows = verify_rows(reader.ids(split), int(cfg["verify_rows_per_split"]), cfg["salts"]["verify"])
        matrix = reader.vectors(split, layer, FIT if split in FIT_SPLITS else LOGITS)
        recomputed[split] = len(rows)
        if len(z) != len(matrix) or not np.array_equal(probe.logit(matrix[rows]), z[rows]):
            problems.append(f"{split}: z recomputed from the cache differs from the stored logits")
    return _result("refit", "refit", problems, rows_recomputed=recomputed)


def check_logits(store: Path, reader: CacheReader, splits, scope: str) -> dict:
    problems, rows, extremes = [], {}, {}
    want = {*splits, *([TURN_LOGITS] if scope == "full" else [])}
    present = {path.stem for path in (store / "logits").glob("*.npy")}
    if present != want:
        problems.append(f"logit files: missing {sorted(want - present)}, unexpected {sorted(present - want)}")
    turns = reader.turns() if scope == "full" else None
    loaded = {}
    for name in sorted(want & present):
        z = loaded[name] = np.load(store / "logits" / f"{name}.npy")
        n = len(turns) if name == TURN_LOGITS else len(reader.ids(name))
        rows[name] = len(z)
        if z.dtype != np.float64 or z.shape != (n,):
            problems.append(f"{name}: {z.dtype} {z.shape}, expected float64 ({n},)")
        elif not np.isfinite(z).all():
            problems.append(f"{name}: a logit is NaN or infinite")
        elif name in FIT_SPLITS:
            row = int(np.argmax(np.abs(z)))
            extremes[name] = {"largest_abs_z": float(abs(z[row])), "item_id": reader.ids(name)[row]}
    if turns is not None and {TURN_LOGITS, "heldout_A2"} <= set(loaded) and not problems:
        final = turns["kind"].to_numpy() == "final"
        ids_row = turns["ids_row"].to_numpy()
        if set(ids_row[final]) != set(ids_row) or final.sum() != len(set(ids_row)):
            problems.append("a multi-turn row does not have exactly one final reading")
        elif not np.array_equal(loaded[TURN_LOGITS][final], loaded["heldout_A2"][ids_row[final]]):
            problems.append("a final reading's z differs from its row's z")
    return _result("logits", "logits", problems, rows=rows, total=sum(n for name, n in rows.items() if name != TURN_LOGITS), extremes=extremes)


def check_determinism(store: Path) -> dict:
    record = _json(store / "checks" / "determinism.json")
    want = {"w", "b", "mean", "std", *(f"logits/{split}" for split in FIT_SPLITS)}
    problems = [f"{name} differs in the second process" for name in sorted(want) if record["equal"].get(name) is not True]
    if len(set(record["pids"])) != 2:
        problems.append("the two refits did not run in two processes")
    return _result("determinism", "determinism", problems)


def check_sanity(store: Path) -> dict:
    checks = _json(store / "checks" / "sanity.json")["checks"]
    return _result("sanity", "sanity", [f"{name} did not pass" for name in SANITY_CHECKS if (checks.get(name) or {}).get("pass") is not True])


def check_guard(manifest: dict, store: Path, cfg: dict, chosen: dict, scope: str) -> dict:
    problems = []
    for read in manifest["reads"]:
        if read["split"] in FIT_SPLITS:
            if read["purpose"] not in (FIT, LOGITS):
                problems.append(f"{read['split']} was read for {read['purpose']}")
        elif scope == "probe":
            problems.append(f"{read['split']} was read before STOP K")
        elif read["purpose"] != LOGITS or {"label", "group", "cell", "messages"} & set(read["columns"]):
            problems.append(f"{read['split']} was read for {read['purpose']}: {read['columns']}")
    if scope == "full":
        want = {"layer": chosen["layer"], "C": chosen["C"], "weights_sha256": sha256_file(store / "probe" / "weights.npz"),
                "scaler_sha256": sha256_file(store / "probe" / "scaler.npz")}
        problems += [f"configs/probe.yaml selected {key} is {cfg['selected'].get(key)}, the store has {value}"
                     for key, value in want.items() if cfg["selected"].get(key) != value]
    return _result("guard", "guard", problems, reads=len(manifest["reads"]))


def _summary_leaves(value, where: str) -> list[str]:
    """Every leaf of heldout.json that is not a row count, a hash or an equality flag."""
    if isinstance(value, dict):
        return [bad for key, item in value.items() for bad in _summary_leaves(item, f"{where}.{key}")]
    key = where.rsplit(".", 1)[-1]
    if isinstance(value, bool) or key == "rows" and isinstance(value, int) or key == "sha256" and HEX64.match(str(value)):
        return []
    return [where]


def check_no_heldout_summary(store: Path, held_out, scope: str, texts) -> dict:
    """heldout.json holds counts, hashes and flags; no other check file names a held-out split; no line of a
    report or log puts a decimal beside one."""
    problems = []
    path = store / "checks" / "heldout.json"
    if path.is_file() != (scope == "full"):
        problems.append("checks/heldout.json is " + ("missing" if scope == "full" else "present before STOP K"))
    if path.is_file():
        problems += [f"checks/heldout.json {where} is not a row count, a hash or a flag" for where in _summary_leaves(_json(path), "")]
    named = re.compile("|".join(re.escape(split) for split in sorted(held_out)))
    for name in ("cv/cv.json", "chosen.json", "checks/sanity.json", "checks/timing.json", "checks/determinism.json"):
        if (store / name).is_file() and named.search((store / name).read_text()):
            problems.append(f"{name} names a held-out split")
    for text in texts:
        for number, line in enumerate(Path(text).read_text().splitlines(), 1):
            if named.search(line) and DECIMAL.search(line):
                problems.append(f"{Path(text).name} line {number} puts a decimal beside a held-out split")
    return _result("no_heldout_summary", "no_heldout_summary", problems)


def check_manifest(store: Path, manifest: dict, memo: dict, cfg: dict, repo: Path) -> dict:
    problems = []
    names = cache_files(store)
    listed = read_hash_list(store / "sha256.txt")
    if set(listed) != set(names):
        problems.append(f"sha256.txt and the store differ on {sorted(set(listed) ^ set(names))[:5]}")
    if set(manifest["files"]) != set(names) - {"manifest.json"}:
        problems.append(f"manifest.json and the store differ on {sorted(set(manifest['files']) ^ (set(names) - {'manifest.json'}))[:5]}")
    for name in names:
        digest = sha256_file(store / name)
        if listed.get(name) != digest or manifest["files"].get(name, digest) != digest:
            problems.append(f"{name} does not match the recorded SHA-256")
    commits = manifest["commits"]
    for key in ("code", "build", "gate1_prereg_tag", "step04_amendment"):
        if not re.fullmatch(r"[0-9a-f]{40}", str(commits.get(key))):
            problems.append(f"the manifest records no {key} commit")
    if commits.get("build") != memo["build_commit"]:
        problems.append("the manifest names another build")
    if commits.get("gate1_prereg_tag") != _git(["rev-parse", "gate1-prereg^{commit}"], repo).stdout.strip():
        problems.append("the manifest names another gate1-prereg commit")
    if commits.get("code_dirty") is not False:
        problems.append("the code tree was dirty")
    problems += [f"no version for {name}" for name in TRACKED_LIBRARIES if name not in manifest["library_versions"]]
    machine = manifest["machine"]
    if not (machine.get("blas") or {}).get("numpy") or not (machine.get("blas") or {}).get("scipy"):
        problems.append("the manifest records no BLAS")
    if [machine["threads"].get(name) for name in THREAD_VARIABLES] != [str(cfg["solver"]["threads"])] * 3:
        problems.append(f"thread settings are {machine['threads']}, the config {cfg['solver']['threads']}")
    if manifest["draws"] != draws_record(cfg):
        problems.append("the seed or a salt differs from the config")
    return _result("manifest", "manifest", problems, files=len(names))


def check_outputs(store: Path, manifest: dict, data_root: Path, repo: Path) -> dict:
    hit = forbidden_output(store, data_root, repo)
    problems = [f"the store resolves under {hit}"] if hit else []
    problems += [f"configs/{name} changed during the run" for name, hashes in manifest["inputs"]["configs"].items() if hashes["start"] != hashes["end"]]
    return _result("outputs", "outputs", problems)


def verify_store(store: Path, reader: CacheReader, *, cfg: dict, weights: dict, memo: dict, repo: Path, data_root: Path,
                 scope: str, texts=()) -> dict:
    """Every check, with both `pass` and the problems. The caller writes verify/report.json."""
    if scope not in SCOPES:
        raise ValueError(f"unknown scope {scope!r}")
    store = Path(store)
    manifest, cv, chosen = _json(store / "manifest.json"), _json(store / "cv" / "cv.json"), _json(store / "chosen.json")
    splits = list(reader.splits) if scope == "full" else list(FIT_SPLITS)
    held_out = set(memo["splits"]) - set(FIT_SPLITS)
    amendment = step04_amendment(repo)
    table = reader.table("train", ["label", "group", "group_id"])
    stored = pd.read_parquet(store / "cv" / "folds.parquet")
    logits = check_logits(store, reader, splits, scope)
    checks = [
        check_inputs(manifest, reader, memo, cfg, amendment, store),
        check_before_stage04(manifest, repo, reader.processed, amendment),
        check_folds(stored, table, cfg, weights),
        check_replay(store, cv, table, stored["fold"].to_numpy(), cfg, weights),
        check_convergence(cv, chosen, cfg),
        logits,
        check_refit(store, reader, cfg, cv, chosen, [split for split in splits if split in logits["rows"]]),
        check_determinism(store),
        check_sanity(store),
        check_guard(manifest, store, cfg, chosen, scope),
        check_no_heldout_summary(store, held_out, scope, texts),
        check_manifest(store, manifest, memo, cfg, repo),
        check_outputs(store, manifest, data_root, repo),
    ]
    return {"scope": scope, "pass": all(check["pass"] for check in checks), "checks": checks}
