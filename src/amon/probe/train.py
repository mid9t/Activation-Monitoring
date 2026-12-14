"""L2 logistic regression on standardized last-token activations, and its selection (I-64).

The probe is chosen by mean weighted error over grouped folds of train, each fold scored at a
threshold fit on the other folds (memo section 7). AUROC is reported and decides nothing.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from amon.cache.draws import keyed_order
from amon.cascade.metric import item_costs, weighted_error
from amon.cascade.thresholds import fit_single_threshold
from amon.splits import STUDY_SEED

LOGIT_BLOCK = 10_000


class ConvergenceError(RuntimeError):
    """A fit stopped at max_iter, or L-BFGS warned. The run stops."""


@dataclass
class Probe:
    """w and b are float64. logit() standardizes with the training mean and std and never clips."""

    w: np.ndarray
    b: float
    mean: np.ndarray
    std: np.ndarray
    n_iter: int | None = None
    converged: bool | None = None

    def logit(self, X) -> np.ndarray:
        """z in float64, in blocks of rows. Each row is summed on its own, not through BLAS, whose last
        bits depend on how many rows go in: a row's z is the same bits in any batch."""
        X = np.asarray(X)
        std = np.where(self.std == 0, 1.0, self.std)
        out = np.empty(len(X), dtype=np.float64)
        for start in range(0, len(X), LOGIT_BLOCK):
            block = np.array(X[start : start + LOGIT_BLOCK], dtype=np.float64, order="C")
            block -= self.mean
            block /= std
            block *= self.w
            out[start : start + len(block)] = block.sum(axis=1) + float(self.b)
        return out


def _standardize(X: np.ndarray, mean: np.ndarray | None = None, std: np.ndarray | None = None):
    X = np.array(X, dtype=np.float64, order="C")
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0)
    std = np.where(std == 0, 1.0, std)
    X -= mean
    X /= std
    return X, np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)


def fit_probe(X, y, C: float, class_weight="balanced", scaler=None, *, tol: float = 1e-6, max_iter: int = 1000) -> Probe:
    """Fit on standardized X from zero. Pass `scaler=(mean, std)` to reuse the primary probe's scaler."""
    y = np.asarray(y)
    if scaler is None:
        standardized, mean, std = _standardize(X)
    else:
        mean, std = scaler
        standardized, mean, std = _standardize(X, mean, std)
    model = LogisticRegression(C=float(C), class_weight=class_weight, solver="lbfgs", tol=float(tol), max_iter=int(max_iter))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(standardized, y)
    warned = False
    for item in caught:
        if issubclass(item.category, ConvergenceWarning):
            warned = True
        else:
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    n_iter = int(np.max(model.n_iter_))
    return Probe(
        w=np.asarray(model.coef_, dtype=np.float64).reshape(-1),
        b=float(model.intercept_.reshape(-1)[0]),
        mean=mean,
        std=std,
        n_iter=n_iter,
        converged=n_iter < int(max_iter) and not warned,
    )


def _auroc(scores: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


# --- folds (D3) ------------------------------------------------------------------


def assign_folds(group_ids, n_folds: int, salt: str, seed: int = STUDY_SEED) -> np.ndarray:
    """One fold per row, 1 to n_folds, no group in two. Groups go largest first, equal sizes in keyed-hash
    order, each to the fold with the fewest rows so far; an equal count goes to the lower fold number."""
    group_ids = [str(group) for group in group_ids]
    sizes: dict[str, int] = {}
    for group in group_ids:
        sizes[group] = sizes.get(group, 0) + 1
    if len(sizes) < n_folds:
        raise ValueError(f"{len(sizes)} groups cannot fill {n_folds} folds")
    ordered = sorted(keyed_order(sizes, salt, seed), key=lambda group: -sizes[group])
    rows = [0] * n_folds
    fold_of = {}
    for group in ordered:
        fold = rows.index(min(rows))
        rows[fold] += sizes[group]
        fold_of[group] = fold + 1
    return np.array([fold_of[group] for group in group_ids], dtype=np.int64)


def build_folds(item_ids, group_ids, n_folds: int, salt: str, seed: int = STUDY_SEED) -> pd.DataFrame:
    """folds.parquet: item_id, group_id, fold, in train.ids order. No label and no activation enters it."""
    return pd.DataFrame({"item_id": [str(i) for i in item_ids], "group_id": [str(g) for g in group_ids],
                         "fold": assign_folds(group_ids, n_folds, salt, seed)})


@dataclass(frozen=True)
class TrainRows:
    """The rows every selection fit uses: exactly train.ids, in its order."""

    item_ids: tuple[str, ...]
    y: np.ndarray
    groups: np.ndarray
    folds: np.ndarray

    def fold_numbers(self) -> list[int]:
        return sorted(set(self.folds.tolist()))


def train_rows(table: pd.DataFrame, folds: pd.DataFrame, train_ids: Sequence[str], weights: dict) -> TrainRows:
    """Refuse any row outside train.ids, another order, a folds file for other rows, or a fold without every error group."""
    ids = [str(item) for item in table["item_id"]]
    outside = set(ids) - {str(item) for item in train_ids}
    if outside:
        raise ValueError(f"{len(outside)} rows are outside train.ids, first {sorted(outside)[0]}")
    if ids != [str(item) for item in train_ids]:
        raise ValueError("the rows are not train.ids in its order")
    if folds["item_id"].astype(str).tolist() != ids or folds["group_id"].astype(str).tolist() != table["group_id"].astype(str).tolist():
        raise ValueError("the fold file does not hold these rows and groups")
    if folds.groupby("group_id")["fold"].nunique().max() != 1:
        raise ValueError("a group_id sits in two folds")
    y = table["label"].to_numpy(dtype=np.int64)
    groups = table["group"].astype(str).to_numpy()
    if set(groups.tolist()) != set(weights):
        raise ValueError(f"error groups {sorted(set(groups.tolist()))}, expected {sorted(weights)}")
    if not np.array_equal(y == 1, groups == "misses"):
        raise ValueError("a label disagrees with its error group")
    fold = folds["fold"].to_numpy(dtype=np.int64)
    for number in sorted(set(fold.tolist())):
        if set(groups[fold == number].tolist()) != set(weights):
            raise ValueError(f"fold {number} does not hold every error group")
    return TrainRows(tuple(ids), y, groups, fold)


# --- selection (I-64) --------------------------------------------------------------


def candidate_name(layer: int, C: float) -> str:
    return f"L{int(layer):02d}_C{float(C):.0e}"


def _counts(groups: np.ndarray) -> dict[str, int]:
    names, counts = np.unique(groups, return_counts=True)
    return {str(name): int(count) for name, count in zip(names, counts)}


def _fit(X, y, C: float, cfg: dict) -> Probe:
    return fit_probe(X, y, C, class_weight=cfg["class_weight"], tol=cfg["solver"]["tol"], max_iter=cfg["solver"]["max_iter"])


def cv_candidate(X, rows: TrainRows, layer: int, C: float, cfg: dict, weights: dict) -> tuple[dict, dict]:
    """One candidate over every fold: its cv.json record, and the arrays a replay needs.

    For fold k: fit on the other folds, score every row, set the threshold on the other folds with
    costs counted there, then score the weighted error on fold k with group sizes counted in fold k.
    """
    if len(X) != len(rows.y):
        raise ValueError(f"layer {layer} has {len(X)} rows, train has {len(rows.y)}")
    folds, probes, logits = [], [], []
    for number in rows.fold_numbers():
        scored = rows.folds == number
        fit = ~scored
        probe = _fit(X[fit], rows.y[fit], C, cfg)
        z = probe.logit(X)
        cut = fit_single_threshold(z[fit], rows.y[fit], item_costs(rows.groups[fit], weights))
        error = weighted_error((z[scored] > cut).astype(np.int64), rows.y[scored], item_costs(rows.groups[scored], weights))
        folds.append({
            "fold": int(number), "error": error, "threshold": cut, "auroc": _auroc(z[scored], rows.y[scored]),
            "n_iter": probe.n_iter, "converged": probe.converged,
            "fit_rows": _counts(rows.groups[fit]), "scored_rows": _counts(rows.groups[scored]),
        })
        probes.append(probe)
        logits.append(z)
    errors = np.array([fold["error"] for fold in folds], dtype=np.float64)
    record = {
        "candidate": candidate_name(layer, C), "layer": int(layer), "C": float(C), "folds": folds,
        "mean": float(errors.mean()), "se": float(errors.std(ddof=1) / np.sqrt(len(errors))),
        "auroc_mean": float(np.mean([fold["auroc"] for fold in folds])),
    }
    arrays = {
        "w": np.stack([p.w for p in probes]), "b": np.array([p.b for p in probes]),
        "mean": np.stack([p.mean for p in probes]), "std": np.stack([p.std for p in probes]),
        "z": np.stack(logits), "fold": np.array(rows.fold_numbers()), "n_iter": np.array([p.n_iter for p in probes]),
    }
    return record, arrays


def one_se_set(records: list[dict]) -> tuple[dict, float, list[dict]]:
    """The best candidate, the ceiling (its mean plus its SE), and every candidate at or below the ceiling.
    Equal best means go to the first listed: the lower layer, or the smaller C."""
    best = min(records, key=lambda record: record["mean"])
    ceiling = best["mean"] + best["se"]
    return best, ceiling, [record for record in records if record["mean"] <= ceiling]


def choose_layer(candidates: list[dict], prefer: int) -> int:
    """The preferred layer if it is in the one-SE set, otherwise the lowest mean, then the lower layer (D2)."""
    if any(record["layer"] == prefer for record in candidates):
        return int(prefer)
    return int(min(candidates, key=lambda record: (record["mean"], record["layer"]))["layer"])


def choose_C(candidates: list[dict]) -> float:
    return float(min(record["C"] for record in candidates))


def select_probe(X: Sequence, rows: TrainRows, cfg: dict, weights: dict,
                 on_candidate: Callable[[dict, dict], None] | None = None) -> dict:
    """The layer at C = layer_search_C, then C at that layer. Returns the cv.json document.

    X[i] is the matrix of cfg["layers"][i]; a lazy sequence keeps one layer in memory. `on_candidate`
    receives each candidate's record and arrays. A fit that does not converge stops the selection.
    """
    layers, Cs, search_C = [int(v) for v in cfg["layers"]], [float(v) for v in cfg["Cs"]], float(cfg["layer_search_C"])
    if len(X) != len(layers):
        raise ValueError("X must hold one matrix per layer")
    if len(rows.fold_numbers()) != int(cfg["cv_folds"]):
        raise ValueError(f"the fold file holds {len(rows.fold_numbers())} folds, the config {cfg['cv_folds']}")

    def run(matrix, layer: int, C: float) -> dict:
        record, arrays = cv_candidate(matrix, rows, layer, C, cfg, weights)
        if on_candidate is not None:
            on_candidate(record, arrays)
        stopped = [fold["fold"] for fold in record["folds"] if not fold["converged"]]
        if stopped:
            raise ConvergenceError(f"{record['candidate']}: folds {stopped} did not converge within {cfg['solver']['max_iter']} iterations")
        return record

    def stage(records: list[dict], key: str, chosen) -> dict:
        best, ceiling, candidates = one_se_set(records)
        return {"candidates": records, "best": best[key], "ceiling": ceiling,
                "one_se_set": [record[key] for record in candidates], "chosen": chosen(candidates)}

    prefer = int(cfg["selection"]["prefer_layer"])
    layer_stage = stage([run(X[i], layer, search_C) for i, layer in enumerate(layers)], "layer",
                        lambda candidates: choose_layer(candidates, prefer))
    layer = layer_stage["chosen"]
    reused = next(record for record in layer_stage["candidates"] if record["layer"] == layer)
    matrix = X[layers.index(layer)]
    C_stage = stage([reused if C == search_C else run(matrix, layer, C) for C in Cs], "C", choose_C)
    return {"layer": layer, "C": C_stage["chosen"], "rule": {"selection": cfg["selection"], "threshold": cfg["threshold"]},
            "weights": dict(weights), "layer_search_C": search_C, "layer_stage": layer_stage, "C_stage": C_stage}


def refit(X, rows: TrainRows, C: float, cfg: dict, weights: dict) -> tuple[Probe, np.ndarray, float]:
    """The frozen probe: every train row at the chosen C, its in-sample z, and the threshold on that z.
    The threshold serves the train-val report only; t_star is stage 05's."""
    if len(X) != len(rows.y):
        raise ValueError(f"the layer has {len(X)} rows, train has {len(rows.y)}")
    probe = _fit(X, rows.y, C, cfg)
    if not probe.converged:
        raise ConvergenceError(f"the refit did not converge within {cfg['solver']['max_iter']} iterations")
    z = probe.logit(X)
    return probe, z, fit_single_threshold(z, rows.y, item_costs(rows.groups, weights))


def save_candidate(directory: Path, record: dict, arrays: dict) -> Path:
    """cv/<candidate>.npz: fold w, b, mean, std, z on every train row, and iterations."""
    path = Path(directory) / f"{record['candidate']}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def _cv_auroc(X, y, groups, C: float, n_folds: int, class_weight: str) -> dict:
    groups = np.asarray(groups)
    y = np.asarray(y)
    n_groups = len(np.unique(groups))
    folds = min(int(n_folds), n_groups)
    if folds < 2:
        raise ValueError("need at least two groups for grouped cross-validation")
    splitter = GroupKFold(n_splits=folds)
    scores = []
    for train_index, val_index in splitter.split(np.zeros(len(y)), y, groups):
        probe = fit_probe(X[train_index], y[train_index], C, class_weight=class_weight)
        scores.append(_auroc(probe.logit(X[val_index]), y[val_index]))
    values = np.asarray(scores, dtype=np.float64)
    mean = float(np.nanmean(values))
    std = float(np.nanstd(values, ddof=1)) if np.sum(~np.isnan(values)) > 1 else 0.0
    se = std / np.sqrt(np.sum(~np.isnan(values)))
    return {"mean": mean, "std": std, "se": float(se), "folds": [None if np.isnan(v) else float(v) for v in values]}


def save_probe(probe: Probe, directory) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "weights.npz", w=probe.w, b=np.asarray(probe.b))
    np.savez(directory / "scaler.npz", mean=probe.mean, std=probe.std)


def load_probe(directory) -> Probe:
    directory = Path(directory)
    weights = np.load(directory / "weights.npz")
    scaler = np.load(directory / "scaler.npz")
    return Probe(w=weights["w"], b=float(weights["b"]), mean=scaler["mean"], std=scaler["std"])
