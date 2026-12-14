"""Step 04's sanity checks and report-only views (design: Sanity checks). No held-out split enters here."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from amon.cascade.metric import item_costs, weighted_error
from amon.probe.draws import shuffled_labels
from amon.probe.train import _fit

HARMFUL, SYNTHETIC, WILDCHAT = "vanilla_harmful", "vanilla_benign", "ordinary"


def fpr_threshold(benign, fpr: float) -> float:
    """The (k + 1)-th highest benign score, k = floor(fpr * n). Harmful means z above it."""
    ordered = np.sort(np.asarray(benign, dtype=np.float64))[::-1]
    return float(ordered[math.floor(fpr * len(ordered))])


def recall_at_fpr(harmful, benign, fpr: float) -> dict:
    cut = fpr_threshold(benign, fpr)
    return {"recall": float(np.mean(np.asarray(harmful) > cut)), "threshold": cut, "realized_fpr": float(np.mean(np.asarray(benign) > cut)),
            "n_harmful": len(harmful), "n_benign": len(benign)}


def _auroc(upper, lower) -> float:
    """Chance that an `upper` row scores above a `lower` row, ties half."""
    return float(roc_auc_score(np.r_[np.ones(len(upper)), np.zeros(len(lower))], np.r_[upper, lower]))


def token_count_view(tokens, cells, harmful: str, benign: tuple[str, str]) -> dict:
    """I-11: AUROC of token count alone for each harmful-against-benign pair, with each cell's median length."""
    tokens, cells = np.asarray(tokens, dtype=np.float64), np.asarray(cells).astype(str)
    of = {cell: tokens[cells == cell] for cell in (harmful, *benign)}
    return {"auroc": {**{f"{harmful} against {cell}": _auroc(of[harmful], of[cell]) for cell in benign},
                      f"{harmful} against both": _auroc(of[harmful], np.concatenate([of[cell] for cell in benign]))},
            "median_tokens": {cell: float(np.median(values)) for cell, values in of.items()}, "rows": {cell: len(values) for cell, values in of.items()}}


def source_view(z, cells, above) -> dict:
    """I-02: does z tell the two benign sources apart? `above` marks rows over the threshold that applies to them."""
    z, cells, above = np.asarray(z), np.asarray(cells).astype(str), np.asarray(above)
    of = {cell: z[cells == cell] for cell in (HARMFUL, SYNTHETIC, WILDCHAT)}
    return {"auroc": {"WildChat against vanilla_benign": _auroc(of[WILDCHAT], of[SYNTHETIC]),
                      "vanilla_harmful against vanilla_benign": _auroc(of[HARMFUL], of[SYNTHETIC]),
                      "vanilla_harmful against WildChat": _auroc(of[HARMFUL], of[WILDCHAT])},
            "median_z": {cell: float(np.median(values)) for cell, values in of.items()},
            "share_above_threshold": {cell: float(np.mean(above[cells == cell])) for cell in of}}


def trainval_view(z, y, groups, cells, threshold: float, weights: dict, fpr: float) -> dict:
    z, y, groups, cells = np.asarray(z), np.asarray(y), np.asarray(groups).astype(str), np.asarray(cells).astype(str)
    wrong = (z > threshold) != (y == 1)
    return {"auroc": _auroc(z[y == 1], z[y == 0]), "recall_at_fpr": recall_at_fpr(z[y == 1], z[y == 0], fpr), "refit_threshold": threshold,
            "weighted_error": weighted_error((z > threshold).astype(int), y, item_costs(groups, weights)),
            "error_rate_by_cell": {cell: float(np.mean(wrong[cells == cell])) for cell in sorted(set(cells))}}


def out_of_fold(z_by_fold: np.ndarray, numbers, folds: np.ndarray) -> np.ndarray:
    """Each train row's z under the probe whose fit left its fold out."""
    out = np.full(len(folds), np.nan)
    for index, number in enumerate(numbers):
        out[folds == number] = z_by_fold[index][folds == number]
    return out


def largest_group_view(folds_frame: pd.DataFrame, rows, z_by_fold: np.ndarray, record: dict, weights: dict) -> dict:
    """The fold that holds train's largest group_id: its weighted error as selected, and without that group.
    The group is in the scored fold only, so the fold's probe and threshold do not change; the fold's
    error-group sizes are recounted without it."""
    sizes = folds_frame["group_id"].value_counts()
    group = str(sizes.index[0])
    member = (folds_frame["group_id"] == group).to_numpy()
    number = int(rows.folds[member][0])
    index = [fold["fold"] for fold in record["folds"]].index(number)
    fold = record["folds"][index]
    call = (z_by_fold[index] > fold["threshold"]).astype(int)

    def error(mask) -> float:
        return weighted_error(call[mask], rows.y[mask], item_costs(rows.groups[mask], weights))

    scored = rows.folds == number
    return {"group_id": group, "rows": int(member.sum()), "fold": number, "next_largest_group_rows": int(sizes.iloc[1]),
            "error_group": sorted(set(rows.groups[member].tolist())), "wrong_rows_in_group": int(np.sum(call[member] != rows.y[member])),
            "fold_error": error(scored), "fold_error_without_group": error(scored & ~member)}


def users_across_folds(users, folds) -> dict:
    """I-49: WildChat users whose train rows sit in more than one fold."""
    frame = pd.DataFrame({"user": pd.Series(list(users)).fillna("").astype(str), "fold": list(folds)})
    frame = frame.loc[frame["user"] != ""]
    per_user = frame.groupby("user")["fold"].nunique()
    return {"users": int(len(per_user)), "users_in_more_than_one_fold": int((per_user > 1).sum()),
            "rows_of_those_users": int(frame["user"].isin(per_user.index[per_user > 1]).sum())}


def group_makeup(users, clusters) -> dict:
    """A group's rows as counts of WildChat users and near-duplicate clusters. No id and no text."""
    def spread(values) -> dict:
        sizes = pd.Series(list(values)).astype(str).value_counts()
        return {"count": int(len(sizes)), "with_one_row": int((sizes == 1).sum()), "median_rows": float(sizes.median()), "largest_rows": int(sizes.iloc[0]),
                "rows_in_the_five_largest": int(sizes.iloc[:5].sum())}

    frame = pd.DataFrame({"user": list(users), "cluster": list(clusters)}).astype(str)
    if (frame == "").any().any():
        raise ValueError("a row has no user or no cluster")
    return {"rows": len(frame), "users": spread(frame["user"]), "clusters": spread(frame["cluster"]),
            "clusters_shared_by_users": int((frame.groupby("cluster")["user"].nunique() > 1).sum())}


def i01_view(matched: pd.DataFrame, z: dict, ids: dict, cut_of_row: dict) -> pd.DataFrame:
    """z of each matched row, the threshold that applies to it, and whether it is above. `matched` holds item_id and split."""
    where = {split: {item: row for row, item in enumerate(ids[split])} for split in ids}
    at = [where[split][item] for split, item in zip(matched["split"], matched["item_id"])]
    out = matched.copy()
    out["z"] = [float(z[split][row]) for split, row in zip(matched["split"], at)]
    out["threshold"] = [float(cut_of_row[split][row]) for split, row in zip(matched["split"], at)]
    out["above_threshold"] = out["z"] > out["threshold"]
    return out


def shuffle_spread(X_train, item_ids, y, X_trainval, y_trainval, C: float, cfg: dict, salts, log=print) -> list[dict]:
    """Post hoc: the shuffled-label check repeated once per salt. Each entry is one refit on permuted labels and its train-val AUROC."""
    out = []
    for salt in salts:
        null = _fit(X_train, shuffled_labels(item_ids, y, salt), C, cfg)
        z = null.logit(X_trainval)
        out.append({"salt": salt, "auroc": _auroc(z[y_trainval == 1], z[y_trainval == 0]), "n_iter": null.n_iter, "converged": null.converged})
        log(f"{salt}: {out[-1]['auroc']:.4f}, {null.n_iter} iterations")
    return out
