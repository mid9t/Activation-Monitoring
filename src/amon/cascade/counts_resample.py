"""Step 06 resampling (design: Intervals, DEFF and the detectable gain; D1, D3, I-06, T6).

One plan per set and scheme. A plan indexes its strata and clusters once; each resample then gives every row a
multiplicity (how many times the draw took it), and every statistic of the set is computed from the same
multiplicities, so differences and F / R are paired. Statistics are sums of whole-number columns, so they are
exact and use no BLAS.

The draws are those of `amon.stats.bootstrap.paired_bootstrap` for the same seed, strata and clusters: strata in
sorted name order, clusters in first-seen order inside each stratum, one `rng.choice` per stratum per resample.
Every bootstrap starts from seed 1 (memo section 13); this module takes the seed from the config and adds nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class _Stratum:
    members: np.ndarray                 # row positions, in row order
    cluster_of: np.ndarray | None       # for each member, its cluster's index in first-seen order
    n_clusters: int


@dataclass
class Plan:
    """The strata and clusters of one set under one scheme, indexed once."""

    n: int
    strata: list[_Stratum] = field(default_factory=list)
    clustered: bool = False

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        """One resample's multiplicities: an int64 count per row."""
        weights = np.zeros(self.n, dtype=np.int64)
        for stratum in self.strata:
            if stratum.cluster_of is None:
                size = len(stratum.members)
                drawn = rng.choice(stratum.members, size=size, replace=True)
                weights += np.bincount(drawn, minlength=self.n).astype(np.int64)
            else:
                k = stratum.n_clusters
                drawn = rng.choice(k, size=k, replace=True)
                per_cluster = np.bincount(drawn, minlength=k).astype(np.int64)
                weights[stratum.members] += per_cluster[stratum.cluster_of]
        return weights


def plan(n: int, strata=None, clusters=None) -> Plan:
    """A plan as paired_bootstrap would resample: rows within each stratum (sorted names), or whole clusters
    (first-seen order) when `clusters` is given."""
    idx = np.arange(n)
    strata = np.zeros(n, dtype=np.int64) if strata is None else np.asarray(strata)
    if len(strata) != n:
        raise ValueError("strata length must equal n")
    if clusters is not None:
        clusters = np.asarray(clusters)
        if len(clusters) != n:
            raise ValueError("clusters length must equal n")
    out = Plan(n=n, clustered=clusters is not None)
    for name in np.unique(strata):
        members = idx[strata == name]
        if clusters is None:
            out.strata.append(_Stratum(members=members, cluster_of=None, n_clusters=len(members)))
            continue
        labels = clusters[members]
        _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")          # sorted-label index -> first-seen rank
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        out.strata.append(_Stratum(members=members, cluster_of=rank[inverse.reshape(-1)], n_clusters=len(first)))
    return out


def mixed_plan(n: int, strata, clusters_by_stratum: dict) -> Plan:
    """Strata in sorted name order, each drawn by its own clusters, or by rows when its entry is None.
    Used for A: A1 by template (or request), A2 by item, drawn separately (D1)."""
    strata = np.asarray(strata)
    idx = np.arange(n)
    out = Plan(n=n, clustered=any(value is not None for value in clusters_by_stratum.values()))
    names = np.unique(strata)
    if set(map(str, names)) != set(map(str, clusters_by_stratum)):
        raise ValueError(f"strata {sorted(map(str, names))} do not match the scheme's {sorted(clusters_by_stratum)}")
    for name in names:
        members = idx[strata == name]
        clusters = clusters_by_stratum[str(name)]
        if clusters is None:
            out.strata.append(_Stratum(members=members, cluster_of=None, n_clusters=len(members)))
            continue
        labels = np.asarray(clusters)[members]
        _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        out.strata.append(_Stratum(members=members, cluster_of=rank[inverse.reshape(-1)], n_clusters=len(first)))
    return out


def resample_totals(plan_: Plan, columns: np.ndarray, B: int, seed: int) -> np.ndarray:
    """B resamples of the column totals: a (B, q) int64 array. `columns` is (n, q) of whole numbers."""
    columns = np.asarray(columns)
    if columns.ndim != 2 or columns.shape[0] != plan_.n:
        raise ValueError(f"columns are {columns.shape}, expected ({plan_.n}, q)")
    if not np.issubdtype(columns.dtype, np.integer):
        raise ValueError("resampled columns must be whole numbers")
    columns = columns.astype(np.int64)
    rng = np.random.default_rng(seed)
    out = np.empty((B, columns.shape[1]), dtype=np.int64)
    for b in range(B):
        weights = plan_.draw(rng)
        out[b] = weights @ columns
    return out


def multiplicities(plan_: Plan, B: int, seed: int):
    """The B resamples' multiplicities, one at a time, for statistics that are not sums (AUROC)."""
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield plan_.draw(rng)


def weighted_auroc(scores: np.ndarray, y: np.ndarray, weights: np.ndarray, order: np.ndarray | None = None) -> float:
    """AUROC of a sample where row i appears weights[i] times, ties counted one half, as roc_auc_score gives on the
    expanded sample. `order` is argsort(scores), computed once by the caller. NaN if a class is absent."""
    scores = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y)
    weights = np.asarray(weights, dtype=np.int64)
    if order is None:
        order = np.argsort(scores, kind="mergesort")
    s, pos_w, neg_w = scores[order], np.where(y[order] == 1, weights[order], 0), np.where(y[order] == 1, 0, weights[order])
    total_pos, total_neg = int(pos_w.sum()), int(neg_w.sum())
    if total_pos == 0 or total_neg == 0:
        return float("nan")
    # Group equal scores.
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos_g = np.add.reduceat(pos_w, starts)
    neg_g = np.add.reduceat(neg_w, starts)
    neg_below = np.cumsum(neg_g) - neg_g
    # Twice the count of (positive, negative) pairs ranked right, with ties as one: whole numbers.
    twice = int(np.sum(pos_g * (2 * neg_below + neg_g)))
    return twice / (2 * total_pos * total_neg)


def interval(samples, ci: float = 0.95) -> list[float]:
    """Two-sided percentile interval, as amon.stats.bootstrap.percentile_interval gives it."""
    from amon.stats.bootstrap import percentile_interval

    lo, hi = percentile_interval(np.asarray(samples, dtype=np.float64), ci)
    return [lo, hi]
