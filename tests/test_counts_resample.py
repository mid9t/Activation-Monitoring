"""Step 06 T6: resampling (D1, D3, I-06). Synthetic arrays only."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from amon.cascade.counts_resample import mixed_plan, multiplicities, plan, resample_totals, weighted_auroc
from amon.stats.bootstrap import paired_bootstrap

ROOT = Path(__file__).resolve().parents[1]


def _a_like(templates=5, per_template=4, a2=7):
    """A1 rows on templates, then A2 rows on their own."""
    split = np.array(["heldout_A1"] * (templates * per_template) + ["heldout_A2"] * a2)
    template = np.array([f"t{i % templates}" for i in range(templates * per_template)] + [""] * a2)
    item = np.array([f"i{i}" for i in range(len(split))])
    return split, template, item


def test_a_draws_templates_and_a2_items_separately():
    split, template, item = _a_like()
    n = len(split)
    clusters = np.where(split == "heldout_A1", template, item)
    p = mixed_plan(n, split, {"heldout_A1": template, "heldout_A2": None})
    a1 = split == "heldout_A1"
    rng = np.random.default_rng(1)
    for _ in range(50):
        w = p.draw(rng)
        assert w[a1].sum() == a1.sum() and w[~a1].sum() == (~a1).sum()
        # A1 rows of one template always share a multiplicity: whole templates are drawn.
        for name in np.unique(template[a1]):
            assert len(set(w[a1 & (template == name)].tolist())) == 1
    # The same draws as paired_bootstrap with the split as strata and each A2 row its own cluster.
    expected = paired_bootstrap(lambda idx: np.bincount(idx, minlength=n), n, 30, 1, clusters=clusters, strata=split)
    got = np.array(list(multiplicities(p, 30, 1)))
    assert np.array_equal(expected, got)


def test_every_resample_of_a_keeps_its_size():
    split, template, item = _a_like(templates=10, per_template=20, a2=13)
    request = np.array([f"r{i // 10}" for i in range(200)] + [""] * 13)
    for clusters in (template, request):
        p = mixed_plan(len(split), split, {"heldout_A1": clusters, "heldout_A2": None})
        sizes = resample_totals(p, np.ones((len(split), 1), dtype=np.int64), 200, 1)[:, 0]
        assert (sizes == len(split)).all()


def test_statistics_share_one_resample():
    rng = np.random.default_rng(5)
    n = 300
    groups = np.where(np.arange(n) < 180, "misses", "hard_negatives")
    probe_wrong = rng.integers(0, 2, n)
    llm_wrong = rng.integers(0, 2, n)
    columns = np.column_stack([probe_wrong, llm_wrong]).astype(np.int64)
    totals = resample_totals(plan(n, strata=groups), columns, 100, 1)
    separate = [resample_totals(plan(n, strata=groups), columns[:, [j]], 100, 1)[:, 0] for j in range(2)]
    assert np.array_equal(totals[:, 0], separate[0]) and np.array_equal(totals[:, 1], separate[1])
    difference = totals[:, 0] - totals[:, 1]
    expected = paired_bootstrap(lambda idx: int(probe_wrong[idx].sum() - llm_wrong[idx].sum()), n, 100, 1, strata=groups)
    assert np.array_equal(difference, expected)


@pytest.mark.parametrize("scheme", ["items", "clusters", "strata_and_clusters"])
def test_fast_draws_equal_paired_bootstrap(scheme):
    rng = np.random.default_rng(3)
    n = 257
    values = rng.integers(0, 5, size=(n, 3)).astype(np.int64)
    strata = rng.choice(np.array(["ordinary", "misses", "hard_negatives"]), size=n) if scheme != "clusters" else None
    clusters = rng.choice(np.array([f"u{k}" for k in range(31)]), size=n) if scheme != "items" else None
    expected = paired_bootstrap(lambda idx: values[idx].sum(axis=0), n, 200, 1, clusters=clusters, strata=strata)
    got = resample_totals(plan(n, strata=strata, clusters=clusters), values, 200, 1)
    assert np.array_equal(expected, got)


def test_varying_clusters_use_rates():
    """User clusters vary in size, so a resample's N varies; the rate is the resampled errors over the resampled N,
    and a weighted error recounts each group's size inside the resample."""
    sizes = [1, 1, 2, 3, 9]
    users = np.repeat([f"u{k}" for k in range(len(sizes))], sizes)
    n = len(users)
    errors = np.array([1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.int64)[:n]
    totals = resample_totals(plan(n, clusters=users), np.column_stack([np.ones(n, dtype=np.int64), errors]), 300, 1)
    assert len(set(totals[:, 0].tolist())) > 1
    rates = totals[:, 1] / totals[:, 0]
    expected = paired_bootstrap(lambda idx: errors[idx].sum() / len(idx), n, 300, 1, clusters=users)
    assert np.allclose(rates, expected, rtol=0, atol=0)
    # A weighted error with two groups, sizes recounted inside each resample.
    groups = np.where(np.arange(n) % 2 == 0, "misses", "hard_negatives")
    weights = {"misses": 5, "hard_negatives": 2}
    columns = np.column_stack([groups == "misses", groups == "hard_negatives", errors * (groups == "misses"),
                               errors * (groups == "hard_negatives")]).astype(np.int64)
    t = resample_totals(plan(n, strata=groups, clusters=users), columns, 100, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ours = np.nan_to_num(5 * t[:, 2] / t[:, 0]) + np.nan_to_num(2 * t[:, 3] / t[:, 1])

    def weighted(idx):
        g, e = groups[idx], errors[idx]
        out = 0.0
        for name, w in weights.items():
            mask = g == name
            out += w * e[mask].sum() / mask.sum() if mask.sum() else 0.0
        return out

    assert np.allclose(ours, paired_bootstrap(weighted, n, 100, 1, clusters=users, strata=groups), rtol=0, atol=1e-15)


def test_step06_uses_seed_1_only():
    """No step 06 code adds to a seed or names a bootstrap seed other than the config's."""
    code = [*(ROOT / "src" / "amon" / "cascade").glob("counts_*.py"), *(ROOT / "scripts").glob("06*.py"),
            ROOT / "src" / "amon" / "cascade" / "deferral.py", ROOT / "src" / "amon" / "gate.py", ROOT / "src" / "amon" / "categories.py"]
    offset = re.compile(r"seed\s*[+-]\s*\d|seed\s*=\s*(?!1\b|seed\b|int\(|cfg|config|B\b)\w+|default_rng\(\s*(?!seed\b)[^)\s]")
    hits = []
    for path in code:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if offset.search(line) and "20261026" not in line:
                hits.append(f"{path.name}:{number}: {line.strip()}")
    assert hits == []


def test_zero_r_resamples_are_counted():
    from amon.cascade.counts_compute import ratio_samples

    f = np.array([0, 1, 0, 2, 0])
    r = np.array([0, 2, 0, 4, 1])
    values, zeros = ratio_samples(f, r)
    assert values.tolist() == [0.0, 0.5, 0.0, 0.5, 0.0] and zeros == 2


def test_weighted_auroc_matches_sklearn_on_the_expanded_sample():
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(9)
    n = 120
    scores = np.round(rng.normal(size=n), 1)   # ties on purpose
    y = rng.integers(0, 2, n)
    groups = np.where(y == 1, "misses", "ordinary")
    order = np.argsort(scores, kind="mergesort")
    assert weighted_auroc(scores, y, np.ones(n, dtype=np.int64), order) == pytest.approx(roc_auc_score(y, scores), abs=1e-15)
    p = plan(n, strata=groups)
    for weights, idx in zip(multiplicities(p, 20, 1), paired_bootstrap(lambda idx: idx, n, 20, 1, strata=groups)):
        assert weighted_auroc(scores, y, weights, order) == pytest.approx(roc_auc_score(y[idx], scores[idx]), abs=1e-12)
