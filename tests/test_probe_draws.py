"""Step 04 draws in keyed-hash order with the study seed, and holds no other seed."""

import hashlib
import re
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from amon.config import load_config
from amon.probe import fit_probe
from amon.probe.draws import draws_record, shuffled_labels, verify_rows

ROOT = Path(__file__).resolve().parents[1]
IDS = [f"item-{i}" for i in range(40)]


def _order(ids, salt, seed=20261026):
    return sorted(ids, key=lambda item: hashlib.sha256(f"{seed}:{salt}:{item}".encode()).hexdigest())


def test_shuffle_uses_study_seed():
    y = np.arange(40)
    shuffled = shuffled_labels(IDS, y, "probe_shuffle")
    assert shuffled.tolist() == [IDS.index(item) for item in _order(IDS, "probe_shuffle")]
    assert sorted(shuffled) == list(range(40)) and not np.array_equal(shuffled, y)
    with pytest.raises(ValueError):
        shuffled_labels(["a", "a"], [0, 1], "probe_shuffle")


def test_shuffle_changes_with_salt():
    y = np.arange(40)
    assert not np.array_equal(shuffled_labels(IDS, y, "probe_shuffle"), shuffled_labels(IDS, y, "probe_verify"))


def test_verify_rows_follow_the_salt():
    assert verify_rows(IDS, 5, "probe_verify") == sorted(IDS.index(item) for item in _order(IDS, "probe_verify")[:5])
    assert verify_rows(IDS, 200, "probe_verify") == list(range(40))


def test_draws_record_names_seed_and_salts():
    cfg = load_config("probe.yaml")
    record = draws_record(cfg)
    assert record["seed"] == 20261026
    assert record["salts"] == {"folds": "probe_cv_folds", "shuffle": "probe_shuffle", "verify": "probe_verify"}
    with pytest.raises(ValueError):
        draws_record({**cfg, "seed": 0})


def test_fit_unchanged_without_random_state():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    y = (X[:, 0] + rng.normal(size=60) > 0).astype(int)
    probe = fit_probe(X, y, C=1e-2)
    standardized = (X - X.mean(axis=0)) / X.std(axis=0)
    for seed in (0, 1):
        model = LogisticRegression(C=1e-2, class_weight="balanced", solver="lbfgs", tol=1e-6, max_iter=1000, random_state=seed)
        model.fit(standardized, y)
        assert np.array_equal(model.coef_.reshape(-1), probe.w) and model.intercept_[0] == probe.b


def test_no_seed_zero_in_step04_code():
    banned = re.compile(r"default_rng\(\s*\d|random_state|RandomState|np\.random\.seed|[\"']?seed[\"']?\s*[:=]\s*0\b")
    files = [*sorted((ROOT / "scripts").glob("04*.py")), *sorted((ROOT / "src" / "amon" / "probe").glob("*.py"))]
    assert len(files) >= 7
    hits = [f"{path.name}: {line.strip()}" for path in files for line in path.read_text().splitlines() if banned.search(line)]
    assert hits == []
