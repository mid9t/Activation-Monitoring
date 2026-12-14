"""The probe fit, the fold assignment and the selection rule (I-64), on synthetic rows."""

import copy

import numpy as np
import pandas as pd
import pytest

from amon.cache.draws import keyed_order
from amon.cascade import fit_single_threshold, item_costs
from amon.config import load_config
from amon.probe import build_folds, fit_probe, refit, select_probe, train, train_rows
from amon.probe.train import ConvergenceError, choose_C, choose_layer, cv_candidate, one_se_set, save_candidate

WEIGHTS = load_config("gate1.yaml")["weights"]
GROUPS = ("misses", "hard_negatives", "ordinary")


def config(layers=(8, 12), Cs=(1e-3, 1e-2), folds=5, **solver) -> dict:
    cfg = copy.deepcopy(load_config("probe.yaml"))
    cfg.update(layers=list(layers), Cs=list(Cs), cv_folds=folds)
    cfg["solver"].update(solver)
    return cfg


def make_rows(per_group=100, folds=5):
    """`per_group` rows of each error group, interleaved; two of every seven rows share a group_id."""
    n = 3 * per_group
    table = pd.DataFrame({
        "item_id": [f"i{i:04d}" for i in range(n)],
        "group": [GROUPS[i % 3] for i in range(n)],
        "group_id": [f"g{i - 1 if i % 7 == 6 else i:04d}" for i in range(n)],
    })
    table["label"] = (table["group"] == "misses").astype(int)
    assignment = build_folds(table["item_id"], table["group_id"], folds, "probe_cv_folds")
    return table, assignment, train_rows(table, assignment, table["item_id"].tolist(), WEIGHTS)


def layer(rows, harmful, hard, ordinary, seed, noise=3):
    """Column 0 is each error group's (mean, sd); the rest is noise."""
    rng = np.random.default_rng(seed)
    centre = {"misses": harmful, "hard_negatives": hard, "ordinary": ordinary}
    signal = np.array([rng.normal(*centre[group]) for group in rows.groups])
    return np.column_stack([signal, rng.normal(size=(len(signal), noise))])


def two_layers(rows):
    """Layer 8 ranks better, but 5% of its ordinary rows score above every harmful row; layer 12 overlaps
    harmful and hard negatives more."""
    high_auroc = layer(rows, (6, 0.5), (-6, 0.5), (-6, 0.5), seed=1)
    ordinary = np.flatnonzero(rows.groups == "ordinary")
    high_auroc[ordinary[::20], 0] = 14.0
    low_error = layer(rows, (1.2, 1.0), (-0.3, 1.0), (-7, 0.5), seed=2)
    return [high_auroc, low_error]


def record(layer, mean, se=0.1, C=1e-3):
    return {"layer": layer, "C": C, "mean": mean, "se": se}


def test_fit_is_deterministic_and_oriented():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 6))
    y = (X[:, 0] > 0).astype(int)
    first = fit_probe(X, y, C=1e-2)
    second = fit_probe(X, y, C=1e-2)
    assert np.array_equal(first.w, second.w)
    assert first.b == second.b
    logits = first.logit(X)
    assert logits[y == 1].mean() > logits[y == 0].mean()


def test_logit_is_the_same_bits_in_any_batch():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(301, 513)).astype(np.float16)
    probe = fit_probe(X, (X[:, 0] > 0).astype(int), C=1e-2)
    whole = probe.logit(X)
    for size in (1, 3, 7, 200):
        parts = [probe.logit(X[i : i + size]) for i in range(0, len(X), size)]
        assert np.array_equal(whole, np.concatenate(parts))
    assert np.allclose(whole, (X.astype(np.float64) - probe.mean) / probe.std @ probe.w + probe.b)


def test_fold_thresholds_and_stored_logits_share_the_row_wise_z(monkeypatch):
    """The z each fold's threshold is fit on is Probe.logit's, the same bits as scoring one row at a time."""
    import amon.probe.train as train

    rng = np.random.default_rng(12)
    groups = np.repeat(["misses", "hard_negatives", "ordinary"], 60)
    X = rng.normal(size=(180, 40)).astype(np.float16)
    X[groups == "misses", 0] += 2
    rows = train.TrainRows(tuple(map(str, range(180))), (groups == "misses").astype(np.int64), groups, np.tile([1, 2, 3, 4, 5], 36))
    cfg = {"class_weight": "balanced", "solver": {"tol": 1e-6, "max_iter": 1000}}
    weights = {"misses": 5, "hard_negatives": 2, "ordinary": 50}
    seen, real = [], train.fit_single_threshold
    monkeypatch.setattr(train, "fit_single_threshold", lambda z, y, c: (seen.append(z.copy()), real(z, y, c))[1])
    _, arrays = train.cv_candidate(X, rows, 8, 1e-2, cfg, weights)
    probe, z, _ = train.refit(X, rows, 1e-2, cfg, weights)
    for k in range(5):
        fold = train.Probe(arrays["w"][k], float(arrays["b"][k]), arrays["mean"][k], arrays["std"][k])
        alone = np.array([fold.logit(X[i : i + 1])[0] for i in range(180)])
        assert np.array_equal(alone, arrays["z"][k]) and np.array_equal(alone[rows.folds != k + 1], seen[k])
    assert np.array_equal(z, seen[5]) and np.array_equal(z, [probe.logit(X[i : i + 1])[0] for i in range(180)])


def test_select_by_weighted_error_not_auroc():
    _, _, rows = make_rows()
    chosen = select_probe(two_layers(rows), rows, config(), WEIGHTS)
    eight, twelve = chosen["layer_stage"]["candidates"]
    assert eight["auroc_mean"] > twelve["auroc_mean"]
    assert eight["mean"] > twelve["mean"]
    assert chosen["layer"] == 12


def test_group_sizes_counted_within_scored_fold():
    _, _, rows = make_rows()
    result, arrays = cv_candidate(two_layers(rows)[1], rows, 12, 1e-3, config(), WEIGHTS)
    for index, fold in enumerate(result["folds"]):
        scored = rows.folds == fold["fold"]
        wrong = (arrays["z"][index] > fold["threshold"]) != (rows.y == 1)
        want = sum(WEIGHTS[g] * np.sum(wrong & scored & (rows.groups == g)) / np.sum(scored & (rows.groups == g)) for g in GROUPS)
        assert fold["error"] == pytest.approx(want, abs=1e-12)
        assert fold["scored_rows"] == {g: int(np.sum(scored & (rows.groups == g))) for g in GROUPS}
        assert fold["fit_rows"] == {g: int(np.sum(~scored & (rows.groups == g))) for g in GROUPS}


def test_threshold_fit_on_training_folds_only():
    _, _, rows = make_rows()
    X = two_layers(rows)[1]
    before, arrays = cv_candidate(X, rows, 12, 1e-3, config(), WEIGHTS)
    fit = rows.folds != 3
    costs = item_costs(rows.groups[fit], WEIGHTS)
    assert before["folds"][2]["threshold"] == fit_single_threshold(arrays["z"][2][fit], rows.y[fit], costs)
    changed = X.copy()
    changed[~fit] = changed[~fit][::-1] * 5
    after, _ = cv_candidate(changed, rows, 12, 1e-3, config(), WEIGHTS)
    assert after["folds"][2]["threshold"] == before["folds"][2]["threshold"]
    assert after["folds"][2]["error"] != before["folds"][2]["error"]


def test_one_se_prefers_layer16():
    _, _, rows = make_rows()
    close = layer(rows, (1.2, 1.0), (-0.3, 1.0), (-7, 0.5), seed=2)
    # Layer 16 is layer 8 with a few hard negatives made harder: worse on average, within one SE.
    sixteen = close.copy()
    hard = np.flatnonzero(rows.groups == "hard_negatives")
    sixteen[hard[:2], 0] += 3.0
    chosen = select_probe([close, sixteen], rows, config(layers=(8, 16)), WEIGHTS)
    stage = chosen["layer_stage"]
    assert stage["candidates"][1]["mean"] > stage["candidates"][0]["mean"]
    assert stage["best"] == 8 and stage["one_se_set"] == [8, 16]
    assert chosen["layer"] == 16
    assert chosen["C"] in {1e-3, 1e-2}


def test_layer_outside_one_se_by_d2():
    _, ceiling, candidates = one_se_set([record(8, 1.05), record(12, 1.0), record(16, 1.2), record(20, 1.0)])
    assert ceiling == 1.1
    assert [r["layer"] for r in candidates] == [8, 12, 20]
    assert choose_layer(candidates, 16) == 12
    _, _, candidates = one_se_set([record(8, 1.05), record(12, 1.0), record(16, 1.1)])
    assert choose_layer(candidates, 16) == 16


def test_c_stage_takes_smallest_c_within_one_se():
    grid = [record(16, 1.3, C=1e-4), record(16, 1.08, C=3e-4), record(16, 1.0, C=1e-3), record(16, 1.02, C=3e-3)]
    _, _, candidates = one_se_set(grid)
    assert choose_C(candidates) == 3e-4


def test_se_is_std_ddof1_over_sqrt5():
    _, _, rows = make_rows()
    result, _ = cv_candidate(two_layers(rows)[1], rows, 12, 1e-3, config(), WEIGHTS)
    errors = [fold["error"] for fold in result["folds"]]
    mean = sum(errors) / 5
    assert len(errors) == 5 and result["mean"] == pytest.approx(mean)
    assert result["se"] == pytest.approx((sum((e - mean) ** 2 for e in errors) / 4) ** 0.5 / 5**0.5)


def test_folds_keep_groups_whole():
    table, assignment, _ = make_rows()
    assert assignment.groupby("group_id")["fold"].nunique().max() == 1
    assert assignment["item_id"].tolist() == table["item_id"].tolist()
    sizes = assignment["fold"].value_counts()
    assert sorted(sizes.index) == [1, 2, 3, 4, 5]
    assert sizes.max() - sizes.min() <= 2


def test_fold_assignment_deterministic_and_salted():
    groups = ["big"] * 3 + ["a", "b", "c", "d"]
    ids = list(range(len(groups)))
    first = build_folds(ids, groups, 2, "probe_cv_folds").set_index("group_id")["fold"]
    # The largest group takes fold 1; singles then fill fold 2 up to 3 rows, and the tie at 3 goes to fold 1.
    order = keyed_order(["a", "b", "c", "d"], "probe_cv_folds")
    assert first["big"].iloc[0] == 1
    assert [first[g] for g in order] == [2, 2, 2, 1]
    shuffled = [5, 0, 3, 6, 1, 4, 2]
    again = build_folds([ids[i] for i in shuffled], [groups[i] for i in shuffled], 2, "probe_cv_folds")
    assert dict(zip(again["group_id"], again["fold"])) == {g: int(np.max(first[g])) for g in set(groups)}
    many = [f"g{i}" for i in range(50)]
    assert not np.array_equal(build_folds(many, many, 5, "probe_cv_folds")["fold"], build_folds(many, many, 5, "another")["fold"])


def test_c_stage_reuse_equals_refit(monkeypatch):
    _, _, rows = make_rows()
    X = two_layers(rows)
    fits = []
    real = train.fit_probe
    monkeypatch.setattr(train, "fit_probe", lambda *a, **k: fits.append(a[2]) or real(*a, **k))
    kept = {}
    chosen = select_probe(X, rows, config(), WEIGHTS, on_candidate=lambda r, a: kept.setdefault(r["candidate"], []).append((r, a)))
    assert fits.count(1e-3) == 10 and fits.count(1e-2) == 5
    assert {name: len(v) for name, v in kept.items()} == {"L08_C1e-03": 1, "L12_C1e-03": 1, "L12_C1e-02": 1}
    reused = chosen["C_stage"]["candidates"][0]
    again, arrays = cv_candidate(X[1], rows, 12, 1e-3, config(), WEIGHTS)
    assert again == reused
    assert all(np.array_equal(arrays[key], kept["L12_C1e-03"][0][1][key]) for key in arrays)


def test_refit_uses_all_train_rows():
    _, _, rows = make_rows()
    X = two_layers(rows)[1]
    probe, z, cut = refit(X, rows, 1e-3, config(), WEIGHTS)
    direct = fit_probe(X, rows.y, 1e-3)
    assert np.array_equal(probe.w, direct.w) and probe.b == direct.b
    assert np.array_equal(probe.mean, X.mean(axis=0))
    assert np.array_equal(z, direct.logit(X))
    assert cut == fit_single_threshold(z, rows.y, item_costs(rows.groups, WEIGHTS))
    with pytest.raises(ValueError, match="rows"):
        refit(X[:-1], rows, 1e-3, config(), WEIGHTS)


def test_refuses_rows_outside_train_ids():
    table, assignment, _ = make_rows(per_group=20)
    ids = table["item_id"].tolist()
    with pytest.raises(ValueError, match="1 rows are outside train.ids, first i0059"):
        train_rows(table, assignment, ids[:-1], WEIGHTS)
    with pytest.raises(ValueError, match="in its order"):
        train_rows(table, assignment, ids[::-1], WEIGHTS)
    with pytest.raises(ValueError, match="fold file"):
        train_rows(table, assignment.iloc[::-1], ids, WEIGHTS)
    with pytest.raises(ValueError, match="fold 5 does not hold every error group"):
        one_group = assignment.assign(fold=np.where(table["group"] == "ordinary", 1 + np.arange(60) % 4, assignment["fold"]),
                                      group_id=table["item_id"])
        train_rows(table.assign(group_id=table["item_id"]), one_group, ids, WEIGHTS)


def test_auroc_reported_not_used(monkeypatch):
    _, _, rows = make_rows()
    X = two_layers(rows)
    real = select_probe(X, rows, config(), WEIGHTS)
    assert all(0.5 < fold["auroc"] <= 1 for r in real["layer_stage"]["candidates"] for fold in r["folds"])
    monkeypatch.setattr(train, "_auroc", lambda z, y: 0.0)
    blind = select_probe(X, rows, config(), WEIGHTS)
    assert (blind["layer"], blind["C"]) == (real["layer"], real["C"])


def test_unconverged_fit_stops_the_selection(tmp_path):
    _, _, rows = make_rows()
    seen = []
    with pytest.raises(ConvergenceError, match="L08_C1e-03"):
        select_probe(two_layers(rows), rows, config(max_iter=1), WEIGHTS,
                     on_candidate=lambda r, a: seen.append(save_candidate(tmp_path, r, a)))
    assert [path.name for path in seen] == ["L08_C1e-03.npz"]
    with np.load(seen[0]) as stored:
        assert stored["z"].shape == (5, 300) and stored["z"].dtype == np.float64
