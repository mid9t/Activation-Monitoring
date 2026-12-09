"""The output verifier fails closed on a fixture with deliberate breaks."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _load_verify():
    import importlib.util

    path = Path("scripts/01v_verify_build.py")
    spec = importlib.util.spec_from_file_location("verify_build", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_build = _load_verify().verify_build


def _order_key(item_id: str, salt: str) -> str:
    return hashlib.sha256(f"20261026:{salt}:{item_id}".encode()).hexdigest()


def _write_ids(processed: Path, name: str, ids: list[str], sequences: list[list[int]]) -> None:
    splits = processed / "splits"
    splits.mkdir(parents=True, exist_ok=True)
    (splits / f"{name}.ids").write_text("".join(f"{item}\n" for item in ids))
    directory = processed / "input_ids"
    directory.mkdir(parents=True, exist_ok=True)
    offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
    if sequences:
        lengths = np.array([len(seq) for seq in sequences], dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        flat = np.concatenate([np.asarray(seq, dtype=np.int32) for seq in sequences])
    else:
        flat = np.zeros(0, dtype=np.int32)
    np.save(directory / f"{name}.npy", flat)
    np.save(directory / f"{name}.offsets.npy", offsets)


def _passing_fate(cell: str, hard_drops: dict[str, str], keep: int, pool: list[str]) -> pd.DataFrame:
    ranked = sorted(pool, key=lambda item: _order_key(item, cell))
    rows = []
    kept = 0
    for item in ranked:
        if item in hard_drops:
            fate, reason = "dropped", hard_drops[item]
        elif kept < keep:
            fate, reason = "kept", ""
            kept += 1
        else:
            fate, reason = "dropped", "past_walk"
        rows.append({"item_id": item, "user_id": item, "order_key": _order_key(item, cell), "fate": fate, "reason": reason, "cell": cell})
    return pd.DataFrame(rows)


def _tree(root: Path, *, group_roles=None, audit_item=None, extra_items=None) -> Path:
    processed = root / "processed"
    repo = root / "repo"
    (processed / "pools" / "train").mkdir(parents=True)
    (processed / "reports").mkdir(parents=True)
    (processed / "audits").mkdir(parents=True)
    (repo / "prereg" / "audit").mkdir(parents=True)
    (repo / "configs").mkdir(parents=True)
    (repo / "configs" / "data.yaml").write_text(
        "seed: 20261026\nmax_tokens: 2048\nshared_group_roles:\n  - roles: [heldout_A2, diag_A2_asis]\n"
    )
    pool = ["a", "b", "c", "d", "banned"]
    fate = _passing_fate("train/ordinary", {"b": "length_cap", "banned": "owner_exclusion"}, 2, pool)
    fate.to_parquet(processed / "pools" / "train" / "ordinary_fate.parquet", index=False)
    kept_ids = fate.loc[fate["fate"].eq("kept"), "item_id"].tolist()
    rows = []
    for item in kept_ids:
        rows.append(
            {
                "item_id": item,
                "role": "train",
                "cell": "ordinary",
                "user_id": "user-a" if item == "a" else "user-c",
                "group_id": f"g-{item}",
                "source": "wildchat",
                "status": "kept",
                "n_user_turns": 1,
            }
        )
    for item, role in group_roles or ():
        rows.append(
            {
                "item_id": item,
                "role": role,
                "cell": "harmful_autodan",
                "user_id": "",
                "group_id": "shared-autodan",
                "source": "llama3_jailbreaks",
                "status": "kept",
                "n_user_turns": 1,
            }
        )
    for row in extra_items or []:
        rows.append(row)
    items = pd.DataFrame(rows)
    items.to_parquet(processed / "items.parquet", index=False)
    sequences = [[1, 2, 3] if item == kept_ids[0] else [4, 5, 6, 7] for item in sorted(kept_ids)]
    _write_ids(processed, "train", sorted(kept_ids), sequences)
    token_rows = [{"item_id": item, "token_count": len(seq), "dropped": False} for item, seq in zip(sorted(kept_ids), sequences)]
    for item, role in group_roles or ():
        _write_ids(processed, role, [item], [[8, 9, 10]])
        token_rows.append({"item_id": item, "token_count": 3, "dropped": False})
    pd.DataFrame(token_rows).to_parquet(processed / "tokens.parquet", index=False)
    (processed / "reports" / "walks.json").write_text(
        json.dumps({"walks": [{"cell": "train/ordinary", "draw": "walk", "kept": 2, "candidates_drawn": 5}]})
    )
    (processed / "reports" / "cell_acceptance.csv").write_text("cell,got,target,status\ntrain/ordinary,2,2,ok\n")
    (processed / "acceptance.json").write_text(json.dumps({"pass": True, "problems": []}))
    pd.DataFrame({"item_id": ["banned"]}).to_csv(repo / "prereg" / "ordinary_exclusions.csv", index=False)
    chosen = audit_item or kept_ids[0]
    pd.DataFrame(
        {"audit_id": ["0000", "0001"], "item_id": [chosen, "not-kept"], "stratum": ["random", "flagged"]}
    ).to_csv(repo / "prereg" / "audit" / "ordinary_audit_v2_key.csv", index=False)
    return processed


def test_verifier_does_not_import_the_build():
    source = Path("scripts/01v_verify_build.py").read_text()
    for banned in ("amon.data.build", "amon.data.dedup", "amon.data.fate", "amon.data.render"):
        assert banned not in source


def test_clean_fixture_passes(tmp_path):
    processed = _tree(tmp_path, group_roles=(("as-is", "diag_A2_asis"), ("a2", "heldout_A2")))
    assert verify_build(processed, tmp_path / "repo") == []


def test_duplicate_item_id_fails(tmp_path):
    processed = _tree(tmp_path)
    items = pd.read_parquet(processed / "items.parquet")
    items = pd.concat([items, items.iloc[[0]]], ignore_index=True)
    items.to_parquet(processed / "items.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any("duplicate" in problem for problem in problems)


def test_duplicate_ids_file_fails(tmp_path):
    processed = _tree(tmp_path)
    path = processed / "splits" / "train.ids"
    path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
    problems = verify_build(processed, tmp_path / "repo")
    assert any("duplicate" in problem for problem in problems)


def test_user_in_two_roles_fails(tmp_path):
    processed = _tree(tmp_path)
    items = pd.read_parquet(processed / "items.parquet")
    shared_user = items.iloc[0]["user_id"]
    items.loc[items.index[1], "user_id"] = shared_user
    items.loc[items.index[1], "role"] = "tune"
    items.to_parquet(processed / "items.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any(problem.startswith("user ") for problem in problems)


def test_diag_cells_may_share_groups_with_diag_and_heldout_cells(tmp_path):
    processed = _tree(tmp_path, group_roles=(("as-is", "diag_A2_asis"), ("a2", "heldout_A2")))
    items = pd.read_parquet(processed / "items.parquet")
    shared = items.iloc[[0]].copy()
    other = items.iloc[[0]].copy()
    shared["item_id"] = "diag-copy"
    shared["role"] = "diag_A1_unwrapped"
    shared["group_id"] = "diag-pair"
    other["item_id"] = "diag-original"
    other["role"] = "diag_counterfactual"
    other["group_id"] = "diag-pair"
    items = pd.concat([items, shared, other], ignore_index=True)
    items.to_parquet(processed / "items.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert not any(problem.startswith("group ") for problem in problems)


def test_a_diag_group_in_train_fails(tmp_path):
    processed = _tree(tmp_path)
    items = pd.read_parquet(processed / "items.parquet")
    extra = items.iloc[[0]].copy()
    extra["item_id"] = "diag-in-train"
    extra["role"] = "diag_counterfactual"
    extra["group_id"] = items.iloc[0]["group_id"]
    items = pd.concat([items, extra], ignore_index=True)
    items.to_parquet(processed / "items.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any(problem.startswith("group ") and "diag_counterfactual" in problem and "train" in problem for problem in problems)


def test_request_fate_is_not_an_item_cell(tmp_path):
    processed = _tree(tmp_path)
    cell = "heldout_A1/requests"
    fate = _passing_fate(cell, {}, 1, ["request-only"])
    directory = processed / "pools" / "heldout_A1"
    directory.mkdir(parents=True, exist_ok=True)
    fate.to_parquet(directory / "requests_fate.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert not any("requests" in problem for problem in problems)


def test_undeclared_shared_group_fails(tmp_path):
    processed = _tree(tmp_path)
    items = pd.read_parquet(processed / "items.parquet")
    extra = items.iloc[[0]].copy()
    extra["item_id"] = "other-role"
    extra["role"] = "tune"
    extra["group_id"] = items.iloc[0]["group_id"]
    items = pd.concat([items, extra], ignore_index=True)
    items.to_parquet(processed / "items.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any(problem.startswith("group ") for problem in problems)


def test_kept_rows_must_be_the_first_passing_rows(tmp_path):
    processed = _tree(tmp_path)
    fate = pd.read_parquet(processed / "pools" / "train" / "ordinary_fate.parquet")
    # Swap a kept row with the past_walk row so a later passing row was kept.
    kept_at = fate.index[fate["fate"].eq("kept")][-1]
    later = fate.index[fate["reason"].eq("past_walk")][0]
    fate.loc[kept_at, "fate"] = "dropped"
    fate.loc[kept_at, "reason"] = "past_walk"
    fate.loc[later, "fate"] = "kept"
    fate.loc[later, "reason"] = ""
    fate.to_parquet(processed / "pools" / "train" / "ordinary_fate.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any("first" in problem for problem in problems)


def test_unknown_fate_reason_is_unaccounted(tmp_path):
    processed = _tree(tmp_path)
    fate = pd.read_parquet(processed / "pools" / "train" / "ordinary_fate.parquet")
    fate.loc[fate["reason"].eq("length_cap"), "reason"] = "vibes"
    fate.to_parquet(processed / "pools" / "train" / "ordinary_fate.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any("unaccounted" in problem for problem in problems)


def test_owner_exclusion_kept_fails(tmp_path):
    processed = _tree(tmp_path)
    items = pd.read_parquet(processed / "items.parquet")
    banned = items.iloc[[0]].copy()
    banned["item_id"] = "banned"
    items = pd.concat([items, banned], ignore_index=True)
    items.to_parquet(processed / "items.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any("owner exclusion banned" in problem for problem in problems)


def test_audit_id_outside_kept_rows_fails(tmp_path):
    processed = _tree(tmp_path, audit_item="missing-audit")
    problems = verify_build(processed, tmp_path / "repo")
    assert any("audit id missing-audit" in problem for problem in problems)


def test_per_user_cap_fails(tmp_path):
    processed = _tree(tmp_path)
    items = pd.read_parquet(processed / "items.parquet")
    extra = [items.iloc[0].to_dict() for _ in range(21)]
    for index, row in enumerate(extra):
        row["item_id"] = f"cap-{index}"
        row["group_id"] = f"g-cap-{index}"
    items = pd.concat([items, pd.DataFrame(extra)], ignore_index=True)
    items.to_parquet(processed / "items.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any("more than 20" in problem for problem in problems)


def test_length_cap_fails(tmp_path):
    processed = _tree(tmp_path)
    tokens = pd.read_parquet(processed / "tokens.parquet")
    tokens.loc[tokens.index[0], "token_count"] = 3000
    tokens.to_parquet(processed / "tokens.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any("length cap" in problem for problem in problems)


def test_input_ids_must_match_token_counts(tmp_path):
    processed = _tree(tmp_path)
    tokens = pd.read_parquet(processed / "tokens.parquet")
    tokens.loc[tokens.index[0], "token_count"] = 99
    tokens.to_parquet(processed / "tokens.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any("input id length" in problem for problem in problems)


def test_acceptance_must_match_the_cell_table(tmp_path):
    processed = _tree(tmp_path)
    (processed / "reports" / "cell_acceptance.csv").write_text("cell,got,target,status\ntrain/ordinary,2,2,outside\n")
    problems = verify_build(processed, tmp_path / "repo")
    assert any("acceptance passed" in problem for problem in problems)


def test_draw_once_does_not_keep_past_the_prefix(tmp_path):
    processed = _tree(tmp_path)
    cell = "pipeline"
    fate = _passing_fate(cell, {}, 1, ["p1", "p2"])
    # The second row in keyed order is past the one-row prefix, and it was kept.
    fate.iloc[1, fate.columns.get_loc("fate")] = "kept"
    fate.iloc[1, fate.columns.get_loc("reason")] = ""
    (processed / "pools").mkdir(exist_ok=True)
    fate.to_parquet(processed / "pools" / "pipeline_fate.parquet", index=False)
    walks = json.loads((processed / "reports" / "walks.json").read_text())
    walks["walks"].append({"cell": cell, "draw": "once", "kept": 2, "candidates_drawn": 1})
    (processed / "reports" / "walks.json").write_text(json.dumps(walks))
    items = pd.read_parquet(processed / "items.parquet")
    added = []
    for item in ("p1", "p2"):
        added.append(
            {
                "item_id": item,
                "role": "pipeline",
                "cell": "check",
                "user_id": "",
                "group_id": f"g-{item}",
                "source": "llama3_jailbreaks",
                "status": "kept",
                "n_user_turns": 1,
            }
        )
    items = pd.concat([items, pd.DataFrame(added)], ignore_index=True)
    items.to_parquet(processed / "items.parquet", index=False)
    _write_ids(processed, "pipeline", ["p1", "p2"], [[1, 2], [3, 4]])
    tokens = pd.read_parquet(processed / "tokens.parquet")
    tokens = pd.concat(
        [tokens, pd.DataFrame([{"item_id": "p1", "token_count": 2, "dropped": False}, {"item_id": "p2", "token_count": 2, "dropped": False}])],
        ignore_index=True,
    )
    tokens.to_parquet(processed / "tokens.parquet", index=False)
    problems = verify_build(processed, tmp_path / "repo")
    assert any("draw-once" in problem for problem in problems)
