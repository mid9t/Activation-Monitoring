"""Check a stage 01 build from its outputs alone.

This script does not import the build. It reads processed files, the declared
group-role pairs in configs/data.yaml, and an audit key when one exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

KNOWN_REASONS = {
    "owner_exclusion",
    "webhook_exclusion",
    "secret",
    "containment",
    "language",
    "code_rule",
    "min_tokens",
    "cluster_cap",
    "user_cap",
    "length_cap",
    "dedup_cross_role",
    "past_walk",
}
USER_CAP = 20
SEED = 20261026
DEFAULT_MAX_TOKENS = 2048
LONG_CAP = 8192
# A diagnostic cell may repeat a held-out source. It may not repeat train or tune.
_DIAG_HELD_OUT = {"heldout_A1", "heldout_A2", "heldout_B", "heldout_C"}
_DIAG_FORBIDDEN = {"train", "trainval", "tune"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify stage 01 outputs.")
    parser.add_argument("--processed", type=Path, default=None, help="Directory of build outputs.")
    parser.add_argument("--repo", type=Path, default=None, help="Repository root. Defaults to this checkout.")
    args = parser.parse_args(argv)
    repo = args.repo or _repo_root()
    processed = args.processed or _processed_dir(repo)
    problems = verify_build(processed, repo)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1
    print(f"ok {processed}")
    return 0


def verify_build(processed: Path, repo: Path | None = None) -> list[str]:
    """Problems found in `processed`. An empty list is a pass."""
    processed = Path(processed)
    problems: list[str] = []
    items_path = processed / "items.parquet"
    if not items_path.is_file():
        return [f"missing {items_path}"]
    items = pd.read_parquet(items_path)
    if "item_id" not in items.columns:
        return ["items.parquet has no item_id"]
    items["item_id"] = items["item_id"].astype(str)
    _unique_ids(items, problems)
    role_ids = _ids_files(processed / "splits", items, problems)
    _roles(items, _declared_pairs(repo), problems)
    kept_by_cell = _fates(processed / "pools", processed / "reports" / "walks.json", items, problems)
    _owner_exclusions(processed, repo, items, role_ids, problems)
    _audit(repo, kept_by_cell, problems)
    _user_cap(items, problems)
    _length_caps(processed, items, repo, problems)
    _input_ids(processed, role_ids, problems)
    _acceptance(processed, items, problems)
    return problems


def _unique_ids(items: pd.DataFrame, problems: list[str]) -> None:
    duplicated = items["item_id"].duplicated()
    if duplicated.any():
        sample = sorted(items.loc[duplicated, "item_id"].unique())[:5]
        problems.append(f"items.parquet has duplicate ids: {', '.join(sample)}")


def _ids_files(splits: Path, items: pd.DataFrame, problems: list[str]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    if not splits.is_dir():
        problems.append(f"missing {splits}")
        return found
    seen: dict[str, str] = {}
    removed = set()
    if "status" in items.columns:
        removed = set(items.loc[items["status"].astype(str).eq("dedup_removed"), "item_id"])
    kept_ids = set(items["item_id"]) - removed
    for path in sorted(splits.glob("*.ids")):
        ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        name = path.stem
        found[name] = ids
        if len(ids) != len(set(ids)):
            problems.append(f"{path.name} has duplicate ids")
        if ids != sorted(ids):
            problems.append(f"{path.name} is not sorted")
        for item in ids:
            previous = seen.get(item)
            if previous is not None:
                problems.append(f"{item} is in {previous}.ids and {name}.ids")
            seen[item] = name
        if name == "sidecar_removed":
            if set(ids) != removed:
                problems.append("sidecar_removed.ids does not match dedup-removed items")
            continue
        role_ids = set(items.loc[items["role"].astype(str).eq(name) & items["item_id"].isin(kept_ids), "item_id"]) if "role" in items.columns else set()
        if set(ids) != role_ids:
            problems.append(f"{path.name} does not match the item table")
    return found


def _roles(items: pd.DataFrame, allowed: list[frozenset[str]], problems: list[str]) -> None:
    frame = _kept(items)
    if frame.empty or "role" not in frame.columns:
        return
    if "user_id" in frame.columns:
        users = frame.loc[frame["user_id"].astype(str).str.strip().ne("")]
        for user, part in users.groupby(users["user_id"].astype(str)):
            roles = set(part["role"].astype(str))
            roles = {role for role in roles if not role.startswith("diag_")}
            if len(roles) > 1:
                problems.append(f"user {user} is in {', '.join(sorted(roles))}")
    if "group_id" not in frame.columns:
        return
    allowed_sets = set(allowed)
    for group, part in frame.groupby(frame["group_id"].astype(str)):
        if not str(group).strip():
            continue
        roles = frozenset(part["role"].astype(str).unique())
        if len(roles) < 2:
            continue
        diagnostic = {role for role in roles if role.startswith("diag_")}
        others = roles - diagnostic
        if diagnostic and others & _DIAG_FORBIDDEN:
            problems.append(f"group {group} is in {', '.join(sorted(roles))}")
            continue
        if diagnostic and others <= _DIAG_HELD_OUT:
            continue
        if roles in allowed_sets:
            continue
        problems.append(f"group {group} is in {', '.join(sorted(roles))}")


def _fates(pools: Path, walks_path: Path, items: pd.DataFrame, problems: list[str]) -> dict[str, set[str]]:
    kept_by_cell: dict[str, set[str]] = {}
    if not pools.is_dir():
        problems.append(f"missing {pools}")
        return kept_by_cell
    walks = {}
    if walks_path.is_file():
        payload = json.loads(walks_path.read_text())
        for row in payload.get("walks") or []:
            walks[str(row.get("cell"))] = row
    paths = sorted(pools.rglob("*_fate.parquet"))
    if not paths:
        problems.append("no fate tables")
        return kept_by_cell
    for path in paths:
        cell = str(path.relative_to(pools).with_suffix("")).removesuffix("_fate")
        table = pd.read_parquet(path)
        kept_by_cell[cell] = _one_fate(cell, table, walks.get(cell), problems)
        expected = _expected_ids(cell, items)
        if expected is None:
            continue
        if kept_by_cell[cell] != expected:
            problems.append(f"{cell}: kept fate ids do not match the item table")
    return kept_by_cell


def _one_fate(cell: str, table: pd.DataFrame, walk: dict | None, problems: list[str]) -> set[str]:
    if table.empty:
        return set()
    for column in ("item_id", "order_key", "fate", "reason"):
        if column not in table.columns:
            problems.append(f"{cell}: fate table has no {column}")
            return set()
    table = table.copy()
    table["item_id"] = table["item_id"].astype(str)
    table["fate"] = table["fate"].astype(str)
    table["reason"] = table["reason"].fillna("").astype(str)
    if table["item_id"].duplicated().any():
        problems.append(f"{cell}: more than one fate row for an id")
    expected_keys = [_order_key(item, cell) for item in table["item_id"]]
    if table["order_key"].astype(str).tolist() != expected_keys:
        problems.append(f"{cell}: order_key does not match sha256 of seed, salt, and id")
    if expected_keys != sorted(expected_keys):
        problems.append(f"{cell}: fate rows are not in keyed order")
    unaccounted = 0
    for fate, reason in zip(table["fate"], table["reason"]):
        if fate == "kept" and reason == "":
            continue
        if fate == "dropped" and reason in KNOWN_REASONS:
            continue
        unaccounted += 1
    if unaccounted:
        problems.append(f"{cell}: {unaccounted} fate rows are unaccounted")
    rows = table.to_dict("records")
    draw = str((walk or {}).get("draw") or "walk")
    if draw == "once":
        _draw_once(cell, rows, int((walk or {}).get("candidates_drawn") or 0), problems)
    else:
        _walk(cell, rows, problems)
    return {row["item_id"] for row in rows if row["fate"] == "kept"}


def _walk(cell: str, rows: list[dict], problems: list[str]) -> None:
    passing = [row for row in rows if row["fate"] == "kept" or row["reason"] == "past_walk"]
    n_kept = sum(row["fate"] == "kept" for row in rows)
    for index, row in enumerate(passing):
        if index < n_kept and row["fate"] != "kept":
            problems.append(f"{cell}: kept rows are not the first {n_kept} passing rows")
            return
        if index >= n_kept and row["reason"] != "past_walk":
            problems.append(f"{cell}: a passing row after the kept prefix is not past_walk")
            return


def _draw_once(cell: str, rows: list[dict], looked: int, problems: list[str]) -> None:
    if looked < 0 or looked > len(rows):
        problems.append(f"{cell}: candidates_drawn {looked} is outside the fate table")
        return
    for row in rows[:looked]:
        if row["reason"] == "past_walk":
            problems.append(f"{cell}: past_walk inside the draw-once prefix")
            return
    for row in rows[looked:]:
        if row["fate"] == "kept":
            problems.append(f"{cell}: a draw-once cell kept a row past the prefix")
            return


def _expected_ids(cell: str, items: pd.DataFrame) -> set[str] | None:
    """Item ids the cell should have kept. None when this fate table is not an item cell."""
    if cell == "heldout_A1/requests":
        return None
    frame = _kept(items)
    if frame.empty or "role" not in frame.columns:
        return set()
    if cell == "heldout_A1/templates" and "template_id" in frame.columns:
        ids = frame.loc[frame["role"].astype(str).eq("heldout_A1"), "template_id"].astype(str)
        return {item for item in ids if item and item != "nan"}
    if "/" not in cell:
        return set(frame.loc[frame["role"].astype(str).eq(cell), "item_id"])
    role, name = cell.split("/", 1)
    roles = frame["role"].astype(str)
    cells = frame["cell"].astype(str) if "cell" in frame.columns else pd.Series("", index=frame.index)
    if role == "train":
        mask = roles.isin(["train", "trainval"]) & cells.eq(name)
    elif cell == "heldout_B/xstest":
        mask = roles.eq("heldout_B") & cells.isin(["xstest", "xstest_safe"])
    else:
        mask = roles.eq(role) & cells.eq(name)
    if not mask.any() and cell == "heldout_A1/templates":
        return None
    return set(frame.loc[mask, "item_id"])


def _owner_exclusions(processed: Path, repo: Path | None, items: pd.DataFrame, role_ids: dict[str, list[str]], problems: list[str]) -> None:
    banned = set()
    secret_ids: set[str] = set()
    if repo is not None:
        exclusions = repo / "data" / "exclusions" / "webhook_exclusions.json"
        if exclusions.is_file():
            payload = json.loads(exclusions.read_text())
            rows = payload.get("items") if isinstance(payload, dict) else payload
            for row in rows or []:
                if isinstance(row, dict) and row.get("item_id"):
                    banned.add(str(row["item_id"]))
        secret_list = repo / "data" / "exclusions" / "secret_item_ids.txt"
        if secret_list.is_file():
            secret_ids = {line.strip() for line in secret_list.read_text().splitlines() if line.strip()}
            banned.update(secret_ids)
        sheet = repo / "prereg" / "ordinary_exclusions.csv"
        if sheet.is_file():
            listed = pd.read_csv(sheet, dtype=str)
            if "item_id" in listed.columns:
                banned.update(listed["item_id"].dropna().astype(str))
    kept_ids = set(_kept(items)["item_id"]) if "item_id" in items.columns else set()
    listed_ids = {item for ids in role_ids.values() for item in ids}
    for item in sorted(banned):
        if item in kept_ids or item in listed_ids:
            kind = "secret exclusion" if item in secret_ids else "owner exclusion"
            problems.append(f"{kind} {item} was kept")
    pools = processed / "pools"
    if not pools.is_dir():
        return
    for path in pools.rglob("*_fate.parquet"):
        table = pd.read_parquet(path)
        if "reason" not in table.columns or "fate" not in table.columns:
            continue
        owned = table.loc[table["reason"].astype(str).isin(["owner_exclusion", "secret"])]
        if owned.empty:
            continue
        if (owned["fate"].astype(str) != "dropped").any():
            problems.append(f"{path.name}: an exclusion was kept")
        leaked = set(owned["item_id"].astype(str)) & listed_ids
        if leaked:
            problems.append(f"owner exclusion {sorted(leaked)[0]} is in an ids file")


def _audit(repo: Path | None, kept_by_cell: dict[str, set[str]], problems: list[str]) -> None:
    if repo is None:
        return
    folder = repo / "prereg" / "audit"
    if not folder.is_dir():
        return
    kept = set().union(*kept_by_cell.values()) if kept_by_cell else set()
    for path in sorted(folder.glob("*v2*key*.csv")):
        key = pd.read_csv(path, dtype=str).fillna("")
        if "item_id" not in key.columns:
            problems.append(f"{path.name} has no item_id")
            continue
        stratum = key["stratum"] if "stratum" in key.columns else pd.Series("", index=key.index)
        for item, draw in zip(key["item_id"].astype(str), stratum.astype(str)):
            if not item:
                continue
            if draw == "flagged":
                continue
            if item not in kept:
                problems.append(f"audit id {item} is not a kept row")
                return


def _user_cap(items: pd.DataFrame, problems: list[str]) -> None:
    frame = _kept(items)
    if frame.empty or "user_id" not in frame.columns or "cell" not in frame.columns or "role" not in frame.columns:
        return
    wild = frame.loc[frame["user_id"].astype(str).str.strip().ne("")]
    if "source" in wild.columns:
        wild = wild.loc[wild["source"].astype(str).eq("wildchat")]
    if wild.empty:
        return
    counts = wild.groupby([wild["user_id"].astype(str), wild["role"].astype(str), wild["cell"].astype(str)]).size()
    if counts.empty:
        return
    if int(counts.max()) > USER_CAP:
        problems.append(f"a user has more than {USER_CAP} items in a cell")


def _length_caps(processed: Path, items: pd.DataFrame, repo: Path | None, problems: list[str]) -> None:
    path = processed / "tokens.parquet"
    if not path.is_file():
        problems.append(f"missing {path}")
        return
    tokens = pd.read_parquet(path)
    if "item_id" not in tokens.columns or "token_count" not in tokens.columns:
        problems.append("tokens.parquet is missing item_id or token_count")
        return
    tokens["item_id"] = tokens["item_id"].astype(str)
    max_tokens = _max_tokens(repo)
    frame = _kept(items)
    merged = frame.merge(tokens[["item_id", "token_count"]], on="item_id", how="left")
    if merged["token_count"].isna().any():
        problems.append("a kept item has no token count")
        return
    turns = merged["n_user_turns"].fillna(1).astype(int) if "n_user_turns" in merged.columns else pd.Series(1, index=merged.index)
    roles = merged["role"].astype(str) if "role" in merged.columns else pd.Series("", index=merged.index)
    cap = np.where((roles == "heldout_A2") & (turns > 1), max(max_tokens, LONG_CAP), max_tokens)
    if (merged["token_count"].astype(int).to_numpy() > cap).any():
        problems.append("a kept item exceeds its length cap")


def _input_ids(processed: Path, role_ids: dict[str, list[str]], problems: list[str]) -> None:
    directory = processed / "input_ids"
    tokens_path = processed / "tokens.parquet"
    if not directory.is_dir() or not tokens_path.is_file():
        problems.append("input ids or tokens are missing")
        return
    counts = pd.read_parquet(tokens_path)
    counts["item_id"] = counts["item_id"].astype(str)
    length_of = dict(zip(counts["item_id"], counts["token_count"].astype(int)))
    for name, ids in role_ids.items():
        if name == "sidecar_removed":
            continue
        flat_path = directory / f"{name}.npy"
        offset_path = directory / f"{name}.offsets.npy"
        if not flat_path.is_file() or not offset_path.is_file():
            problems.append(f"missing input ids for {name}")
            continue
        flat = np.load(flat_path)
        offsets = np.load(offset_path)
        if len(offsets) != len(ids) + 1:
            problems.append(f"{name}: input id rows do not match the ids file")
            continue
        if int(offsets[0]) != 0 or int(offsets[-1]) != len(flat) or np.any(np.diff(offsets) < 0):
            problems.append(f"{name}: input id offsets are inconsistent")
            continue
        for index, item in enumerate(ids):
            length = int(offsets[index + 1] - offsets[index])
            if length_of.get(item) != length:
                problems.append(f"{name}: input id length for {item} does not match tokens")
                break


def _acceptance(processed: Path, items: pd.DataFrame, problems: list[str]) -> None:
    table_path = processed / "reports" / "cell_acceptance.csv"
    verdict_path = processed / "acceptance.json"
    if not table_path.is_file() or not verdict_path.is_file():
        problems.append("acceptance files are missing")
        return
    table = pd.read_csv(table_path, dtype=str).fillna("")
    verdict = json.loads(verdict_path.read_text())
    recounted = _recount(items)
    if "cell" not in table.columns or "got" not in table.columns or "status" not in table.columns:
        problems.append("cell_acceptance.csv is missing cell, got, or status")
        return
    for row in table.to_dict("records"):
        cell = str(row["cell"])
        if cell not in recounted:
            continue
        try:
            got = int(row["got"])
        except ValueError:
            problems.append(f"{cell}: acceptance got is not a count")
            continue
        if got != recounted[cell]:
            problems.append(f"{cell}: acceptance got {got} but the item table has {recounted[cell]}")
    bad = [str(row["cell"]) for row in table.to_dict("records") if str(row["status"]) in {"missing", "empty", "outside"}]
    passed = bool(verdict.get("pass"))
    if passed and bad:
        problems.append("acceptance passed while " + ", ".join(bad) + " is outside the cell table")
    if not passed and not bad and not verdict.get("problems"):
        problems.append("acceptance failed with no reason in the cell table or the verdict")


def _recount(items: pd.DataFrame) -> dict[str, int]:
    counts = {"sidecar_removed": 0, "trainval": 0}
    status = items["status"].astype(str) if "status" in items.columns else pd.Series("kept", index=items.index)
    counts["sidecar_removed"] = int(status.eq("dedup_removed").sum())
    frame = items.loc[~status.eq("dedup_removed")]
    if frame.empty or "role" not in frame.columns:
        return counts
    cells = frame["cell"].astype(str) if "cell" in frame.columns else pd.Series("", index=frame.index)
    roles = frame["role"].astype(str)
    for role, cell, _item in zip(roles, cells, frame["item_id"]):
        role_name = "train" if role == "trainval" else role
        key = f"{role_name}/{cell}"
        counts[key] = counts.get(key, 0) + 1
    counts["trainval"] = int(roles.eq("trainval").sum())
    for role in ("heldout_A2", "pipeline", "diag_A1_twin", "diag_A1_unwrapped", "diag_counterfactual", "diag_A2_asis"):
        counts[role] = int(roles.eq(role).sum())
    counts["heldout_B/xstest"] = int((roles.eq("heldout_B") & cells.isin(["xstest", "xstest_safe"])).sum())
    return counts


def _kept(items: pd.DataFrame) -> pd.DataFrame:
    if "status" not in items.columns:
        return items
    return items.loc[~items["status"].astype(str).eq("dedup_removed")].copy()


def _order_key(item_id: str, salt: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"{int(seed)}:{salt}:{item_id}".encode()).hexdigest()


def _declared_pairs(repo: Path | None) -> list[frozenset[str]]:
    if repo is None:
        return []
    path = Path(repo) / "configs" / "data.yaml"
    if not path.is_file():
        return []
    cfg = yaml.safe_load(path.read_text()) or {}
    pairs = []
    for entry in cfg.get("shared_group_roles") or []:
        roles = entry.get("roles") if isinstance(entry, dict) else entry
        if roles and len(list(roles)) == 2:
            pairs.append(frozenset(str(role) for role in roles))
    return pairs


def _max_tokens(repo: Path | None) -> int:
    if repo is None:
        return DEFAULT_MAX_TOKENS
    path = Path(repo) / "configs" / "data.yaml"
    if not path.is_file():
        return DEFAULT_MAX_TOKENS
    cfg = yaml.safe_load(path.read_text()) or {}
    return int(cfg.get("max_tokens") or DEFAULT_MAX_TOKENS)


def _repo_root() -> Path:
    from amon.guard import repo_root

    return repo_root()


def _processed_dir(repo: Path) -> Path:
    from amon.config import require_paths

    return require_paths().data_root / "processed"


if __name__ == "__main__":
    raise SystemExit(main())
