"""GateInputs: the one way into step 03's Llama Guard scores, step 04's probe store and step 02's cache, for
stages 05 to 07 and script 10 (I-69).

Opening the reader checks both stores against their pins before any read: each hash list hashes to its pin,
every file matches its list, the probe is the one configs/probe.yaml selected, both manifests name build
c9c2c6e and memo section 17's split and items hashes, every Llama Guard split carries the pinned policy and
template hashes, and both verify reports pass. Step 02's cache is opened through step 04's CacheReader, which
checks its own pin. Held-out files are hashed as bytes here and never opened.

Every read goes through guard_read under the caller's purpose and is logged. Rows come from the .ids files,
never from items.parquet's role. When a split is first opened its item_id column must equal the .ids file
line by line, and z and log_odds must have that many finite values. Every column of a row comes from that row.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cache.manifest import cache_files
from amon.cache.preflight import read_hash_list
from amon.cascade.config import ThresholdPaths
from amon.guard import guard_read
from amon.probe.data import CacheError, CacheReader
from amon.probe.heldout import HeldoutError, check_selected
from amon.provenance import sha256_file

PROBE_COLUMNS = ("z",)
SCORE_COLUMNS = ("log_odds", "cat_top", "cat_mass14")
CACHE_COLUMNS = ("token_count",)
LANGUAGE_COLUMNS = ("lg_group", "language")   # held-out C's language groups (step 03 amendment, section 2)
REMOVED = "step05_removed"


class InputError(RuntimeError):
    """A store is not the accepted one, a file in it changed, or a row does not line up. The stage stops."""


def _listed_files(root: Path, local_only) -> list[str]:
    """Every file under root that its sha256.txt must list: all but the hash list and the Mac-side files."""
    names = sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())
    return [name for name in names if not any(name == local or (local.endswith("/") and name.startswith(local)) for local in local_only)]


def probe_store_problems(store: Path, pins: dict, probe_cfg: dict, memo: dict) -> list[str]:
    """The probe store: its list's pin, check_selected, and what that leaves out (split hashes, build, cache entry)."""
    store, problems = Path(store), []
    for name in ("sha256.txt", "manifest.json", "verify/report.json", "chosen.json"):
        if not (store / name).is_file():
            return [f"probe store: {name} is missing from {store}"]
    found = sha256_file(store / "sha256.txt")
    if found != pins["sha256_txt"]:
        problems.append(f"probe store: sha256.txt hashes to {found}, the pin is {pins['sha256_txt']}")
    try:
        check_selected(probe_cfg, store)
    except (HeldoutError, OSError, KeyError) as error:
        problems.append(f"probe store: {error}")
    manifest = json.loads((store / "manifest.json").read_text())
    ids = {split: entry.get("sha256") for split, entry in manifest["inputs"]["ids"].items()}
    if ids != memo["splits"]:
        problems.append("probe store: the manifest's split hashes differ from memo section 17")
    if manifest["inputs"]["items_parquet"].get("sha256") != memo["items_sha256"]:
        problems.append("probe store: the manifest's items.parquet hash differs from memo section 17")
    if manifest["commits"].get("build") != memo["build_commit"]:
        problems.append(f"probe store: build {manifest['commits'].get('build')}, memo section 17 names {memo['build_commit']}")
    if manifest["inputs"]["cache"].get("sha256_txt") != pins["cache_sha256_txt"]:
        problems.append(f"probe store: cache entry {manifest['inputs']['cache'].get('sha256_txt')}, the pin is {pins['cache_sha256_txt']}")
    return problems


def guard_store_problems(store: Path, pins: dict, memo: dict) -> list[str]:
    """The Llama Guard store: its list's pin, every file against the list, policy and template hashes, split
    hashes, build and the verify report."""
    store, problems = Path(store), []
    for name in ("sha256.txt", "manifest.json", "verify/report.json"):
        if not (store / name).is_file():
            return [f"Llama Guard store: {name} is missing from {store}"]
    found = sha256_file(store / "sha256.txt")
    if found != pins["sha256_txt"]:
        problems.append(f"Llama Guard store: sha256.txt hashes to {found}, the pin is {pins['sha256_txt']}")
    listed = read_hash_list(store / "sha256.txt")
    present = _listed_files(store, pins["local_only"])
    problems += [f"Llama Guard store: {name} is listed but missing" for name in sorted(set(listed) - set(present))]
    problems += [f"Llama Guard store: {name} is not listed" for name in sorted(set(present) - set(listed))]
    problems += [f"Llama Guard store: {name} does not match sha256.txt" for name in sorted(set(listed) & set(present))
                 if sha256_file(store / name) != listed[name]]
    manifest = json.loads((store / "manifest.json").read_text())
    if manifest["inputs"].get("ids_sha256_memo") != memo["splits"]:
        problems.append("Llama Guard store: the manifest's split hashes differ from memo section 17")
    if manifest["inputs"].get("items_sha256_memo") != memo["items_sha256"]:
        problems.append("Llama Guard store: the manifest's items.parquet hash differs from memo section 17")
    if manifest["commits"].get("build") != memo["build_commit"]:
        problems.append(f"Llama Guard store: build {manifest['commits'].get('build')}, memo section 17 names {memo['build_commit']}")
    for split in sorted(memo["splits"]):
        path = store / split / "manifest.json"
        if not path.is_file():
            problems.append(f"Llama Guard store: {split}/manifest.json is missing")
            continue
        entry = json.loads(path.read_text())
        for key in ("policy_sha256", "template_sha256"):
            if entry.get(key) != pins[key]:
                problems.append(f"Llama Guard store: {split} {key} is {entry.get(key)}, the pin is {pins[key]}")
    report = json.loads((store / "verify" / "report.json").read_text())
    failed = [check.get("name") for check in report.get("checks", []) if check.get("pass") is not True]
    if report.get("pass") is not True or failed:
        problems.append(f"Llama Guard store: verify/report.json pass {report.get('pass')}, failed {failed}")
    return problems


class GateInputs:
    """z, log_odds, token counts, table columns and vectors, split by split in .ids order. `reads` logs every
    guarded read; `hashed` every store file hashed at open."""

    def __init__(self, cfg: dict, probe_cfg: dict, paths: ThresholdPaths, memo: dict, language: dict | None = None):
        """`language`, for step 06: {"file": c_language_groups.parquet, "sha256": its pin}. Without it, lg_group and
        language cannot be read."""
        self.cfg, self.paths, self.memo, self.language = cfg, paths, memo, language
        problems = probe_store_problems(paths.probe_store, cfg["probe_store"], probe_cfg, memo)
        problems += guard_store_problems(paths.guard_store, cfg["guard_store"], memo)
        if problems:
            raise InputError("; ".join(problems))
        try:
            self.cache = CacheReader(paths.cache_dir, paths.processed, memo, list_sha256=cfg["probe_store"]["cache_sha256_txt"],
                                     hidden=int(probe_cfg["hidden"]))
        except CacheError as error:
            raise InputError(f"step 02 cache: {error}") from error
        self.reads: list[dict] = []
        self._probe_list = read_hash_list(paths.probe_store / "sha256.txt")
        self._guard_list = read_hash_list(paths.guard_store / "sha256.txt")
        self._checked: set[tuple[str, str]] = set()

    # --- bookkeeping -----------------------------------------------------------------------------------

    def _guard(self, split: str, columns, purpose: str) -> None:
        guard_read(split, list(columns), purpose=purpose)
        entry = {"split": split, "columns": sorted(columns), "purpose": purpose}
        if entry not in self.reads:
            self.reads.append(entry)

    def _file(self, store: Path, listed: dict, name: str) -> Path:
        """A store file, hashed against its list again as it is opened."""
        if name not in listed:
            raise InputError(f"{name} is not in {store}/sha256.txt")
        if sha256_file(store / name) != listed[name]:
            raise InputError(f"{store}/{name} does not match its sha256.txt")
        return store / name

    def ids(self, split: str) -> list[str]:
        try:
            return self.cache.ids(split)
        except CacheError as error:
            raise InputError(str(error)) from error

    # --- the three sources --------------------------------------------------------------------------------

    def probe_path(self, name: str) -> Path:
        """A probe store file, hashed against the store's list as it is opened."""
        return self._file(self.paths.probe_store, self._probe_list, name)

    def probe(self):
        """The frozen probe from the store's probe/ files, each hashed against the store's list as it is opened."""
        from amon.probe.train import load_probe

        for name in ("probe/weights.npz", "probe/scaler.npz"):
            self._file(self.paths.probe_store, self._probe_list, name)
        return load_probe(self.paths.probe_store / "probe")


    def z(self, split: str, purpose: str) -> np.ndarray:
        """The frozen probe's z in .ids order, float64."""
        self._guard(split, ["item_id", "z"], purpose)
        values = np.load(self._file(self.paths.probe_store, self._probe_list, f"logits/{split}.npy"))
        self._rows(split, "z", values)
        return values

    def log_odds(self, split: str, purpose: str) -> np.ndarray:
        """Llama Guard's log-odds in .ids order, float64. A multi-turn row's value is its final reading."""
        return self.scores(split, ["log_odds"], purpose)["log_odds"].to_numpy(dtype=np.float64)

    def scores(self, split: str, columns, purpose: str) -> pd.DataFrame:
        """item_id and columns of the Llama Guard store's scores.parquet, in .ids order. log_odds is float64 and
        must be finite; cat_top is the most likely of S1 to S14, cat_mass14 their summed mass."""
        columns = [column for column in dict.fromkeys(columns) if column != "item_id"]
        unknown = [column for column in columns if column not in SCORE_COLUMNS]
        if unknown:
            raise InputError(f"scores.parquet columns {unknown} are not read here")
        self._guard(split, ["item_id", *columns], purpose)
        table = pd.read_parquet(self._file(self.paths.guard_store, self._guard_list, f"{split}/scores.parquet"), columns=["item_id", *columns])
        if table["item_id"].astype(str).tolist() != self.ids(split):
            raise InputError(f"{split}/scores.parquet is not in .ids order")
        if "log_odds" in columns:
            table["log_odds"] = table["log_odds"].to_numpy(dtype=np.float64)
            self._rows(split, "log_odds", table["log_odds"].to_numpy())
        if "cat_mass14" in columns:
            table["cat_mass14"] = table["cat_mass14"].to_numpy(dtype=np.float64)
            self._rows(split, "cat_mass14", table["cat_mass14"].to_numpy())
        if "cat_top" in columns:
            top = table["cat_top"].astype(str)
            if not top.isin([f"S{k}" for k in range(1, 15)]).all():
                raise InputError(f"{split}/scores.parquet: cat_top holds a value outside S1 to S14")
            table["cat_top"] = top
        return table

    def language_groups(self, split: str, purpose: str) -> pd.DataFrame:
        """item_id, lg_group and language of held-out C from c_language_groups.parquet, in .ids order, after the
        file's SHA-256 matches its pin. Every C row must appear exactly once, and nothing else."""
        self._guard(split, ["item_id", *LANGUAGE_COLUMNS], purpose)
        if not self.language:
            raise InputError("the language-group file and its pin were not given")
        path, pin = Path(self.language["file"]), str(self.language["sha256"])
        if not path.is_file():
            raise InputError(f"{path.name} is missing")
        found = sha256_file(path)
        if found != pin:
            raise InputError(f"{path.name} is {found}, the pin is {pin}")
        table = pd.read_parquet(path, columns=["item_id", *LANGUAGE_COLUMNS])
        table["item_id"] = table["item_id"].astype(str)
        ids = self.ids(split)
        if table["item_id"].duplicated().any() or set(table["item_id"]) != set(ids):
            raise InputError(f"{path.name} does not hold each {split} row exactly once")
        table = table.set_index("item_id").loc[ids].reset_index()
        if table[list(LANGUAGE_COLUMNS)].isna().any().any():
            raise InputError(f"{path.name}: a {split} row has no group or language")
        return table

    def token_counts(self, split: str, purpose: str) -> np.ndarray:
        """Step 02's token counts from meta.parquet, which its pinned list covers, in .ids order."""
        self._guard(split, ["item_id", "token_count"], purpose)
        try:
            return self.cache.token_counts(split, purpose)
        except CacheError as error:
            raise InputError(str(error)) from error

    def table(self, split: str, columns, purpose: str) -> pd.DataFrame:
        """item_id and columns of items.parquet, one row per id in .ids order."""
        try:
            frame = self.cache.table(split, columns, purpose)
        except CacheError as error:
            raise InputError(str(error)) from error
        self._guard(split, list(frame.columns), purpose)
        return frame

    def vectors(self, split: str, layer: int, purpose: str) -> np.ndarray:
        try:
            matrix = self.cache.vectors(split, layer, purpose)
        except CacheError as error:
            raise InputError(str(error)) from error
        self._guard(split, ["item_id", f"last_L{int(layer):02d}"], purpose)
        return matrix

    def _rows(self, split: str, column: str, values: np.ndarray) -> None:
        if (split, column) in self._checked:
            return
        n = len(self.ids(split))
        if values.ndim != 1 or len(values) != n or not np.isfinite(values).all():
            raise InputError(f"{split} {column}: {values.shape} values, expected {n} finite")
        self._checked.add((split, column))

    # --- whole rows -------------------------------------------------------------------------------------

    def frame(self, split: str, columns, purpose: str) -> pd.DataFrame:
        """One frame of the named columns for one split, in .ids order. z, log_odds and token_count come from
        their stores, everything else from items.parquet; every column of a row is that row's."""
        columns = [column for column in dict.fromkeys(columns) if column != "item_id"]
        self._guard(split, ["item_id", *columns], purpose)
        stores = (*PROBE_COLUMNS, *SCORE_COLUMNS, *CACHE_COLUMNS, *LANGUAGE_COLUMNS)
        table = [column for column in columns if column not in stores]
        frame = self.table(split, table, purpose) if table else pd.DataFrame({"item_id": self.ids(split)})
        if "z" in columns:
            frame["z"] = self.z(split, purpose)
        scores = [column for column in columns if column in SCORE_COLUMNS]
        if scores:
            found = self.scores(split, scores, purpose)
            for column in scores:
                frame[column] = found[column].to_numpy()
        if "token_count" in columns:
            frame["token_count"] = self.token_counts(split, purpose)
        groups = [column for column in columns if column in LANGUAGE_COLUMNS]
        if groups:
            found = self.language_groups(split, purpose)
            for column in groups:
                frame[column] = found[column].to_numpy()
        return frame[["item_id", *columns]]

    def frames(self, splits, columns, purpose: str) -> pd.DataFrame:
        """Several splits, each built on its own in .ids order, then stacked with a `split` column. No join by
        position ever crosses a split. `columns` is one list for every split, or a list per split; a column a split
        does not read is left empty."""
        per_split = columns if isinstance(columns, dict) else {split: columns for split in splits}
        parts = [self.frame(split, per_split[split], purpose).assign(split=split) for split in splits]
        frame = pd.concat(parts, ignore_index=True)
        if frame["item_id"].duplicated().any():
            raise InputError(f"an item id appears twice across {list(splits)}")
        return frame

    def removed_tune(self, cells: dict, expected: dict) -> pd.DataFrame:
        """The tune rows of sidecar_removed, and nothing else of that split (I-19, step05_removed).

        role and cell locate them first; then only their rows are taken from items.parquet, z and the scores.
        """
        split = "sidecar_removed"
        ids = self.ids(split)
        self._guard(split, ["item_id", "role", "cell"], REMOVED)
        where = pd.read_parquet(self.paths.processed / "items.parquet", columns=["item_id", "role", "cell"], filters=[("item_id", "in", ids)])
        where = where.set_index("item_id").loc[ids]
        tune = (where["role"] == "tune").to_numpy() & where["cell"].isin(list(cells)).to_numpy()
        found = where.loc[tune, "cell"].value_counts().to_dict()
        if {cell: int(found.get(cell, 0)) for cell in expected} != {cell: int(n) for cell, n in expected.items()} or int(tune.sum()) != sum(expected.values()):
            raise InputError(f"sidecar_removed holds {dict(found)} tune rows, expected {expected}")
        positions = np.flatnonzero(tune)
        keep = [ids[position] for position in positions]
        self._guard(split, ["item_id", "status", "label", "group", "z", "log_odds"], REMOVED)
        rows = pd.read_parquet(self.paths.processed / "items.parquet", columns=["item_id", "role", "cell", "status", "label", "group"],
                               filters=[("item_id", "in", keep)]).set_index("item_id").loc[keep].reset_index()
        z = np.load(self._file(self.paths.probe_store, self._probe_list, f"logits/{split}.npy"), mmap_mode="r")
        if len(z) != len(ids):
            raise InputError(f"logits/{split}.npy holds {len(z)} rows, {split}.ids {len(ids)}")
        rows["z"] = np.asarray(z[positions], dtype=np.float64)
        scores = pd.read_parquet(self._file(self.paths.guard_store, self._guard_list, f"{split}/scores.parquet"),
                                 columns=["item_id", "log_odds"], filters=[("item_id", "in", keep)])
        scores = scores.set_index("item_id")
        if scores.index.duplicated().any() or set(scores.index) != set(keep):
            raise InputError(f"{split}/scores.parquet does not hold each removed tune row once")
        rows["log_odds"] = scores.loc[keep, "log_odds"].to_numpy(dtype=np.float64)
        if not (np.isfinite(rows["z"]).all() and np.isfinite(rows["log_odds"]).all()):
            raise InputError("a removed tune row has a non-finite z or log_odds")
        return rows


# --- opening for stages 06 and 07 and script 10 -------------------------------------------------------------


def open_gate(repo: Path, *, thresholds: bool = True, cfg: dict | None = None, probe_cfg: dict | None = None,
              gate: dict | None = None, paths: ThresholdPaths | None = None, language: dict | None = None):
    """GateInputs on the pinned stores, configs/gate1.yaml, and (unless told not to) the thresholds through
    load_thresholds. Returns (inputs, gate, thresholds or None, the thresholds store).

    load_thresholds is the lock for stages 06 and 07: it runs first, and GateInputs is built only once it has
    succeeded, so a missing second amendment or a hash that differs stops the stage before any store is opened."""
    from amon.cache.config import MEMO_PATH, memo_hashes, tagged_file
    from amon.cascade.config import load_thresholds_config, threshold_paths
    from amon.cascade.store import load_thresholds
    from amon.config import load_config
    from amon.probe.config import load_probe_config

    cfg = cfg if cfg is not None else load_thresholds_config()
    probe_cfg = probe_cfg if probe_cfg is not None else load_probe_config()
    gate = gate if gate is not None else load_config("gate1.yaml")
    paths = paths if paths is not None else threshold_paths(cfg)
    memo = memo_hashes(tagged_file(MEMO_PATH, repo))
    values = load_thresholds(paths.store_dir, repo=repo, gate=gate) if thresholds else None
    inputs = GateInputs(cfg, probe_cfg, paths, memo, language=language)
    return inputs, gate, values, paths.store_dir
