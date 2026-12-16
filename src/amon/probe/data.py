"""Step 04's one way into step 02's cache and the build's tables.

Every read goes through guard_read under a step 04 purpose and is logged. Opening the reader checks the
cache's hash list, its manifest against memo section 17 and processed/, and its verify report. Each file
is hashed against that list the first time it is opened. Splits come from the .ids files, never from
items.parquet's role, which also holds the sidecar rows under their original roles.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cache.extract import layer_name, load_rows
from amon.cache.preflight import _read_ids as read_ids
from amon.cache.preflight import read_hash_list
from amon.guard import guard_read
from amon.provenance import sha256_file

FIT = "step04_fit"
LOGITS = "step04_logits"
VERIFY_CHECKS = 12
TURN_COLUMNS = ("reading_row", "item_id", "ids_row", "turn", "n_turns", "kind", "long_context")


class CacheError(RuntimeError):
    """Step 02's cache is not the accepted one, or a file in it changed. Step 04 stops."""


def cache_problems(cache_dir: Path, processed: Path, memo: dict, list_sha256: str) -> list[str]:
    """Checks 1, 3 and 4: the hash list, the manifest against memo section 17 and processed/, and the verify report.
    No array is opened."""
    cache_dir, processed = Path(cache_dir), Path(processed)
    problems = []
    for name in ("sha256.txt", "manifest.json", "verify/report.json"):
        if not (cache_dir / name).is_file():
            problems.append(f"{name} is missing from {cache_dir}")
    if problems:
        return problems
    found = sha256_file(cache_dir / "sha256.txt")
    if found != list_sha256:
        problems.append(f"sha256.txt hashes to {found}, step 02 recorded {list_sha256}")
    if read_hash_list(cache_dir / "sha256.txt").get("manifest.json") != sha256_file(cache_dir / "manifest.json"):
        problems.append("manifest.json does not match sha256.txt")
    inputs = json.loads((cache_dir / "manifest.json").read_text())["inputs"]
    recorded = {split: entry["sha256"] for split, entry in inputs["ids"].items()}
    if set(recorded) != set(memo["splits"]):
        problems.append(f"the cache manifest covers {sorted(recorded)}, memo section 17 {sorted(memo['splits'])}")
    for split, digest in sorted(memo["splits"].items()):
        path = processed / "splits" / f"{split}.ids"
        if recorded.get(split) != digest:
            problems.append(f"{split}.ids: the cache manifest's hash differs from memo section 17")
        if not path.is_file() or sha256_file(path) != digest:
            problems.append(f"{split}.ids: processed/splits differs from memo section 17")
    if inputs["items_parquet"]["sha256"] != memo["items_sha256"]:
        problems.append("items.parquet: the cache manifest's hash differs from memo section 17")
    if sha256_file(processed / "items.parquet") != memo["items_sha256"]:
        problems.append("items.parquet: processed/ differs from memo section 17")
    report = json.loads((cache_dir / "verify" / "report.json").read_text())
    failed = [check["name"] for check in report["checks"] if check.get("pass") is not True]
    if report.get("pass") is not True or failed or len(report["checks"]) != VERIFY_CHECKS:
        problems.append(f"verify/report.json: {len(report['checks'])} checks, failed {failed}, pass {report.get('pass')}")
    return problems


def in_order(frame: pd.DataFrame, ids: list[str]) -> pd.DataFrame:
    """One row per id, in the given order. A missing or repeated id stops the stage."""
    if frame["item_id"].duplicated().any() or set(frame["item_id"]) != set(ids):
        raise CacheError(f"items.parquet holds {len(frame)} rows for {len(ids)} ids, or repeats one")
    return frame.set_index("item_id").loc[list(ids)].reset_index()


class CacheReader:
    """Float16 memmaps and tables for step 04. `reads` logs every guarded read for the manifest."""

    def __init__(self, cache_dir: Path, processed: Path, memo: dict, *, list_sha256: str, hidden: int):
        self.cache_dir, self.processed, self.hidden = Path(cache_dir), Path(processed), int(hidden)
        problems = cache_problems(self.cache_dir, self.processed, memo, list_sha256)
        if problems:
            raise CacheError("; ".join(problems))
        self.splits = sorted(memo["splits"])
        self.hashed: dict[str, str] = {}
        self.reads: list[dict] = []
        self._listed = read_hash_list(self.cache_dir / "sha256.txt")
        self._aligned: set[str] = set()

    def _guard(self, split: str, columns, purpose: str) -> None:
        guard_read(split, list(columns), purpose=purpose)
        entry = {"split": split, "columns": sorted(columns), "purpose": purpose}
        if entry not in self.reads:
            self.reads.append(entry)

    def _file(self, name: str) -> Path:
        """The path of a cache file, hashed against sha256.txt when first opened."""
        path = self.cache_dir / name
        if name not in self.hashed:
            if name not in self._listed:
                raise CacheError(f"{name} is not in the cache's sha256.txt")
            digest = sha256_file(path)
            if digest != self._listed[name]:
                raise CacheError(f"{name} does not match the cache's sha256.txt")
            self.hashed[name] = digest
        return path

    def ids(self, split: str) -> list[str]:
        if split not in self.splits:
            raise CacheError(f"unknown split {split!r}")
        return read_ids(self.processed / "splits" / f"{split}.ids")

    def check_meta(self, split: str, purpose: str) -> None:
        """meta.parquet lists item_id in .ids order."""
        if split in self._aligned:
            return
        self._guard(split, ["item_id"], purpose)
        meta = pd.read_parquet(self._file(f"{split}/meta.parquet"), columns=["item_id"])
        if meta["item_id"].astype(str).tolist() != self.ids(split):
            raise CacheError(f"{split}/meta.parquet is not in .ids order")
        self._aligned.add(split)

    def _array(self, folder: str, kind: str, layer: int, rows: int) -> np.ndarray:
        name = f"{folder}/{kind}_{layer_name(layer)}.npy"
        matrix = load_rows(self._file(name).parent, kind, layer)
        if matrix.dtype != np.float16 or matrix.shape != (rows, self.hidden):
            raise CacheError(f"{name} is {matrix.dtype} {matrix.shape}, expected float16 {(rows, self.hidden)}")
        return matrix

    def vectors(self, split: str, layer: int, purpose: str) -> np.ndarray:
        """The split's last-token vectors at one layer: a read-only float16 memmap in .ids order."""
        self._guard(split, ["item_id", f"last_{layer_name(layer)}"], purpose)
        self.check_meta(split, purpose)
        return self._array(split, "last", layer, len(self.ids(split)))

    def turns(self, split: str = "heldout_A2") -> pd.DataFrame:
        """The per-turn readings' keys, checked against the split's .ids rows."""
        self._guard(split, TURN_COLUMNS, LOGITS)
        turns = pd.read_parquet(self._file(f"{split}/turns/turns.parquet"), columns=list(TURN_COLUMNS))
        ids = self.ids(split)
        rows = turns["ids_row"].to_numpy()
        if turns["reading_row"].tolist() != list(range(len(turns))):
            raise CacheError(f"{split}/turns: reading_row does not run 0 to {len(turns) - 1}")
        if len(rows) and (rows.min() < 0 or rows.max() >= len(ids)) or [ids[row] for row in rows] != turns["item_id"].astype(str).tolist():
            raise CacheError(f"{split}/turns: item_id does not match its ids_row")
        return turns

    def turn_vectors(self, layer: int, split: str = "heldout_A2") -> np.ndarray:
        """The readings' vectors at one layer, in turns.parquet order."""
        self._guard(split, [f"turn_{layer_name(layer)}"], LOGITS)
        return self._array(f"{split}/turns", "turn", layer, len(self.turns(split)))

    def table(self, split: str, columns, purpose: str = FIT) -> pd.DataFrame:
        """item_id and `columns` of items.parquet, one row per id in .ids order, under step04_fit unless told."""
        columns = ["item_id", *(column for column in columns if column != "item_id")]
        self._guard(split, columns, purpose)
        ids = self.ids(split)
        return in_order(pd.read_parquet(self.processed / "items.parquet", columns=columns, filters=[("item_id", "in", ids)]), ids)

    def token_counts(self, split: str, purpose: str = FIT) -> np.ndarray:
        self._guard(split, ["item_id", "token_count"], purpose)
        self.check_meta(split, purpose)
        return pd.read_parquet(self._file(f"{split}/meta.parquet"), columns=["token_count"])["token_count"].to_numpy(dtype=np.int64)


class LayerSource:
    """One train matrix per layer, opened when indexed, so the selection never holds all five."""

    def __init__(self, reader: CacheReader, split: str, layers):
        self.reader, self.split, self.layers = reader, split, [int(layer) for layer in layers]

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, index: int) -> np.ndarray:
        return self.reader.vectors(self.split, self.layers[index], FIT)


def float64_blocks(matrix: np.ndarray, rows: int) -> Iterator[np.ndarray]:
    """The matrix in blocks of rows, cast from float16 to float64, which is exact."""
    for start in range(0, len(matrix), rows):
        yield np.array(matrix[start : start + rows], dtype=np.float64, order="C")
