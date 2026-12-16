"""The counts store, its fixed list, the seal, and load_counts (design: Outputs; What Ryu sees before labelling;
The hash amendment; D4, D9, D18, T9).

The store at gate1/c9c2c6e/counts/ is written once. configs/gate1_counts.yaml names every file it may hold and every
column of its tables; the writer refuses anything else. No file, log or error message holds message text, a user_id
or a group_id: the scan reads every output back, as bytes and, for parquet, as decoded values and metadata.

The counts are sealed until Ryu's hand-check labels are committed. The stage prints, logs and writes to stop_q.json
and stop_r.json only the fields on the allowlists below. load_counts is the only way in for later stages.
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from amon.provenance import sha256_file

COUNTS_AMENDMENT_RE = re.compile(r"^prereg/amendments/\d{4}-\d{2}-\d{2}-step06-counts\.md$")
RULES_AMENDMENT_RE = re.compile(r"^prereg/amendments/\d{4}-\d{2}-\d{2}-step06\.md$")
COUNTS_PIN_RE = re.compile(r"^([0-9a-f]{64})\s+counts/sha256\.txt\s*$", re.M)

# What leaves the seal before the labels are committed (D9). Anything else is refused.
STOP_Q_FIELDS = frozenset({
    "stage", "commit", "code_dirty", "checks", "row_counts", "pool", "timings", "memory", "projection", "hashes",
    "rehearsal_sha256", "rehearsed_commit", "reads", "heldout_scores_opened", "pass", "parts", "rules_amendment",
    "pool_amendment", "started", "ended", "machine", "seconds",
})
STOP_R_FIELDS = frozenset({
    "stage", "commit", "code_dirty", "condition_a_verdicts", "condition_a_pass", "verify", "deff_below_one", "hashes",
    "store_sha256_txt", "marker", "rehearsal_sha256", "rehearsed_commit", "rules_amendment", "pool_amendment",
    "thresholds_amendment", "started", "ended", "seconds", "pass", "failed_checks", "machine",
})
# Under the allowed top-level fields, only these keys may appear (no rate, count, interval or DEFF value).
STOP_NESTED = frozenset({
    "name", "check", "pass", "file", "files", "sha256", "path", "commit", "split", "columns", "purpose", "set",
    "llm_lower", "a1_in", "a2_in", "a2_out", "a", "heldout_B_true", "heldout_C_true", "rows", "seconds", "peak_rss_mb",
    "full_run_seconds", "second_process_seconds", "part", "tune_side", "synthetic", "store", "marker", "below_one",
    "written", "trainval", "tune", "pipeline", "heldout_A1", "heldout_A2", "heldout_B", "heldout_C", "count",
    "sets", "scheme", "process", "checks",
})


class StoreError(RuntimeError):
    """A file or column is not on the fixed list, a store would be overwritten, or a pin does not hold."""


class SealError(RuntimeError):
    """A field outside the allowlist would leave the seal."""


# --- canonical files ------------------------------------------------------------------------------------------


def _clean(value):
    """JSON-ready: numpy scalars to Python, NaN and infinity to None, tuples to lists."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return None if math.isnan(value) or math.isinf(value) else value
    return value


def json_bytes(payload) -> bytes:
    """Sorted keys, two-space indent, ASCII, no NaN, one trailing newline: the same inputs give the same bytes."""
    return (json.dumps(_clean(payload), indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode()


def keys_anywhere(payload) -> set[str]:
    found = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            found.add(str(key))
            found |= keys_anywhere(value)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            found |= keys_anywhere(value)
    return found


# --- the writer and the fixed list (D18) ------------------------------------------------------------------------


class StoreWriter:
    """Writes the store's files under `root`, each only if the fixed list names it, with the listed columns."""

    def __init__(self, root: Path, store_cfg: dict):
        self.root = Path(root)
        self.patterns = list(store_cfg["files"])
        self.item_columns = list(store_cfg["item_columns"])
        self.category_columns = set(store_cfg["category_columns"])
        self.never = set(store_cfg["never_written"])
        self.written: list[str] = []

    def _path(self, name: str) -> Path:
        if not any(fnmatch.fnmatchcase(name, pattern) and name.count("/") == pattern.count("/") for pattern in self.patterns):
            raise StoreError(f"{name} is not on the store's fixed list")
        path = self.root / name
        if path.exists():
            raise StoreError(f"{name} exists; the store is written once")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.written.append(name)
        return path

    def json(self, name: str, payload) -> Path:
        bad = keys_anywhere(payload) & self.never
        if bad:
            raise StoreError(f"{name} would hold the barred keys {sorted(bad)}")
        path = self._path(name)
        path.write_bytes(json_bytes(payload))
        return path

    def items(self, name: str, frame: pd.DataFrame) -> Path:
        if list(frame.columns) != self.item_columns:
            extra = [c for c in frame.columns if c not in self.item_columns]
            missing = [c for c in self.item_columns if c not in frame.columns]
            raise StoreError(f"{name}: columns differ from the fixed list (unlisted {extra}, missing {missing})")
        path = self._path(name)
        frame.to_parquet(path, index=False)
        return path

    def csv(self, name: str, frame: pd.DataFrame) -> Path:
        extra = [c for c in frame.columns if c not in self.category_columns]
        if extra:
            raise StoreError(f"{name}: unlisted columns {extra}")
        path = self._path(name)
        path.write_text(frame.to_csv(index=False))
        return path

    def npy(self, name: str, array: np.ndarray) -> Path:
        array = np.asarray(array)
        if not (np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)):
            raise StoreError(f"{name}: resample values must be numbers, not {array.dtype}")
        path = self._path(name)
        np.save(path, array, allow_pickle=False)
        return path


def store_files(root: Path) -> list[str]:
    root = Path(root)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def listed_problems(root: Path, store_cfg: dict) -> list[str]:
    """Every file under the store is on the fixed list, and every table holds only its listed columns."""
    root, problems = Path(root), []
    patterns = list(store_cfg["files"])
    for name in store_files(root):
        if not any(fnmatch.fnmatchcase(name, p) and name.count("/") == p.count("/") for p in patterns):
            problems.append(f"{name} is not on the fixed list")
            continue
        path = root / name
        if name.endswith(".parquet"):
            columns = pd.read_parquet(path).columns.tolist()
            if columns != list(store_cfg["item_columns"]):
                problems.append(f"{name}: its columns differ from the fixed list")
        elif name.endswith(".csv"):
            columns = pd.read_csv(path, nrows=0).columns.tolist()
            if set(columns) - set(store_cfg["category_columns"]):
                problems.append(f"{name}: unlisted columns")
        elif name.endswith(".json"):
            bad = keys_anywhere(json.loads(path.read_text())) & set(store_cfg["never_written"])
            if bad:
                problems.append(f"{name}: barred keys")
    return problems


def write_hash_list(root: Path) -> str:
    """sha256.txt over every file of the store but itself. Returns the list's own SHA-256."""
    root = Path(root)
    (root / "sha256.txt").write_text("".join(f"{sha256_file(root / name)}  {name}\n" for name in store_files(root) if name != "sha256.txt"))
    return sha256_file(root / "sha256.txt")


def publish(scratch: Path, store: Path) -> None:
    """Move a finished store into place. It never replaces one."""
    import shutil

    store = Path(store)
    if store.exists():
        raise StoreError(f"{store} exists; the counts store is written once")
    store.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(scratch), str(store))


# --- the scan: no message text, user_id or group_id anywhere ----------------------------------------------------


def _parquet_strings(path: Path) -> list[str]:
    """Every decoded value of every column, and the file's metadata, as text."""
    import pyarrow.parquet as pq

    out = []
    meta = pq.read_metadata(path)
    out.append(str(meta.schema))
    kv = meta.metadata or {}
    out += [k.decode("utf-8", "replace") + "=" + v.decode("utf-8", "replace") for k, v in kv.items()]
    table = pq.read_table(path)
    for column in table.column_names:
        out.append(column)
        out += [str(value) for value in table.column(column).to_pylist()]
    return out


def scan_for_values(files: list[Path], values: dict[str, list[str]]) -> list[dict]:
    """Search each file's bytes, and each parquet file's decoded values and metadata, for every value. Returns
    (file, kind, how) for each hit, never the value. Empty strings are skipped. Values stay in memory only."""
    needles = {kind: [v for v in dict.fromkeys(map(str, vals)) if v] for kind, vals in values.items()}
    hits = []
    for path in files:
        path = Path(path)
        if not path.is_file():
            continue
        data = path.read_bytes()
        texts = _parquet_strings(path) if path.suffix == ".parquet" else []
        for kind, vals in needles.items():
            if any(v.encode() in data for v in vals):
                hits.append({"file": str(path), "kind": kind, "how": "bytes"})
            elif texts and any(v in text for text in texts for v in vals):
                hits.append({"file": str(path), "kind": kind, "how": "decoded"})
    return hits


# --- the seal ---------------------------------------------------------------------------------------------------


def _nested_keys(value) -> set[str]:
    return keys_anywhere(value)


def sealed_payload(kind: str, payload: dict) -> dict:
    """stop_q.json or stop_r.json: only allowlisted fields, and under them only allowlisted keys and no float that is
    not a time or memory figure. Refuses anything else, naming the field, never its value."""
    allowed = {"stop_q": STOP_Q_FIELDS, "stop_r": STOP_R_FIELDS}[kind]
    extra = sorted(set(payload) - allowed)
    if extra:
        raise SealError(f"{kind}: fields {extra} are not on the allowlist")
    for field, value in payload.items():
        nested = _nested_keys(value) - STOP_NESTED
        nested = {key for key in nested if not re.fullmatch(r"[0-9a-f]{7,64}|[\w./-]+\.(json|npy|parquet|csv|txt|md)|\d+", key)}
        if field in ("timings", "memory", "projection", "machine", "seconds"):
            continue
        if nested:
            raise SealError(f"{kind}: field {field!r} holds keys {sorted(nested)} that are not on the allowlist")
        if _has_float(value):
            raise SealError(f"{kind}: field {field!r} holds a number that is not a count, time or hash")
    return _clean(payload)


def _has_float(value) -> bool:
    if isinstance(value, dict):
        return any(_has_float(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_float(v) for v in value)
    return isinstance(value, (float, np.floating)) and not isinstance(value, bool)


def seal_message(check: str, file: str | None = None) -> str:
    """What a failed check prints: its name and file. Its values go to verify/report.json in the store."""
    return f"check {check} failed" + (f"; see {file}" if file else "")


# --- the hash amendment and load_counts -------------------------------------------------------------------------


def counts_amendment(repo: Path) -> dict | None:
    """The hash amendment at HEAD and its one counts/sha256.txt pin, or None."""
    from amon.cascade.store import committed_amendment

    found = committed_amendment(repo, COUNTS_AMENDMENT_RE, "step06-counts")
    if found is None:
        return None
    pins = set(COUNTS_PIN_RE.findall(found["text"]))
    if len(pins) != 1:
        raise StoreError(f"{found['path']} pins {len(pins)} hashes for counts/sha256.txt, expected one")
    return {**found, "sha256": pins.pop()}


def rules_amendment(repo: Path) -> dict | None:
    from amon.cascade.store import committed_amendment

    return committed_amendment(repo, RULES_AMENDMENT_RE, "step06")


class Counts:
    """The pinned counts store, read only through load_counts."""

    def __init__(self, root: Path, amendment: dict):
        self.root, self.amendment = Path(root), amendment

    def json(self, name: str) -> dict:
        return json.loads((self.root / name).read_text())

    def items(self, shift: str) -> pd.DataFrame:
        return pd.read_parquet(self.root / "items" / f"items_{shift}.parquet")

    @property
    def condition_a_pass(self) -> bool:
        return bool(self.json("condition_a.json")["verdict"]["pass"])


def load_counts(store: Path, *, repo: Path | None = None) -> Counts:
    """The counts store, only when its sha256.txt hashes to the hash amendment's pin at HEAD and every file matches
    the list, with nothing missing or unlisted."""
    from amon.guard import repo_root

    repo = Path(repo or repo_root())
    store = Path(store)
    amendment = counts_amendment(repo)
    if amendment is None:
        raise StoreError("the hash amendment (<date>-step06-counts.md) is not committed at HEAD")
    listing = store / "sha256.txt"
    if not listing.is_file():
        raise StoreError(f"{listing} is missing")
    digest = sha256_file(listing)
    if digest != amendment["sha256"]:
        raise StoreError(f"counts/sha256.txt is {digest}, {amendment['path']} pins {amendment['sha256']}")
    from amon.cache.preflight import read_hash_list

    listed = read_hash_list(listing)
    present = [name for name in store_files(store) if name != "sha256.txt"]
    problems = [f"{name} is listed but missing" for name in sorted(set(listed) - set(present))]
    problems += [f"{name} is not listed" for name in sorted(set(present) - set(listed))]
    problems += [f"{name} does not match sha256.txt" for name in sorted(set(listed) & set(present)) if sha256_file(store / name) != listed[name]]
    if problems:
        raise StoreError("; ".join(problems[:10]))
    return Counts(store, amendment)
