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
# Every check name the stage can put in a check list (preflight, verify, and both rehearsal parts). A check list
# entry holds check, name and pass only, or a subset; any name, and any check given as a string, comes from here.
PREFLIGHT_CHECK_NAMES = ("tree_and_outputs", "prereg_and_amendments", "memo_and_config", "thresholds_and_stores", "pool",
                         "sets", "approved_rehearsal")
VERIFY_CHECK_NAMES = ("inputs", "amendments", "rehearsal", "pool", "sets", "recount", "a_against_b", "five_against_ten",
                      "parts_add_up", "intervals", "deff_and_gain", "side_results", "determinism", "guard", "outputs",
                      "seal_and_manifest")
# Part 1 runs every verify check but "rehearsal", which needs the approved rehearsal block (test_check_3_rehearsal).
STORE_CHECKS_IN_PART1 = tuple(name for name in VERIFY_CHECK_NAMES if name != "rehearsal")
SYNTHETIC_STORES = ("probe", "guard", "items", "language")
REHEARSAL_CHECK_NAMES = (
    "planted_counts", "deff_clustered", "deff_even_flagged", "deff_equal_is_one", "fault_multiturn_in_pool", "fault_b_in_pool",
    *(f"fault_changed_byte_{store}" for store in SYNTHETIC_STORES), *(f"store_{name}" for name in STORE_CHECKS_IN_PART1),
    "second_process_same_bytes", "seal_allowlist", "preflight_pool",
    "known_facts", "second_implementation", "heldout_reads_flags_only", "no_group_id_in_outputs",
)
CHECK_NAMES = frozenset({*PREFLIGHT_CHECK_NAMES, *VERIFY_CHECK_NAMES, *REHEARSAL_CHECK_NAMES})
CHECK_KEYS = ("check", "name", "pass")
MAX_CHECK_ID = 16
# Timing laps, by the names the stage gives them; a lap value is seconds.
LAP_NAMES = frozenset({"synthetic_build", "synthetic_run", "synthetic_second_process", "deff_cases", "synthetic_checks",
                       "tune_read", "tune_side", "tune_second_process", "tune_checks", "heldout_read", "counts",
                       "second_process", "verify", "synthetic_verify"})
SEAL_SPLITS = frozenset({"trainval", "tune", "pipeline", "heldout_A1", "heldout_A2", "heldout_B", "heldout_C"})
CONDITION_A_SETS = frozenset({"tune_adversarial", "A", "B", "C"})
PROJECTION_BASIS = "part 1 at the study's size with its second process and verify, plus part 2's reads"
POOL_VIEW_KEYS = ("a1_in", "a2_in", "a2_out", "a", "heldout_B_true", "heldout_C_true")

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


FINDER_FILES = (".DS_Store",)


def store_files(root: Path) -> list[str]:
    """Every file of a store, never a Finder file: a .DS_Store never enters the fixed-list check or the hash list."""
    root = Path(root)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name not in FINDER_FILES)


def remove_finder_files(root: Path) -> int:
    """Delete every .DS_Store under root (Finder writes them when a folder is browsed). Returns how many."""
    found = [p for p in Path(root).rglob("*") if p.is_file() and p.name in FINDER_FILES] if Path(root).exists() else []
    for path in found:
        path.unlink()
    return len(found)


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
    remove_finder_files(scratch)
    shutil.move(str(scratch), str(store))


# --- the scan: no message text, user_id or group_id anywhere ----------------------------------------------------


def _parquet_strings(path: Path) -> list[str]:
    """Every distinct decoded value of every column, and the file's metadata, as text."""
    import pyarrow.parquet as pq

    out = []
    meta = pq.read_metadata(path)
    out.append(str(meta.schema))
    kv = meta.metadata or {}
    out += [k.decode("utf-8", "replace") + "=" + v.decode("utf-8", "replace") for k, v in kv.items()]
    table = pq.read_table(path)
    for column in table.column_names:
        out.append(column)
        data = table.column(column)
        try:
            values = data.unique().to_pylist()
        except Exception:                  # a type without unique(): every value, as before
            values = data.to_pylist()
        out += [str(value) for value in values]
    return out


_HEX64 = re.compile(r"[0-9a-fA-F]{64}")
_HEX_RUN_TEXT = re.compile(r"[0-9a-fA-F]{64,}")
_HEX_RUN_BYTES = re.compile(rb"[0-9a-fA-F]{64,}")


class _Needles:
    """The values to look for, held in memory only. A 64-character hex value is found by taking every 64-character
    window of every run of 64 or more hex characters and looking it up in a set, so it is caught inside a longer
    string too; any other value is found by one alternation of all of them, as a plain substring search."""

    def __init__(self, values: dict[str, list[str]]):
        self.kinds = list(values)
        self.hex: dict[str, set[str]] = {}
        self.other_text: dict[str, re.Pattern | None] = {}
        self.other_bytes: dict[str, re.Pattern | None] = {}
        for kind, vals in values.items():
            vals = [v for v in dict.fromkeys(map(str, vals)) if v]
            hexed = {v for v in vals if _HEX64.fullmatch(v)}
            other = sorted((v for v in vals if v not in hexed), key=len, reverse=True)
            self.hex[kind] = hexed
            self.other_text[kind] = re.compile("|".join(map(re.escape, other))) if other else None
            self.other_bytes[kind] = re.compile(b"|".join(re.escape(v.encode()) for v in other)) if other else None

    @staticmethod
    def _windows(runs) -> set:
        found = set()
        for run in runs:
            found.update(run[i:i + 64] for i in range(len(run) - 63))
        return found

    def in_bytes(self, data: bytes) -> set[str]:
        windows = {w.decode("ascii") for w in self._windows(m.group() for m in _HEX_RUN_BYTES.finditer(data))}
        return {kind for kind in self.kinds
                if (self.hex[kind] and not windows.isdisjoint(self.hex[kind]))
                or (self.other_bytes[kind] is not None and self.other_bytes[kind].search(data))}

    def in_text(self, text: str) -> set[str]:
        windows = self._windows(m.group() for m in _HEX_RUN_TEXT.finditer(text))
        return {kind for kind in self.kinds
                if (self.hex[kind] and not windows.isdisjoint(self.hex[kind]))
                or (self.other_text[kind] is not None and self.other_text[kind].search(text))}


def scan_for_values(files: list[Path], values: dict[str, list[str]]) -> list[dict]:
    """Search each file's bytes, and each parquet file's decoded values and metadata, for every value. Returns
    (file, kind, how) for each hit, never the value. Empty strings are skipped. Values stay in memory only.

    Same results as a substring search for each value (tests/test_counts_store.py keeps that search as the
    reference); fast at the study's size, tens of thousands of ids against every file of the run."""
    needles = _Needles(values)
    hits = []
    for path in files:
        path = Path(path)
        if not path.is_file():
            continue
        in_bytes = needles.in_bytes(path.read_bytes())
        in_text = needles.in_text("\n".join(_parquet_strings(path))) if path.suffix == ".parquet" else set()
        for kind in needles.kinds:
            if kind in in_bytes:
                hits.append({"file": str(path), "kind": kind, "how": "bytes"})
            elif kind in in_text:
                hits.append({"file": str(path), "kind": kind, "how": "decoded"})
    return hits


# --- the seal ---------------------------------------------------------------------------------------------------


def check_entries(checks) -> list[dict]:
    """A check list as it may leave the seal: each entry cut to check, name and pass. Extra fields (problems, counts,
    files) are dropped here, before any stop payload is built."""
    return [{key: entry[key] for key in CHECK_KEYS if key in entry} for entry in checks]


_HEX = re.compile(r"[0-9a-f]{7,64}")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00")
_FILE = re.compile(r"[\w./-]+\.(json|npy|parquet|csv|txt|md)")
_COLUMN = re.compile(r"[a-z][a-z0-9_]*")


class _Seal:
    """Walks one stop payload against its schema. Every refusal names the path, never the value."""

    def __init__(self, kind: str):
        self.kind = kind

    def no(self, path: str, why: str):
        raise SealError(f"{self.kind}: {path} {why}")

    # --- leaves ---
    def boolean(self, path, value):
        if not isinstance(value, (bool, np.bool_)):
            self.no(path, "must be true or false")

    def whole(self, path, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            self.no(path, "must be a whole number")

    def seconds(self, path, value):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) \
                or not math.isfinite(float(value)) or value < 0:
            self.no(path, "must be a time or memory figure")

    def text(self, path, value, pattern=None, choices=None):
        if not isinstance(value, str):
            self.no(path, "must be text")
        if choices is not None and value not in choices:
            self.no(path, "is not one of the fixed values")
        if pattern is not None and not pattern.fullmatch(value):
            self.no(path, "does not have the expected form")

    def mapping(self, path, value, fields: dict, required=()):
        """fields: key -> checker(path, value). Any other key is refused."""
        if not isinstance(value, dict):
            self.no(path, "must be an object")
        extra = sorted(set(value) - set(fields))
        if extra:
            self.no(path, f"holds keys {extra} that are not on the allowlist")
        for key in required:
            if key not in value:
                self.no(path, f"lacks {key!r}")
        for key, item in value.items():
            fields[key](f"{path}.{key}", item)

    def free_map(self, path, value, key_ok, leaf):
        if not isinstance(value, dict):
            self.no(path, "must be an object")
        for key, item in value.items():
            if not key_ok(str(key)):
                self.no(path, f"holds key {str(key)!r}, which is not on the allowlist")
            leaf(f"{path}.{key}", item)

    def listing(self, path, value, leaf):
        if not isinstance(value, (list, tuple)):
            self.no(path, "must be a list")
        for i, item in enumerate(value):
            leaf(f"{path}[{i}]", item)

    # --- shapes ---
    def check_list(self, path, value):
        """A list of entries with keys check, name and pass only (or a subset)."""
        if not isinstance(value, (list, tuple)):
            self.no(path, "must be a list of check entries")
        for i, entry in enumerate(value):
            where = f"{path}[{i}]"
            if not isinstance(entry, dict):
                self.no(where, "must be a check entry")
            extra = sorted(set(entry) - set(CHECK_KEYS))
            if extra:
                self.no(where, f"holds keys {extra}; a check entry holds check, name and pass only")
            if "pass" in entry:
                self.boolean(f"{where}.pass", entry["pass"])
            if "name" in entry:
                self.text(f"{where}.name", entry["name"], choices=CHECK_NAMES)
            if "check" in entry:
                check = entry["check"]
                if isinstance(check, str):
                    self.text(f"{where}.check", check, choices=CHECK_NAMES)
                elif isinstance(check, (bool, np.bool_)) or not isinstance(check, (int, np.integer)) or not 1 <= check <= MAX_CHECK_ID:
                    self.no(f"{where}.check", f"must be a whole-number id from 1 to {MAX_CHECK_ID} or a listed name")

    def part(self, path, value):
        self.mapping(path, value, {"checks": self.check_list, "pass": self.boolean})

    def read(self, path, value):
        self.mapping(path, value, {
            "split": lambda p, v: self.text(p, v, choices=SEAL_SPLITS),
            "columns": lambda p, v: self.listing(p, v, lambda q, c: self.text(q, c, pattern=_COLUMN)),
            "purpose": lambda p, v: self.text(p, v, choices={"step06_counts"}),
        }, required=("split", "columns", "purpose"))

    def hashes(self, path, value):
        self.free_map(path, value, lambda k: bool(_FILE.fullmatch(k)), lambda p, v: self.text(p, v, pattern=_HEX))

    def laps(self, path, value):
        self.free_map(path, value, lambda k: k in LAP_NAMES, self.seconds)

    def common(self) -> dict:
        hexed = lambda p, v: self.text(p, v, pattern=_HEX)  # noqa: E731
        when = lambda p, v: self.text(p, v, pattern=_TIME)  # noqa: E731
        return {
            "stage": lambda p, v: self.text(p, v, choices={"rehearse", "run"}),
            "commit": hexed, "code_dirty": self.boolean, "pass": self.boolean, "hashes": self.hashes,
            "rehearsal_sha256": hexed, "rehearsed_commit": hexed, "rules_amendment": hexed, "pool_amendment": hexed,
            "started": when, "ended": when, "seconds": self.seconds,
            "machine": lambda p, v: self.mapping(p, v, {"platform": self.text, "python": self.text}),
        }

    def stop_q(self) -> dict:
        return {**self.common(),
                "checks": self.check_list,
                "parts": lambda p, v: self.mapping(p, v, {"synthetic": self.part, "tune_side": self.part}),
                "pool": lambda p, v: self.mapping(p, v, {key: self.whole for key in POOL_VIEW_KEYS}),
                "row_counts": lambda p, v: self.free_map(p, v, lambda k: k in SEAL_SPLITS, self.whole),
                "timings": lambda p, v: self.mapping(p, v, {"synthetic": self.laps, "tune_side": self.laps}),
                "memory": lambda p, v: self.mapping(p, v, {"peak_rss_mb": self.seconds, "second_process_peak_mb": self.seconds}),
                "projection": lambda p, v: self.mapping(p, v, {"full_run_seconds": self.seconds,
                                                               "basis": lambda q, b: self.text(q, b, choices={PROJECTION_BASIS})}),
                "reads": lambda p, v: self.listing(p, v, self.read),
                "heldout_scores_opened": self.boolean}

    def stop_r(self) -> dict:
        verdict = lambda p, v: self.mapping(p, v, {  # noqa: E731
            "set": lambda q, s: self.text(q, s, choices=CONDITION_A_SETS), "llm_lower": self.boolean}, required=("set", "llm_lower"))
        return {**self.common(),
                "condition_a_verdicts": lambda p, v: self.listing(p, v, verdict),
                "condition_a_pass": self.boolean, "verify": self.check_list, "deff_below_one": self.boolean,
                "store_sha256_txt": lambda p, v: self.text(p, v, pattern=_HEX),
                "marker": lambda p, v: self.text(p, v, pattern=re.compile(r"[\w./ -]*run_started\.json")),
                "thresholds_amendment": lambda p, v: self.text(p, v, pattern=_HEX),
                "failed_checks": lambda p, v: self.listing(p, v, lambda q, n: self.text(q, n, choices=CHECK_NAMES))}


def sealed_payload(kind: str, payload: dict) -> dict:
    """stop_q.json or stop_r.json (and rehearsal.json): every field on its allowlist, and every value at its own path
    in the shape the schema gives it. Check lists ("checks" at any depth, "verify" in stop_r) hold entries with check,
    name and pass only, names from CHECK_NAMES. A number is accepted only where the schema expects one (row_counts,
    pool, timings, memory, projection, seconds); "count", "rows" or any other key is refused everywhere else. Refusals
    name the path, never the value."""
    allowed = {"stop_q": STOP_Q_FIELDS, "stop_r": STOP_R_FIELDS}[kind]
    if not isinstance(payload, dict):
        raise SealError(f"{kind}: the payload must be an object")
    extra = sorted(set(payload) - allowed)
    if extra:
        raise SealError(f"{kind}: fields {extra} are not on the allowlist")
    cleaned = _clean(payload)
    seal = _Seal(kind)
    schema = seal.stop_q() if kind == "stop_q" else seal.stop_r()
    for field, value in cleaned.items():
        schema[field](field, value)
    return cleaned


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
