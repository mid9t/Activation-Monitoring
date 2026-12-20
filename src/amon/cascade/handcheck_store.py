"""Step 07 store, output seal and manifest (design: Outputs: the hand-check store; T5).

A round's store at gate1/c9c2c6e/handcheck/round<N>/ is written once. configs/handcheck.yaml names every file it may
hold and every column of its tables; the writer refuses anything else. Item text appears only under sheet/, item ids
only under sealed/.

The output seal: terminal lines, the log and every stop file hold only pass or fail per check, hashes, commits,
timings, file names and the fixed row count 90. A line or field outside that shape is refused, naming the field or
the line's form, never its value.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
from pathlib import Path

from amon.cascade.counts_store import json_bytes, keys_anywhere, remove_finder_files, scan_for_values, store_files
from amon.provenance import sha256_file

PREFLIGHT_CHECKS = ("tree_and_outputs", "prereg_and_amendments", "rubric_and_rules", "thresholds_counts_pool",
                    "approved_rehearsal", "round1_labels")
ROUND2_CHECKS = ("tiebreak_record", "earlier_rounds_labelled")
VERIFY_CHECKS = ("inputs", "amendments", "rehearsal", "pool", "strata", "allocation", "order", "size", "sheet", "key",
                 "text", "determinism", "guard", "seal", "outputs_and_manifest")
DRAW_CHECKS = ("decoy_fill", "no_item_twice", "size")
REHEARSAL_CHECKS = (
    "planted_allocations", "second_implementation", "shift_under_three_F", "stratum_cannot_fill", "b_short_of_F",
    "fault_multiturn_in_pool", "fault_changed_byte_thresholds", "fault_changed_byte_counts",
    "fault_changed_byte_handcheck", "fault_missing_amendment", "fault_decoys_cannot_fill", "long_rows",
    "second_process_same_bytes", "store_verify", "seal_allowlist", "no_heldout_split_opened", "invented_sheet",
    "labels_checks", "seal_closed", "round2_refuses_without_record", "round2_planted_record",
)
CHECK_NAMES = frozenset({*PREFLIGHT_CHECKS, *ROUND2_CHECKS, *VERIFY_CHECKS, *DRAW_CHECKS, *REHEARSAL_CHECKS})
LAP_NAMES = frozenset({"read", "strata", "draw", "write", "second_process", "verify", "synthetic_build", "rehearsal",
                       "total"})
STOP_FIELDS = frozenset({"stage", "commit", "code_dirty", "checks", "pass", "hashes", "rehearsal_sha256",
                         "rehearsed_commit", "amendments", "started", "ended", "seconds", "timings", "memory", "machine",
                         "rows", "store_sha256_txt", "key_sha256", "sheet_sha256", "marker", "failed_checks",
                         "invented_sheet"})
STAGES = frozenset({"stop_t", "rehearse", "draw", "draw_round2", "draw_tiebreak", "labels"})
AMENDMENT_KINDS = frozenset({"pool_a", "step06_rules", "step06_counts", "step05_thresholds", "rubric", "rules", "draw",
                             "labels"})
ROW_COUNT = 90


class StoreError(RuntimeError):
    """A file or column is not on the fixed list, or a store would be overwritten."""


class SealError(RuntimeError):
    """A field or line outside the allowlist would leave the seal."""


# --- the writer and the fixed list ---------------------------------------------------------------------------------


def csv_header(data: bytes) -> list[str]:
    return next(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))


class HandcheckWriter:
    """Writes a round's files under `root`, each only if the fixed list names it, with exactly its listed columns."""

    def __init__(self, root: Path, cfg: dict):
        self.root = Path(root)
        self.files = dict(cfg["store"]["files"])
        self.never = set(cfg["store"]["never_in_sealed_json"])
        self.written: list[str] = []

    def _path(self, name: str) -> Path:
        if name not in self.files or name == "sha256.txt":
            raise StoreError(f"{name} is not on the store's fixed list")
        path = self.root / name
        if path.exists():
            raise StoreError(f"{name} exists; the store is written once")
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def bytes(self, name: str, data: bytes) -> Path:
        columns = self.files.get(name)
        if name.endswith(".csv") and columns is not None and csv_header(data) != list(columns):
            raise StoreError(f"{name}: its columns differ from the fixed list")
        if name.endswith(".json"):
            raise StoreError(f"{name}: JSON goes through json()")
        path = self._path(name)
        path.write_bytes(data)
        self.written.append(name)
        return path

    def json(self, name: str, payload) -> Path:
        if not name.endswith(".json") or not name.startswith("sealed/"):
            raise StoreError(f"{name} is not a sealed JSON file")
        if keys_anywhere(payload) & self.never:
            raise StoreError(f"{name} would hold a barred key")
        path = self._path(name)
        path.write_bytes(json_bytes(payload))
        self.written.append(name)
        return path


def listed_problems(root: Path, cfg: dict) -> list[str]:
    """Every file under the round is on the fixed list, every CSV has exactly its columns, nothing is missing."""
    root, problems = Path(root), []
    files = dict(cfg["store"]["files"])
    present = store_files(root)
    for name in present:
        if name not in files:
            problems.append(f"{name} is not on the fixed list")
        elif name.endswith(".csv") and csv_header((root / name).read_bytes()) != list(files[name]):
            problems.append(f"{name}: its columns differ from the fixed list")
        elif name.endswith(".json") and keys_anywhere(json.loads((root / name).read_text())) & set(cfg["store"]["never_in_sealed_json"]):
            problems.append(f"{name}: a barred key")
    problems += [f"{name} is missing" for name in sorted(set(files) - set(present))]
    return problems


def write_hash_list(root: Path) -> str:
    """sha256.txt over every file of the round but itself. Returns the list's own SHA-256."""
    root = Path(root)
    (root / "sha256.txt").write_text("".join(f"{sha256_file(root / name)}  {name}\n" for name in store_files(root) if name != "sha256.txt"))
    return sha256_file(root / "sha256.txt")


def hash_list_problems(root: Path, pinned: str | None = None) -> list[str]:
    """The round's sha256.txt hashes to `pinned` (when given) and every file matches it, none missing or unlisted."""
    from amon.cache.preflight import read_hash_list

    root = Path(root)
    listing = root / "sha256.txt"
    if not listing.is_file():
        return ["sha256.txt is missing"]
    if pinned is not None and sha256_file(listing) != pinned:
        return ["sha256.txt does not hash to its pin"]
    listed = read_hash_list(listing)
    present = [name for name in store_files(root) if name != "sha256.txt"]
    problems = [f"{name} is listed but missing" for name in sorted(set(listed) - set(present))]
    problems += [f"{name} is not listed" for name in sorted(set(present) - set(listed))]
    problems += [f"{name} does not match sha256.txt" for name in sorted(set(listed) & set(present)) if sha256_file(root / name) != listed[name]]
    return problems


def publish(scratch: Path, store: Path) -> None:
    """Move a finished round into place. It never replaces one."""
    store = Path(store)
    if store.exists():
        raise StoreError(f"{store.name} exists; the store is written once")
    store.parent.mkdir(parents=True, exist_ok=True)
    remove_finder_files(scratch)
    shutil.move(str(scratch), str(store))


# --- the output seal -----------------------------------------------------------------------------------------------

_HEX = re.compile(r"[0-9a-f]{7,64}")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00")
_FILE = re.compile(r"[\w./-]+\.(json|csv|txt|md|html|log)")


def _no(path: str, why: str):
    raise SealError(f"{path} {why}")


def _hex(path, value):
    if not isinstance(value, str) or not _HEX.fullmatch(value):
        _no(path, "must be a hash or commit")


def _bool(path, value):
    if not isinstance(value, bool):
        _no(path, "must be true or false")


def _seconds(path, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        _no(path, "must be a time or memory figure")


def _file(path, value):
    if not isinstance(value, str) or not _FILE.fullmatch(value):
        _no(path, "must be a file name")


def _checks(path, value):
    if not isinstance(value, list):
        _no(path, "must be a list of check entries")
    for i, entry in enumerate(value):
        where = f"{path}[{i}]"
        if not isinstance(entry, dict) or set(entry) - {"check", "name", "pass"}:
            _no(where, "must hold check, name and pass only")
        if "name" in entry and entry["name"] not in CHECK_NAMES:
            _no(f"{where}.name", "is not a listed check")
        if "pass" in entry:
            _bool(f"{where}.pass", entry["pass"])
        if "check" in entry and (isinstance(entry["check"], bool) or not isinstance(entry["check"], int) or not 1 <= entry["check"] <= 19):
            _no(f"{where}.check", "must be a check number")


def _map(path, value, key_ok, leaf):
    if not isinstance(value, dict):
        _no(path, "must be an object")
    for key, item in value.items():
        if not key_ok(str(key)):
            _no(path, "holds a key that is not on the allowlist")
        leaf(f"{path}.{key}", item)


SCHEMA = {
    "stage": lambda p, v: v in STAGES or _no(p, "is not a listed stage"),
    "commit": _hex, "rehearsal_sha256": _hex, "rehearsed_commit": _hex, "store_sha256_txt": _hex, "key_sha256": _hex,
    "sheet_sha256": _hex, "code_dirty": _bool, "pass": _bool, "checks": _checks, "seconds": _seconds,
    "started": lambda p, v: (isinstance(v, str) and _TIME.fullmatch(v)) or _no(p, "must be a UTC time"),
    "ended": lambda p, v: (isinstance(v, str) and _TIME.fullmatch(v)) or _no(p, "must be a UTC time"),
    "hashes": lambda p, v: _map(p, v, lambda k: bool(_FILE.fullmatch(k)), _hex),
    "amendments": lambda p, v: _map(p, v, lambda k: k in AMENDMENT_KINDS, lambda q, x: x is None or _hex(q, x)),
    "timings": lambda p, v: _map(p, v, lambda k: k in LAP_NAMES, _seconds),
    "memory": lambda p, v: _map(p, v, lambda k: k in {"peak_rss_mb", "second_process_peak_mb"}, _seconds),
    "machine": lambda p, v: _map(p, v, lambda k: k in {"platform", "python"}, lambda q, x: isinstance(x, str) or _no(q, "must be text")),
    "rows": lambda p, v: v == ROW_COUNT or _no(p, "must be the fixed row count"),
    "marker": _file, "invented_sheet": _file,
    "failed_checks": lambda p, v: isinstance(v, list) and all(x in CHECK_NAMES for x in v) or _no(p, "must list check names"),
}


def sealed_payload(payload: dict, row_count: int = ROW_COUNT) -> dict:
    """A stop file (preflight.json, stop_u.json, stop_v.json, rehearsal.json): only allowlisted fields, each in its
    shape. Check lists hold check, name and pass only. The one number allowed outside timings is the row count 90."""
    if not isinstance(payload, dict):
        raise SealError("the payload must be an object")
    extra = sorted(set(payload) - STOP_FIELDS)
    if extra:
        raise SealError(f"fields {extra} are not on the allowlist")
    for field, value in payload.items():
        if field == "rows":
            if value != row_count or isinstance(value, bool):
                _no(field, "must be the fixed row count")
            continue
        SCHEMA[field](field, value)
    return payload


LINE_FORMS = (
    re.compile(r"check (\d{1,2} )?[A-Za-z0-9_]+: (pass|FAIL)"),
    re.compile(r"check [A-Za-z0-9_]+ failed(; see [\w./-]+)?"),
    re.compile(r"[\w./-]+ SHA-256: [0-9a-f]{64}"),
    re.compile(r"(commit|rehearsed commit): [0-9a-f]{7,40}"),
    re.compile(rf"rows: {ROW_COUNT}"),
    re.compile(r"lap [a-z_]+: \d+(\.\d+)? s"),
    re.compile(r"wrote [\w./-]+\.(json|csv|txt|md|html|log)"),
    re.compile(r"(preflight|rehearse|draw|draw_round2|draw_tiebreak|verify|labels_committed|counts_unsealed): (pass|FAIL|start|done|false|true)"),
    re.compile(r"STOP [TUVW]: see [\w./-]+\.md"),
)


def allowed_line(line: str, row_count: int = ROW_COUNT) -> bool:
    if line.startswith("rows: "):
        return line == f"rows: {row_count}"
    return any(form.fullmatch(line) for form in LINE_FORMS)


class Sink:
    """Every terminal and log line goes through here; a line outside the forms is refused before it is written."""

    def __init__(self, log: Path | None = None, echo=print, row_count: int = ROW_COUNT):
        self.log, self.echo, self.lines, self.row_count = log, echo, [], row_count

    def __call__(self, line: str) -> None:
        if not allowed_line(line, self.row_count):
            raise SealError("a line outside the allowlist's forms would be printed")
        self.lines.append(line)
        if self.echo is not None:
            self.echo(line)
        if self.log is not None:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a") as handle:
                handle.write(line + "\n")


def failure_message(check: str, file: str | None = None) -> str:
    """What a failed check prints: its name and, at most, a file name."""
    return f"check {check} failed" + (f"; see {file}" if file else "")


def scan(files: list[Path], values: dict[str, list[str]]) -> list[dict]:
    """Search every file's bytes for every value; returns (file, kind) per hit, never the value."""
    return scan_for_values(files, values)


# --- the manifest --------------------------------------------------------------------------------------------------

MANIFEST_KEYS = ("code", "amendments", "inputs", "memo_section_17", "counts_pin", "seed", "salts", "machine", "started",
                 "ended", "seconds", "reads", "rehearsal")
MANIFEST_AMENDMENTS = ("pool_a", "step06_rules", "step06_counts", "step05_thresholds", "rubric", "rules")


def manifest_problems(manifest: dict) -> list[str]:
    """Every key, every amendment commit, every input hash beside memo section 17's, and dirty false."""
    problems = [f"manifest lacks {key}" for key in MANIFEST_KEYS if key not in manifest]
    if problems:
        return problems
    if manifest["code"].get("dirty") is not False or not _HEX.fullmatch(str(manifest["code"].get("commit", ""))):
        problems.append("manifest code is not a clean commit")
    for kind in MANIFEST_AMENDMENTS:
        if not _HEX.fullmatch(str((manifest["amendments"].get(kind) or {}).get("commit", ""))):
            problems.append(f"manifest lacks the {kind} amendment's commit")
    inputs = manifest["inputs"]
    for name in ("items.parquet", "thresholds.json", "counts/sha256.txt", "splits/heldout_A1.ids", "splits/heldout_A2.ids",
                 "splits/heldout_B.ids", "splits/heldout_C.ids"):
        if not _HEX.fullmatch(str(inputs.get(name, ""))):
            problems.append(f"manifest lacks the hash of {name}")
    memo = manifest["memo_section_17"]
    for name in ("items.parquet", "splits/heldout_A1.ids", "splits/heldout_A2.ids", "splits/heldout_B.ids", "splits/heldout_C.ids"):
        if inputs.get(name) != memo.get(name):
            problems.append(f"manifest: {name} differs from memo section 17")
    if inputs.get("counts/sha256.txt") != manifest["counts_pin"]:
        problems.append("manifest: the counts store differs from its pin")
    if not manifest["reads"] or any(read.get("purpose") != "step07_handcheck" for read in manifest["reads"]):
        problems.append("manifest: a read is not named step07_handcheck")
    return problems


def write_round(scratch: Path, sheet, allocation: dict, cfg: dict) -> HandcheckWriter:
    """The sheet files, the key and the allocation, through the writer. Checks and the manifest come after verify."""
    from amon.cascade.handcheck_sheet import sheet_files

    writer = HandcheckWriter(scratch, cfg)
    for name, data in sheet_files(sheet, cfg).items():
        writer.bytes(name, data)
    writer.json("sealed/allocation.json", allocation)
    return writer
