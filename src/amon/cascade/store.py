"""The thresholds store and load_thresholds (design: Outputs, The two amendments, D10, D11).

thresholds.json holds only what the same inputs always give, so a second process writes the same bytes. Each
value is stored as the shortest decimal that reads back to the same double and in hexadecimal; an infinite
value is the text "inf" or "-inf". Stages 06 and 07 read the six values only through load_thresholds.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

from amon.cache.preflight import _git, read_hash_list
from amon.cascade.config import SIX
from amon.provenance import sha256_file

FIRST_RE = re.compile(r"^prereg/amendments/\d{4}-\d{2}-\d{2}-step05\.md$")
SECOND_RE = re.compile(r"^prereg/amendments/\d{4}-\d{2}-\d{2}-step05-thresholds\.md$")
PIN_RE = re.compile(r"^([0-9a-f]{64})\s+thresholds\.json\s*$", re.M)
STORE_FILES = ("thresholds.json", "manifest.json", "checks/search.json", "checks/hull.json", "checks/determinism.json",
               "verify/report.json")


class ThresholdsError(RuntimeError):
    """The thresholds file is not the pinned one, or a store would be overwritten."""


def encode(value: float) -> dict:
    """{"decimal": shortest round-trip decimal or "inf"/"-inf", "hex": float.hex}."""
    value = float(value)
    if math.isnan(value):
        raise ThresholdsError("a threshold is NaN")
    decimal = ("inf" if value > 0 else "-inf") if math.isinf(value) else repr(value)
    return {"decimal": decimal, "hex": value.hex()}


def decode(entry: dict) -> float:
    """The double an entry names. Its two forms must agree bit for bit."""
    from_hex, from_decimal = float.fromhex(entry["hex"]), float(entry["decimal"])
    if from_hex != from_decimal or math.copysign(1.0, from_hex) != math.copysign(1.0, from_decimal):
        raise ThresholdsError(f"{entry} names two different doubles")
    return from_hex


def thresholds_bytes(payload: dict) -> bytes:
    """Canonical JSON: sorted keys, two-space indent, ASCII, one trailing newline."""
    return (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode()


def thresholds_payload(values: dict, facts: dict) -> dict:
    """The six values, encoded, beside the facts (N, group sizes, weights, k, deferral, input hashes)."""
    missing = [name for name in SIX if name not in values]
    if missing:
        raise ThresholdsError(f"missing thresholds {missing}")
    return {"thresholds": {name: encode(values[name]) for name in SIX}, **facts}


def write_thresholds(path: Path, payload: dict) -> str:
    path = Path(path)
    if path.exists():
        raise ThresholdsError(f"{path} exists; a thresholds file is never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(thresholds_bytes(payload))
    return sha256_file(path)


def read_thresholds(path: Path) -> dict:
    """The six doubles from a thresholds file."""
    payload = json.loads(Path(path).read_text())
    return {name: decode(payload["thresholds"][name]) for name in SIX}


def _store_files(store: Path) -> list[str]:
    store = Path(store)
    return sorted(name for name in (p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file()) if name != "sha256.txt")


def write_hash_list(store: Path) -> str:
    """sha256.txt over every file under the store but itself. Returns the list's own hash."""
    store = Path(store)
    (store / "sha256.txt").write_text("".join(f"{sha256_file(store / name)}  {name}\n" for name in _store_files(store)))
    return sha256_file(store / "sha256.txt")


def publish_store(scratch: Path, store: Path) -> None:
    """Move a finished store into place. It never replaces one."""
    import shutil

    store = Path(store)
    if store.exists():
        raise ThresholdsError(f"{store} exists; the thresholds store is written once")
    store.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(scratch), str(store))


def store_problems(store: Path) -> list[str]:
    """Every file of the store matches its sha256.txt, and nothing is missing or unlisted."""
    store = Path(store)
    if not (store / "sha256.txt").is_file():
        return [f"{store}/sha256.txt is missing"]
    listed = read_hash_list(store / "sha256.txt")
    present = _store_files(store)
    problems = [f"{name} is listed but missing" for name in sorted(set(listed) - set(present))]
    problems += [f"{name} is not listed" for name in sorted(set(present) - set(listed))]
    problems += [f"{name} does not match sha256.txt" for name in sorted(set(listed) & set(present)) if sha256_file(store / name) != listed[name]]
    problems += [f"{name} is missing" for name in STORE_FILES if name not in present]
    return problems


# --- the amendments --------------------------------------------------------------------------------------


def committed_amendment(repo: Path, pattern: re.Pattern, label: str) -> dict | None:
    """Path, commit and text of the one amendment at HEAD matching the pattern, or None."""
    listed = _git(["ls-tree", "-r", "--name-only", "HEAD", "--", "prereg/amendments"], repo).stdout.split("\n")
    found = [path for path in listed if pattern.match(path)]
    if not found:
        return None
    if len(found) > 1:
        raise ThresholdsError(f"more than one {label} amendment: {found}")
    commit = _git(["log", "-1", "--format=%H", "HEAD", "--", found[0]], repo).stdout.strip()
    return {"path": found[0], "commit": commit, "text": _git(["show", f"HEAD:{found[0]}"], repo).stdout}


def second_amendment(repo: Path) -> dict | None:
    """The second step 05 amendment at HEAD and its one thresholds.json pin."""
    found = committed_amendment(repo, SECOND_RE, "step05-thresholds")
    if found is None:
        return None
    pins = set(PIN_RE.findall(found["text"]))
    if len(pins) != 1:
        raise ThresholdsError(f"{found['path']} pins {len(pins)} hashes for thresholds.json, expected one")
    return {**found, "sha256": pins.pop()}


def load_thresholds(store: Path, *, repo: Path | None = None, gate: dict | None = None) -> dict:
    """The six thresholds, only when thresholds.json's SHA-256 equals the second amendment's pin at HEAD and the
    hash in configs/gate1.yaml, and the config's six values equal the file's bit for bit. Nothing else opens it."""
    from amon.config import load_config
    from amon.guard import repo_root

    repo = Path(repo or repo_root())
    gate = gate if gate is not None else load_config("gate1.yaml")
    path = Path(store) / "thresholds.json"
    amendment = second_amendment(repo)
    if amendment is None:
        raise ThresholdsError("the second step 05 amendment (<date>-step05-thresholds.md) is not committed at HEAD")
    digest = sha256_file(path)
    block = gate.get("thresholds") or {}
    if digest != amendment["sha256"]:
        raise ThresholdsError(f"thresholds.json is {digest}, {amendment['path']} pins {amendment['sha256']}")
    if str(block.get("sha256")) != digest:
        raise ThresholdsError(f"configs/gate1.yaml thresholds.sha256 is {block.get('sha256')}, the file is {digest}")
    values = read_thresholds(path)
    for name in SIX:
        have = block.get(name)
        if isinstance(have, (str, bool)) or have is None or float(have).hex() != values[name].hex():
            raise ThresholdsError(f"configs/gate1.yaml thresholds.{name} is {have!r}, the file holds {values[name]!r}")
    return values
