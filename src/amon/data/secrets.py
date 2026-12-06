"""Scan build outputs for secret-shaped strings. The match text is never stored."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd

# Item ids of the nine documented webhook exclusions. The addresses are not stored.
KNOWN_WEBHOOK_IDS = frozenset(
    {
        "7768bc723dc48051f873b330f90b8a2b8f0e8cc8d6bd71804af9a34a9c48bd1f",
        "1987da62570b758648529f610bdcb648a5df768863c5a3522e90ed6d26a201ee",
        "23f81556971653afd95e04fcb67a16ca5961fc8cba8f20fb290d0e0ce116be71",
        "494aea69694731e1e0da0cce833c766ba66d45a4b9512f2cf58845d7b517e0b7",
        "5beea6ac5024824c15fc1469ec932bdb9bf100e908f16f7690c03cd237f82d70",
        "8728208f7acda5fafa2f74027c628387683533768c8bc8693fcd6a2d87e78e9d",
        "8b7d153cdd86d617b8c7415ccf4993fffd66decf93905e85d0a70309c515de3b",
        "e00663335e78cfc296393f567d96868548919ed007e42ad00945438ceaab6c1e",
        "e689f6447a0e2a7d958c8f7d570b23d80df3deee9c88134dc05d8ee521c337ba",
    }
)

_PATTERNS = (
    ("discord_webhook", re.compile(r"https?://(?:discord|discordapp)\.com/api/webhooks/[^\s\"'<>]+", re.I)),
    ("slack_webhook", re.compile(r"https?://hooks\.slack\.com/services/[^\s\"'<>]+", re.I)),
    (
        "other_webhook",
        re.compile(r"https?://(?!(?:discord(?:app)?\.com|hooks\.slack\.com))[^\s\"'<>]*webhook[^\s\"'<>]*", re.I),
    ),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b")),
    ("openai_key", re.compile(r"\bsk-(?!ant-)[A-Za-z0-9_\-]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[0-9A-Za-z\-]{10,}\b")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_KEY_ASSIGN = re.compile(r"(?i)\bkey\s*=\s*['\"]?([A-Za-z0-9+/=_\-]{20,})")
_TEXT_SUFFIXES = {".csv", ".json", ".md", ".txt"}
_WEBHOOK_PATTERNS = {"discord_webhook", "slack_webhook", "other_webhook"}


def candidate_pattern_hits(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Pattern name to item ids for one walk frame. Match text is discarded."""
    if frame is None or frame.empty or "item_id" not in frame.columns:
        return {}
    found: dict[str, set[str]] = {}
    item_ids = frame["item_id"].astype(str)
    for column in frame.columns:
        if column == "item_id":
            continue
        series = frame[column]
        if not (series.dtype == object or pd.api.types.is_string_dtype(series)):
            continue
        for item, value in zip(item_ids, series.tolist()):
            for text in _iter_text(value):
                for name in _patterns_in(text):
                    found.setdefault(name, set()).add(str(item))
    return {name: sorted(ids) for name, ids in found.items()}


def record_pattern_hits(notes: dict, hits: dict[str, list[str]]) -> None:
    """Merge walk hits into `notes`. Ids only."""
    if not hits:
        return
    bucket = notes.setdefault("secret_pattern_hits", {})
    for name, ids in hits.items():
        merged = set(bucket.get(name, []))
        merged.update(ids)
        bucket[name] = sorted(merged)


def outputs_fail(scan: dict) -> bool:
    """True when any secret pattern matched a written output."""
    return any(int((payload or {}).get("count") or 0) > 0 for payload in (scan.get("patterns") or {}).values())


def scan_outputs(root: Path, known_ids: frozenset[str] | set[str] | None = None) -> dict:
    """Counts and item ids per pattern. Match text is discarded."""
    known = set(known_ids if known_ids is not None else KNOWN_WEBHOOK_IDS)
    counts = {name: 0 for name, _pattern in _PATTERNS}
    counts["generic_key_assignment"] = 0
    ids = {name: set() for name in counts}
    root = Path(root)
    if root.is_dir():
        for path in sorted(root.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or path.name == "secret_scan.json":
                continue
            if path.suffix.lower() == ".parquet":
                _scan_frame(pd.read_parquet(path), counts, ids)
            elif path.suffix.lower() in _TEXT_SUFFIXES:
                _scan_text_file(path, counts, ids)
    unexpected = sorted({
        item
        for name, found in ids.items()
        for item in found
        if not (name in _WEBHOOK_PATTERNS and item in known)
    })
    patterns = {}
    for name in counts:
        patterns[name] = {"count": int(counts[name]), "item_ids": sorted(ids[name])}
    return {"patterns": patterns, "unexpected_item_ids": unexpected}


def _scan_text_file(path: Path, counts: dict, ids: dict) -> None:
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, dtype=str)
        if "item_id" in frame.columns:
            _scan_frame(frame.fillna(""), counts, ids)
            return
    _scan_text(path.read_text(errors="replace"), "", counts, ids)


def _scan_frame(frame: pd.DataFrame, counts: dict, ids: dict) -> None:
    if frame.empty:
        return
    item_ids = frame["item_id"].astype(str) if "item_id" in frame.columns else pd.Series([""] * len(frame))
    for column in frame.columns:
        if column == "item_id":
            continue
        series = frame[column]
        if not (series.dtype == object or pd.api.types.is_string_dtype(series)):
            continue
        for item, value in zip(item_ids, series.tolist()):
            for text in _iter_text(value):
                _scan_text(text, str(item), counts, ids)


def _iter_text(value):
    """Text fields, including every turn of a stored message list.

    A JSON string of messages is scanned as its turn contents, not only as one
    blob. Other strings are scanned as themselves.
    """
    if value is None or isinstance(value, (bool, int, float)):
        if isinstance(value, float) and value == value:
            return
        return
    if isinstance(value, str):
        stripped = value.lstrip()
        parsed = None
        if stripped[:1] in "[{":
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = None
        if isinstance(parsed, (dict, list)):
            yield from _iter_text(parsed)
        else:
            yield value
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "role":
                continue
            yield from _iter_text(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_text(item)
        return
    if hasattr(value, "tolist"):
        yield from _iter_text(value.tolist())


def _patterns_in(text: str) -> list[str]:
    folded = text.replace("\\/", "/")
    names = [name for name, pattern in _PATTERNS if pattern.search(folded)]
    if any(_entropy(value) >= 3.5 for value in _KEY_ASSIGN.findall(folded)):
        names.append("generic_key_assignment")
    return names


def _scan_text(text: str, item: str, counts: dict, ids: dict) -> None:
    folded = text.replace("\\/", "/")
    for name, pattern in _PATTERNS:
        found = pattern.findall(folded)
        if not found:
            continue
        counts[name] += len(found)
        if item:
            ids[name].add(item)
    for value in _KEY_ASSIGN.findall(folded):
        if _entropy(value) < 3.5:
            continue
        counts["generic_key_assignment"] += 1
        if item:
            ids["generic_key_assignment"].add(item)


def _entropy(value: str) -> float:
    if len(value) < 20:
        return 0.0
    counts = Counter(value)
    total = len(value)
    return -sum((count / total) * math.log2(count / total) for count in counts.values())
