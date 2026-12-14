"""The step 04 amendment: Ryu commits it under prereg/amendments/, and step 04 only reads it."""

from __future__ import annotations

import re
from pathlib import Path

from amon.cache.preflight import PreflightError, _git

AMENDMENT_RE = re.compile(r"^prereg/amendments/\d{4}-\d{2}-\d{2}-step04\.md$")
FOLDS_PIN_RE = re.compile(r"^([0-9a-f]{64})\s+folds\.parquet\s*$", re.M)


def step04_amendment(repo: Path) -> dict | None:
    """Path, commit and folds.parquet pin of the amendment committed at HEAD, or None."""
    listed = _git(["ls-tree", "-r", "--name-only", "HEAD", "--", "prereg/amendments"], repo).stdout.split("\n")
    found = [path for path in listed if AMENDMENT_RE.match(path)]
    if not found:
        return None
    if len(found) > 1:
        raise PreflightError(f"more than one step 04 amendment: {found}")
    pins = FOLDS_PIN_RE.findall(_git(["show", f"HEAD:{found[0]}"], repo).stdout)
    if len(set(pins)) != 1:
        raise PreflightError(f"{found[0]} pins {len(set(pins))} hashes for folds.parquet, expected one")
    commit = _git(["log", "-1", "--format=%H", "HEAD", "--", found[0]], repo).stdout.strip()
    return {"path": found[0], "commit": commit, "folds_sha256": pins[0]}
