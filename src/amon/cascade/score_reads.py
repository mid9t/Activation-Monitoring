"""Which files stage 08 opens (design: Inputs and reads; Verification check 11 and final check 6).

A process-wide audit hook records every path opened while an audit is active. An open made inside
amon.provenance.sha256_file is recorded as a hash, not a read: labels_committed and load_counts hash every file of a
pinned store (the sheet and the item tables among them) to check its pin, and nothing is read from those bytes. Verify then requires that no split,
no file under processed/, no sheet text (sample.csv, sheet.html), no item table before the seal, no handcheck/failures/
file, no step 06 rehearsal or failures folder and nothing in Ryu's labels folders but labels.csv and guess.csv was
opened. Python's own imports are left out.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

_ACTIVE: list["ReadAudit"] = []
_INSTALLED = False


def _hashing() -> bool:
    """True when the open comes from amon.provenance.sha256_file: a pin check hashes bytes and reads nothing from them."""
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_name == "sha256_file" and frame.f_globals.get("__name__") == "amon.provenance":
            return True
        frame = frame.f_back
    return False


def _hook(event: str, args) -> None:
    if event != "open" or not _ACTIVE:
        return
    path = args[0]
    if isinstance(path, int) or path is None:
        return
    kind = "hash" if _hashing() else "read"
    for audit in _ACTIVE:
        audit.opened.append((os.fsdecode(path), kind))


def _install() -> None:
    global _INSTALLED
    if not _INSTALLED:
        sys.addaudithook(_hook)
        _INSTALLED = True


class ReadAudit:
    """with ReadAudit() as audit: ... ; audit.opened lists (path, mode)."""

    def __init__(self):
        self.opened: list[tuple[str, str]] = []

    def __enter__(self):
        _install()
        _ACTIVE.append(self)
        return self

    def __exit__(self, *exc):
        _ACTIVE.remove(self)
        return False

    def paths(self, kind: str = "read") -> list[str]:
        """The files opened to read (or, with kind="hash", only to hash against a pin). Python's own files are left out."""
        return sorted({p for p, k in self.opened if k == kind and not p.endswith((".py", ".pyc", ".so", ".pth"))
                       and "__pycache__" not in p})


LABEL_FILES = ("labels.csv", "guess.csv")


def read_problems(opened: list[str], *, data_root: Path, hand_root: Path, counts_store: Path, sealed: bool = True) -> list[str]:
    """Every forbidden read, named by its kind, never by its path's values."""
    data_root, hand_root, counts_store = (Path(p).resolve() for p in (data_root, hand_root, counts_store))
    problems = set()
    for raw in opened:
        path = Path(raw).resolve()
        name = path.name
        if path.is_relative_to(data_root / "processed"):
            problems.add("a file under processed/ was opened")
        if path.suffix == ".ids" or re.fullmatch(r"(heldout|diag)_\w+\.(npy|parquet)", name):
            problems.add("a split was opened")
        if path.is_relative_to(hand_root) and path.parent.name == "sheet" and name != "labels_template.csv":
            problems.add("a sheet file other than labels_template.csv was opened")
        if path.is_relative_to(hand_root / "failures"):
            problems.add("a file under handcheck/failures/ was opened")
        if path.is_relative_to(hand_root) and re.fullmatch(r"round\d+_labels", path.parent.name) and name not in LABEL_FILES:
            problems.add("a file in a labels folder other than labels.csv or guess.csv was opened")
        reports06 = data_root / "reports" / "step06"
        if path.is_relative_to(reports06) and any(part in ("rehearsal_synthetic", "failures") or part.startswith("rehearsal")
                                                  for part in path.relative_to(reports06).parts[:-1]):
            problems.add("a step 06 rehearsal or failures file was opened")
        if sealed and path.is_relative_to(counts_store / "items"):
            problems.add("an item table was opened before the seal")
    return sorted(problems)
