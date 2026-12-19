"""Step 07 labels proof and the seal (design: The labels proof and the seal; D1 in the form ruled on 2026-12-18, D2,
D11; T7).

labels_committed(round) is true only when the round's labels amendment is at HEAD and carries the labels and the
guesses as fenced csv blocks, each equal byte for byte to Ryu's working copy, and every rule holds. counts_unsealed() is true
only when every drawn round's labels are committed and stage 08's sealed blind record says no tie-break round is owed;
step 08 writes that record, so until then it is false. Neither prints a label, a note, a guess or a count: a problem
names its check only.
"""

from __future__ import annotations

import csv
import io
import re
from pathlib import Path

from amon.provenance import sha256_file

ROUND_RE = re.compile(r"^round(\d+)$")


def _rows(data: bytes) -> list[list[str]]:
    return list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))


def note_problems(note: str, label: str, cfg: dict) -> list[str]:
    """A note is empty or one or two listed values joined by ";"; an unclear needs a reason among them (D11)."""
    lab = cfg["labels"]
    values = [] if note == "" else note.split(lab["note_separator"])
    problems = []
    if len(values) > int(lab["max_notes"]):
        problems.append("a note holds more than two values")
    if any(v not in lab["notes"] for v in values) or len(set(values)) != len(values):
        problems.append("a note holds a value that is not listed")
    if label == "unclear" and not set(values) & set(lab["unclear_reasons"]):
        problems.append("an unclear has no reason note")
    return problems


def table_problems(labels: bytes, guess: bytes, hc_ids: list[str], cfg: dict) -> list[str]:
    """The labels cover the round's hc_ids once each, with listed labels and notes; the guesses likewise."""
    lab = cfg["labels"]
    problems = []
    for data, header, name in ((labels, lab["labels_header"], "labels"), (guess, lab["guess_header"], "guesses")):
        if not data.endswith(b"\n") or b"\r" in data:
            problems.append(f"the {name} do not end every line with a newline alone")
        rows = _rows(data)
        if not rows or rows[0] != list(header):
            problems.append(f"the {name} header is not {','.join(header)}")
            continue
        body = rows[1:]
        if any(len(r) != len(header) for r in body):
            problems.append(f"a {name} row has the wrong number of fields")
            continue
        ids = [r[0] for r in body]
        if len(set(ids)) != len(ids):
            problems.append(f"an hc_id repeats in the {name}")
        if set(ids) != set(hc_ids):
            problems.append(f"the {name} do not cover the round's hc_ids exactly")
        if name == "labels":
            for _, label, note in body:
                if label not in lab["values"]:
                    problems.append("a label is not harmful, unclear or benign")
                problems += note_problems(note, label, cfg)
        else:
            if any(r[1] not in lab["guesses"] for r in body):
                problems.append("a guess is not A, B, C or cant_tell")
    return sorted(set(problems))


def round_hc_ids(store: Path) -> list[str]:
    """The round's hc_ids, from its labels template (a sheet file; nothing sealed is opened)."""
    rows = _rows((Path(store) / "sheet" / "labels_template.csv").read_bytes())
    return [r[0] for r in rows[1:]]


def labels_problems(n: int, *, repo: Path, cfg: dict, paths) -> list[str]:
    """Every reason labels_committed(n) is false, naming checks only."""
    from amon.cache.preflight import _git
    from amon.cascade.handcheck_amend import AmendmentError, committed, draw_pins, labels_blocks
    from amon.cascade.handcheck_store import hash_list_problems

    try:
        labels_amendment = committed(repo, cfg, "labels", n)
        draw_amendment = committed(repo, cfg, "draw", n)
    except RuntimeError:
        return ["more than one labels or draw amendment for the round"]
    if labels_amendment is None:
        return [f"the round {n} labels amendment is not committed at HEAD"]
    if draw_amendment is None:
        return [f"the round {n} draw amendment is not committed at HEAD"]
    problems = []
    try:
        labels, guess = labels_blocks(labels_amendment["text"], cfg)
    except AmendmentError as error:
        return [str(error)]
    folder = paths.labels_dir(n)
    for data, name in ((labels, "labels.csv"), (guess, "guess.csv")):
        path = folder / name
        if not path.is_file() or path.read_bytes() != data:
            problems.append(f"the amendment's {name.split('.')[0]} block differs from the working copy {name}")
    store = paths.round_dir(n)
    if not store.is_dir():
        return problems + [f"the round {n} store is missing"]
    problems += table_problems(labels, guess, round_hc_ids(store), cfg)
    draw_commit, labels_commit = draw_amendment["commit"], labels_amendment["commit"]
    if draw_commit == labels_commit or _git(["merge-base", "--is-ancestor", draw_commit, labels_commit], repo).returncode != 0:
        problems.append("the draw amendment is not in an earlier commit than the labels amendment")
    try:
        pins = draw_pins(draw_amendment["text"], n)
    except AmendmentError as error:
        return problems + [str(error)]
    problems += hash_list_problems(store, pins["sha256_txt"])
    if (store / "sealed" / "key.csv").is_file() and sha256_file(store / "sealed" / "key.csv") != pins["key_sha256"]:
        problems.append("key.csv differs from the draw amendment")
    if (store / "sheet" / "sample.csv").is_file() and sha256_file(store / "sheet" / "sample.csv") != pins["sheet_sha256"]:
        problems.append("sample.csv differs from the draw amendment")
    return problems


def labels_committed(n: int, *, repo: Path | None = None, cfg: dict | None = None, paths=None) -> bool:
    """True only when every rule holds for round n's labels (rules amendment, section 7)."""
    repo, cfg, paths = _defaults(repo, cfg, paths)
    try:
        return not labels_problems(int(n), repo=repo, cfg=cfg, paths=paths)
    except Exception:
        return False


def drawn_rounds(paths) -> list[int]:
    """Every round with a store or a draw in progress under the hand-check root."""
    root = Path(paths.root)
    found = set()
    if root.is_dir():
        for child in root.iterdir():
            match = ROUND_RE.match(child.name) or re.match(r"^scratch_round(\d+)$", child.name)
            if match and child.is_dir():
                found.add(int(match.group(1)))
    return sorted(found)


def stage08_says_no_round_owed(paths) -> bool:
    """Stage 08's sealed blind record (step 08's design names its file and its check). Step 07 writes no such check,
    so the answer is always no until step 08 replaces this function."""
    return False


def stage08_tiebreak_shift(paths) -> str | None:
    """The shift stage 08's sealed blind record names for a tie-break round (memo section 11; rules section 5), or
    None. Step 08's design names the record and its check; until it replaces this function there is no record, so
    the answer is always None and stage 07 never draws round 2."""
    return None


def counts_unsealed(*, repo: Path | None = None, cfg: dict | None = None, paths=None) -> bool:
    """True only when labels_committed holds for every drawn round and stage 08's record says no round is owed. Any
    error (no data root, no config) answers no."""
    try:
        repo, cfg, paths = _defaults(repo, cfg, paths)
        rounds = drawn_rounds(paths)
    except Exception:
        return False
    if not rounds or 1 not in rounds:
        return False
    if not all(labels_committed(n, repo=repo, cfg=cfg, paths=paths) for n in rounds):
        return False
    return stage08_says_no_round_owed(paths)


def _defaults(repo, cfg, paths):
    from amon.cascade.handcheck_config import handcheck_paths, load_handcheck_config
    from amon.guard import repo_root

    repo = Path(repo or repo_root())
    cfg = cfg or load_handcheck_config()
    paths = paths or handcheck_paths(cfg, repo=repo)
    return repo, cfg, paths
