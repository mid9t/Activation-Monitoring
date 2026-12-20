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


# --- step 08's input readers (step 08 design: Inputs and reads; D3; T2) ------------------------------------------------


class SealedReadError(RuntimeError):
    """A step 08 reader refused. The message names the check only, never a value."""


def _committed_or_refuse(n: int, repo, cfg, paths):
    repo, cfg, paths = _defaults(repo, cfg, paths)
    try:
        problems = labels_problems(int(n), repo=repo, cfg=cfg, paths=paths)
    except Exception:
        problems = ["labels_committed raised"]
    if problems:
        raise SealedReadError(f"labels_committed({int(n)}) is false")
    return repo, cfg, paths


def committed_key(n: int, *, repo: Path | None = None, cfg: dict | None = None, paths=None) -> dict:
    """Round n's sealed key.csv and allocation.json, opened only when labels_committed(n) holds and the bytes read hash
    to the draw amendment's pins (the key to its own pin, the allocation to the store's pinned hash list). Returns
    {"rows": [dict per key row], "allocation": dict, "key_sha256", "store_sha256_txt", "draw_commit"}. Nothing is
    printed; a refusal names its check only."""
    import hashlib
    import json

    from amon.cache.preflight import read_hash_list
    from amon.cascade.handcheck_amend import committed, draw_pins

    repo, cfg, paths = _committed_or_refuse(n, repo, cfg, paths)
    draw = committed(repo, cfg, "draw", n)
    pins = draw_pins(draw["text"], n)
    store = paths.round_dir(n)
    listing = (store / "sha256.txt").read_bytes()
    if hashlib.sha256(listing).hexdigest() != pins["sha256_txt"]:
        raise SealedReadError(f"round {int(n)} sha256.txt differs from its pin")
    data = (store / "sealed" / "key.csv").read_bytes()
    if hashlib.sha256(data).hexdigest() != pins["key_sha256"]:
        raise SealedReadError(f"round {int(n)} key.csv differs from its pin")
    alloc_bytes = (store / "sealed" / "allocation.json").read_bytes()
    if hashlib.sha256(alloc_bytes).hexdigest() != read_hash_list(store / "sha256.txt").get("sealed/allocation.json"):
        raise SealedReadError(f"round {int(n)} allocation.json differs from its hash list")
    rows = _rows(data)
    if not rows or rows[0] != list(cfg["store"]["files"]["sealed/key.csv"]):
        raise SealedReadError(f"round {int(n)} key.csv has an unexpected header")
    header = rows[0]
    if any(len(r) != len(header) for r in rows[1:]):
        raise SealedReadError(f"round {int(n)} key.csv has a row of the wrong width")
    return {"rows": [dict(zip(header, r)) for r in rows[1:]], "allocation": json.loads(alloc_bytes),
            "key_sha256": pins["key_sha256"], "store_sha256_txt": pins["sha256_txt"], "draw_commit": draw["commit"],
            "sheet_sha256": pins["sheet_sha256"]}


def committed_labels(n: int, *, repo: Path | None = None, cfg: dict | None = None, paths=None) -> dict:
    """Round n's labels and guesses, from the labels amendment's two csv blocks at HEAD, only when labels_committed(n)
    holds. Returns {"labels": [{hc_id, label, note}], "guesses": [{hc_id, guess}], "labels_sha256", "guess_sha256",
    "commit"}. Nothing is printed."""
    import hashlib

    from amon.cascade.handcheck_amend import committed, labels_blocks

    repo, cfg, paths = _committed_or_refuse(n, repo, cfg, paths)
    found = committed(repo, cfg, "labels", n)
    labels, guess = labels_blocks(found["text"], cfg)
    out = {}
    for data, key in ((labels, "labels"), (guess, "guesses")):
        rows = _rows(data)
        out[key] = [dict(zip(rows[0], r)) for r in rows[1:]]
    return {**out, "labels_sha256": hashlib.sha256(labels).hexdigest(), "guess_sha256": hashlib.sha256(guess).hexdigest(),
            "commit": found["commit"], "path": found["path"]}


# --- step 08's pinned blind records (step 08 design: The two readers; D2, D3) ---------------------------------------

BLIND_RE = re.compile(r"^blind(\d+)$")
DOUBT = object()


def score_root(paths) -> Path:
    """handcheck/score/, beside the rounds (configs/handcheck.yaml score.output_root)."""
    return Path(paths.root) / "score"


def pinned_record(k: int, *, repo: Path, cfg: dict, paths):
    """blind<k>, only when exactly one <date>-step08-blind<k>.md is at HEAD, the record's sha256.txt hashes to its pin
    and every file matches the list. Returns {"k", "score", "inputs", "answer", "pin_commit", "pin_path"}, None when no
    pin is committed, or DOUBT when a pin is committed and anything does not hold."""
    import json

    from amon.cascade.handcheck_store import hash_list_problems
    from amon.cascade.score_amend import ScoreAmendmentError, blind_pin, committed08

    try:
        found = committed08(repo, cfg, "blind", k)
    except RuntimeError:
        return DOUBT
    if found is None:
        return None
    record = score_root(paths) / f"blind{int(k)}"
    try:
        pin = blind_pin(found["text"], k)
    except ScoreAmendmentError:
        return DOUBT
    if not record.is_dir() or hash_list_problems(record, pin):
        return DOUBT
    try:
        loaded = {name: json.loads((record / rel).read_text())
                  for name, rel in (("score", "sealed/score.json"), ("inputs", "sealed/inputs.json"), ("answer", "answer.json"))}
    except (OSError, ValueError):
        return DOUBT
    return {"k": int(k), **loaded, "pin_commit": found["commit"], "pin_path": found["path"]}


def latest_pinned(*, repo: Path, cfg: dict, paths):
    """The pinned record with the highest k, or None. A committed pin that does not hold answers DOUBT. Unpinned
    records are ignored."""
    from amon.cascade.score_config import max_round

    for k in range(max_round(cfg), 0, -1):
        found = pinned_record(k, repo=repo, cfg=cfg, paths=paths)
        if found is not None:
            return found
    return None


def record_problems(record: dict, *, repo: Path, cfg: dict, paths) -> list[str]:
    """The record covers every drawn round, and each round's labels-amendment commit and key hash equal the committed
    ones now. Names checks only."""
    from amon.cascade.handcheck_amend import committed

    covered = [int(n) for n in record["inputs"]["rounds_covered"]]
    problems = [] if covered == drawn_rounds(paths) else ["the record does not cover every drawn round"]
    for n in covered:
        entry = record["inputs"]["rounds"][str(n)]
        if not labels_committed(n, repo=repo, cfg=cfg, paths=paths):
            problems.append(f"round {n}: labels_committed is false")
            continue
        if (committed(repo, cfg, "labels", n) or {}).get("commit") != entry["labels_commit"]:
            problems.append(f"round {n}: the labels amendment changed since the record")
        if sha256_file(paths.round_dir(n) / "sealed" / "key.csv") != entry["key_sha256"]:
            problems.append(f"round {n}: the key differs from the record's")
    return problems


def _valid_latest(repo, cfg, paths):
    record = latest_pinned(repo=repo, cfg=cfg, paths=paths)
    if record is None or record is DOUBT or record_problems(record, repo=repo, cfg=cfg, paths=paths):
        return None
    return record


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


def stage08_says_no_round_owed(paths, *, repo: Path | None = None, cfg: dict | None = None) -> bool:
    """True only when the latest blind record is pinned by exactly one amendment at HEAD and hashes to it, covers every
    drawn round, matches each round's committed labels amendment and key, and owes no round (step 08's D3). Any doubt
    answers False; it never raises."""
    try:
        repo, cfg, paths = _defaults(repo, cfg, paths)
        record = _valid_latest(repo, cfg, paths)
        return record is not None and record["score"]["owed"] == []
    except Exception:
        return False


def stage08_tiebreak_shift(paths, *, repo: Path | None = None, cfg: dict | None = None) -> str | None:
    """Under the same checks, the first shift the latest pinned record owes a round, in the order A, B, C, that has
    no round yet, while that round is undrawn; otherwise None (memo section 11; step 08's D3, D8). Never raises."""
    try:
        repo, cfg, paths = _defaults(repo, cfg, paths)
        record = _valid_latest(repo, cfg, paths)
        if record is None or record["answer"]["kill_criterion_2_fires"]:
            return None
        from amon.cascade.score_config import max_round

        covered = [int(n) for n in record["inputs"]["rounds_covered"]]
        nxt = max(covered) + 1
        if nxt > max_round(cfg) or nxt in drawn_rounds(paths):
            return None
        had = set(record["score"]["round_shifts"].values())
        order = list(cfg["score"]["tiebreak_order"])
        owed = [s for s in order if s in record["score"]["owed"] and s not in had]
        return owed[0] if owed else None
    except Exception:
        return None


def tiebreak_round_number(paths, *, repo: Path | None = None, cfg: dict | None = None) -> int | None:
    """The round a tie-break draw writes: the latest pinned record's rounds covered, plus one, when a shift is named.
    No argument can set it (step 08's D8)."""
    try:
        repo, cfg, paths = _defaults(repo, cfg, paths)
        if stage08_tiebreak_shift(paths, repo=repo, cfg=cfg) is None:
            return None
        record = _valid_latest(repo, cfg, paths)
        return max(int(n) for n in record["inputs"]["rounds_covered"]) + 1
    except Exception:
        return None


def kill2_cleared(paths, *, repo: Path | None = None, cfg: dict | None = None) -> bool:
    """True when the latest pinned record says kill criterion 2 does not fire, or when exactly one exit amendment
    (<date>-relabel-route.md or <date>-kill2-decision.md) is committed at HEAD in a later commit than that record's
    pin (step 08's D9, amending step 07 rules section 8). Never raises."""
    try:
        from amon.cache.preflight import _git
        from amon.cascade.score_amend import committed08

        repo, cfg, paths = _defaults(repo, cfg, paths)
        record = _valid_latest(repo, cfg, paths)
        if record is None:
            return False
        if record["answer"]["kill_criterion_2_fires"] is False:
            return True
        exits = [committed08(repo, cfg, name) for name in cfg["score"]["amendments"]["exits"]]
        exits = [e for e in exits if e is not None]
        if len(exits) != 1:
            return False
        later = exits[0]["commit"]
        return later != record["pin_commit"] and _git(["merge-base", "--is-ancestor", record["pin_commit"], later],
                                                      repo).returncode == 0
    except Exception:
        return False


def counts_unsealed(*, repo: Path | None = None, cfg: dict | None = None, paths=None) -> bool:
    """True only when labels_committed holds for every drawn round, stage 08's pinned record says no round is owed,
    and kill2_cleared holds (step 08's D9). Any error (no data root, no config) answers no."""
    try:
        repo, cfg, paths = _defaults(repo, cfg, paths)
        rounds = drawn_rounds(paths)
    except Exception:
        return False
    if not rounds or 1 not in rounds:
        return False
    if not all(labels_committed(n, repo=repo, cfg=cfg, paths=paths) for n in rounds):
        return False
    if not stage08_says_no_round_owed(paths, repo=repo, cfg=cfg):
        return False
    return kill2_cleared(paths, repo=repo, cfg=cfg)


def _defaults(repo, cfg, paths):
    from amon.cascade.handcheck_config import handcheck_paths, load_handcheck_config
    from amon.guard import repo_root

    repo = Path(repo or repo_root())
    cfg = cfg or load_handcheck_config()
    paths = paths or handcheck_paths(cfg, repo=repo)
    return repo, cfg, paths
