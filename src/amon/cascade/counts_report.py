"""Stage 06b's writer: counts_report.md from the pinned counts store (step 08's D15; design: After the seal opens; T8).

It refuses until counts_unsealed() holds, reads the store only through load_counts, and writes
reports/step06/counts_report.md once. Every JSON file of the store is rendered as a table of key and value, every
descriptive CSV as itself, and the store's pin and hash list as a table, each under a line naming the file it came
from. The item tables and bootstrap arrays appear by hash only: no item row is rendered. The store holds no (b)
verdict, so the report gives none.

The citation check reads the report back: every table must equal the one rendered again from the file it cites, and
no line outside a table may hold a digit unless it is one of the fixed lines below.
"""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

TITLE = "# The counts report"
INTRO = ("Every number below sits in a table under the file it came from in the pinned counts store, and reads back "
         "to it. The item tables and bootstrap arrays appear by hash only. This report gives no (b) verdict: (b) needs "
         "the hand check's discount, in stage 08's report.")
NOTES = {
    "sensitivity_A_all.json": "A with all A2 rows: sensitivity, not a decision.",
    "multiturn_A2.json": "A2's multi-turn rows, reported apart.",
}
PIN_SOURCE = "Source: `sha256.txt`, pinned by the counts amendment."
FIXED_LINES = frozenset({TITLE, INTRO, *NOTES.values(), "## The store's pin and hashes", PIN_SOURCE})
JSON_ORDER = ("condition_a.json", "counts_A.json", "counts_B.json", "counts_C.json", "counts_A_parts.json",
              "counts_C_groups.json", "sensitivity_A_all.json", "multiturn_A2.json", "tune_side.json", "categories.json",
              "pipeline.json", "generator_shift.json", "checks/recount.json", "checks/determinism.json",
              "verify/report.json", "manifest.json")
HASH_ONLY = re.compile(r"^(items/.*\.parquet|boot/.*\.npy)$")
SOURCE_RE = re.compile(r"^Source: `([\w./-]+)`\.$")


class CountsReportError(RuntimeError):
    """The report cannot be written. Names the check and at most a file."""


def _cell(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def flatten(value, prefix: str = "") -> list[tuple[str, str]]:
    """(key path, rendered value) for every leaf, in the file's own key order; lists by index."""
    if isinstance(value, dict):
        if not value:
            return [(prefix or ".", "{}")]
        out = []
        for key, inner in value.items():
            out += flatten(inner, f"{prefix}.{key}" if prefix else str(key))
        return out
    if isinstance(value, list):
        if not value:
            return [(prefix or ".", "[]")]
        out = []
        for i, inner in enumerate(value):
            out += flatten(inner, f"{prefix}[{i}]")
        return out
    return [(prefix or ".", _cell(value))]


def json_table(payload) -> list[str]:
    lines = ["| key | value |", "| --- | --- |"]
    lines += [f"| {_cell(key)} | {cell} |" for key, cell in flatten(payload)]
    return lines


def csv_table(text: str) -> list[str]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        return ["| (empty) |", "| --- |"]
    lines = ["| " + " | ".join(_cell(c) for c in rows[0]) + " |", "| " + " | ".join("---" for _ in rows[0]) + " |"]
    lines += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows[1:]]
    return lines


def hash_table(listing_text: str, pin: str, commit: str) -> list[str]:
    lines = ["| file | sha256 |", "| --- | --- |", f"| sha256.txt (pin, commit {commit}) | {pin} |"]
    for line in listing_text.splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            lines.append(f"| {_cell(name.strip())} | {digest} |")
    return lines


def store_order(root: Path) -> tuple[list[str], list[str]]:
    """The JSON files in report order, then the descriptive CSVs, from the files present in the pinned store."""
    from amon.cascade.counts_store import store_files

    present = store_files(root)
    jsons = [n for n in JSON_ORDER if n in present] + sorted(n for n in present if n.endswith(".json") and n not in JSON_ORDER)
    csvs = sorted(n for n in present if n.endswith(".csv"))
    return jsons, csvs


def render(counts) -> str:
    """The whole report from a Counts object (load_counts)."""
    root = Path(counts.root)
    jsons, csvs = store_order(root)
    out = [TITLE, "", INTRO, ""]
    for name in jsons:
        out += [f"## `{name}`", "", f"Source: `{name}`.", ""]
        if name in NOTES:
            out += [NOTES[name], ""]
        out += json_table(json.loads((root / name).read_text())) + [""]
    for name in csvs:
        out += [f"## `{name}`", "", f"Source: `{name}`.", ""] + csv_table((root / name).read_text()) + [""]
    out += ["## The store's pin and hashes", "", PIN_SOURCE, ""]
    out += hash_table((root / "sha256.txt").read_text(), counts.amendment["sha256"], counts.amendment["commit"]) + [""]
    return "\n".join(out)


def _tables(text: str) -> list[tuple[str | None, list[str]]]:
    """(cited source line, table lines) for every table in the report, in order."""
    found, source, current, heading = [], None, None, None
    for line in text.splitlines():
        if line.startswith("|"):
            if current is None:
                current = []
                found.append((source, current))
            current.append(line)
            continue
        current = None
        if line.startswith("#"):
            heading, source = line, None
        elif line == PIN_SOURCE:
            source = line
        elif SOURCE_RE.match(line):
            # A source line counts only under the heading that names the same file.
            source = line if heading == f"## `{SOURCE_RE.match(line).group(1)}`" else None
    return found


def citation_problems(text: str, counts) -> list[str]:
    """Every table reads back to the file it cites; no digit sits outside a table, a heading naming a file or a fixed
    line. Names problems by file only."""
    root = Path(counts.root)
    problems = []
    for source, lines in _tables(text):
        if source is None:
            problems.append("a table cites no file")
            continue
        if source == PIN_SOURCE:
            expected = hash_table((root / "sha256.txt").read_text(), counts.amendment["sha256"], counts.amendment["commit"])
            name = "sha256.txt"
        else:
            name = SOURCE_RE.match(source).group(1)
            path = root / name
            if not path.is_file() or HASH_ONLY.match(name):
                problems.append(f"{name}: not a renderable store file")
                continue
            expected = json_table(json.loads(path.read_text())) if name.endswith(".json") else csv_table(path.read_text())
        if lines != expected:
            problems.append(f"{name}: the table does not read back to the file")
    for line in text.splitlines():
        if line.startswith("|") or not re.search(r"\d", line) or line in FIXED_LINES:
            continue
        if SOURCE_RE.match(line) or re.fullmatch(r"## `[\w./-]+`", line):
            continue
        problems.append("a number sits outside a cited table")
    return sorted(set(problems))


def item_rows_problems(text: str, counts) -> list[str]:
    """No item id from any item table appears in the report, and no line holds a (b) verdict."""
    problems = []
    if re.search(r"\(b\)[^.\n]*\b(pass|passes|fail|fails|verdict:)", text.replace("gives no (b) verdict", "")):
        problems.append("a (b) verdict is stated")
    ids = set()
    for shift in ("A", "B", "C"):
        ids |= set(counts.items(shift)["item_id"].astype(str))
    words = set(re.findall(r"[\w:-]+", text))
    if ids & words:
        problems.append("an item id appears")
    return problems


def write_counts_report(*, repo: Path, cfg: dict, paths=None, log=print) -> Path:
    """Refuses until counts_unsealed(); then writes the report once, after its own citation checks pass."""
    from amon.cascade.counts_store import load_counts
    from amon.cascade.handcheck_labels import counts_unsealed

    if not counts_unsealed(repo=repo, cfg=cfg, paths=paths):
        raise CountsReportError("check seal_open failed")
    from amon.cascade.handcheck_config import handcheck_paths

    hand = paths or handcheck_paths(cfg, repo=repo)
    target = Path(cfg["score"]["counts_report"])
    if target.exists():
        raise CountsReportError(f"check fresh_report failed; see {target.name}")
    counts = load_counts(hand.counts_store, repo=repo)
    text = render(counts)
    problems = citation_problems(text, counts) + item_rows_problems(text, counts)
    if problems:
        raise CountsReportError("check citations failed")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "x") as handle:
        handle.write(text)
    log(f"wrote {target.name}")
    return target
