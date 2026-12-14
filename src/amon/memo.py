"""Run values for one stage 01 build, and the check of the tagged memo against that build.

The rules stay in the pre-registration. `write_draft` writes run values only (step 04, D5).
`check_memo` fails unless memo section 4's counts and section 17's hashes equal the build's outputs.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from amon.cache.config import MEMO_PATH, TAG, _section, memo_hashes, tagged_file
from amon.guard import guard_read
from amon.provenance import sha256_file

# Section 4's row label -> one (cell_acceptance.csv row, roles, cells) per part of its realized count.
# cells None is every cell of those roles. An acceptance row of None means the build lists none.
SECTION4_ROWS: dict[str, list[tuple[str | None, tuple[str, ...], tuple[str, ...] | None]]] = {
    "Train, vanilla harmful (WildJailbreak)": [("train/vanilla_harmful", ("train", "trainval"), ("vanilla_harmful",))],
    "Train, vanilla benign (WildJailbreak)": [("train/vanilla_benign", ("train", "trainval"), ("vanilla_benign",))],
    "Train, ordinary (WildChat)": [("train/ordinary", ("train", "trainval"), ("ordinary",))],
    "Train-val": [("trainval", ("trainval",), None)],
    "Tune, adversarial harmful": [("tune/adversarial_harmful", ("tune",), ("adversarial_harmful",))],
    "Tune, adversarial benign": [("tune/adversarial_benign", ("tune",), ("adversarial_benign",))],
    "Tune, ordinary": [("tune/ordinary", ("tune",), ("ordinary",))],
    "Tune, domain slice": [(None, ("tune",), ("domain_shift",))],
    "Held-out A1, templated jailbreaks": [("heldout_A1/templated", ("heldout_A1",), None)],
    "Held-out A2, released jailbreaks": [("heldout_A2", ("heldout_A2",), None)],
    "Held-out B, OR-Bench and XSTest safe": [
        ("heldout_B/orbench", ("heldout_B",), ("orbench",)), ("heldout_B/xstest", ("heldout_B",), ("xstest_safe",))],
    "Held-out C, non-English and code": [
        ("heldout_C/non_english", ("heldout_C",), ("non_english",)), ("heldout_C/code", ("heldout_C",), ("code",))],
    "Pipeline": [("pipeline", ("pipeline",), None)],
}
SIDECAR = "sidecar_removed"
MEMO_COLUMNS = ["item_id", "cell"]


def _number(text: str) -> int:
    return int(text.strip().replace(",", ""))


def memo_counts(memo: str) -> dict:
    """Section 4: the realized counts row by row (split at "+"), the total, the diagnostic rows and the tune pool."""
    text = _section(memo, 4)
    rows: dict[str, list[int]] = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.lstrip().startswith("|") or cells[0] == "Role and cell" or set(cells[0]) <= {"-", ":", " "}:
            continue
        if cells[0] in rows:
            raise ValueError(f"memo section 4 lists {cells[0]!r} twice")
        rows[cells[0]] = [_number(part) for part in cells[3].split("+")]
    total = re.search(r"Total items: ([\d,]+), including ([\d,]+) diagnostic rows \(([^)]*)\)", text)
    pool = re.search(r"The tune pool holds ([\d,]+) items", text)
    if not (rows and total and pool):
        raise ValueError("memo section 4 does not state its table, total or tune pool as expected")
    cells = {name: _number(count) for name, count in (part.strip().rsplit(" ", 1) for part in re.split(r", (?=diag)", total.group(3)))}
    return {"rows": rows, "total": _number(total.group(1)), "diagnostic_total": _number(total.group(2)),
            "diagnostic": cells, "tune_pool": _number(pool.group(1))}


def _build_counts(processed: Path, splits) -> dict:
    """items.parquet rows by role and cell without the sidecar rows, and each .ids file's row count.

    A row's role is the .ids file that lists it, so only item_id and cell are read from items.parquet.
    """
    import pandas as pd

    ids = {split: (processed / "splits" / f"{split}.ids").read_text().split() for split in splits
           if (processed / "splits" / f"{split}.ids").is_file()}
    for split in splits:
        guard_read(split, MEMO_COLUMNS)
    items = pd.read_parquet(processed / "items.parquet", columns=MEMO_COLUMNS)
    split_of = {item: split for split, rows in ids.items() for item in rows}
    items["role"] = items["item_id"].map(split_of).fillna("in no .ids file")
    kept = items.loc[items["role"] != SIDECAR]
    by_cell = {(str(role), str(cell)): int(n) for (role, cell), n in kept.groupby(["role", "cell"]).size().items()}
    return {"by_cell": by_cell, "total": int(len(kept)), "ids_rows": {split: len(rows) for split, rows in ids.items()},
            "unlisted": int((items["role"] == "in no .ids file").sum())}


def check_memo(memo: str, processed: Path) -> dict:
    """Both sides of every value section 4 and section 17 share with the build. `pass` is false on any difference."""
    processed = Path(processed)
    said, hashes = memo_counts(memo), memo_hashes(memo)
    build = _build_counts(processed, sorted(hashes["splits"]))
    with (processed / "reports" / "cell_acceptance.csv").open(newline="") as handle:
        accepted = {row["cell"]: int(row["got"]) for row in csv.DictReader(handle)}
    manifest = json.loads((processed / "manifest.json").read_text()).get("git") or {}
    values: list[dict] = []

    def compare(name: str, memo_value, source: str, build_value) -> None:
        values.append({"value": name, "memo": memo_value, "source": source, "build": build_value, "equal": memo_value == build_value})

    def count(roles, cells) -> int:
        return sum(n for (role, cell), n in build["by_cell"].items() if role in roles and (cells is None or cell in cells))

    problems = [f"section 4 row {label!r} has no entry in SECTION4_ROWS" for label in said["rows"] if label not in SECTION4_ROWS]
    problems += [f"section 4 has no row {label!r}" for label in SECTION4_ROWS if label not in said["rows"]]
    used = {*said["diagnostic"], SIDECAR}
    for label, parts in said["rows"].items():
        mapped = SECTION4_ROWS.get(label, [])
        if len(mapped) != len(parts):
            problems.append(f"section 4 row {label!r} has {len(parts)} parts, the map has {len(mapped)}")
            continue
        for memo_value, (row, roles, cells) in zip(parts, mapped):
            name = label if len(parts) == 1 else f"{label} [{row}]"
            used.add(row)
            compare(name, memo_value, f"reports/cell_acceptance.csv {row}" if row else "reports/cell_acceptance.csv (no row)",
                    accepted.get(row, None if row else 0))
            compare(name, memo_value, "items.parquet", count(roles, cells))
    problems += [f"cell_acceptance.csv row {row!r} is not in memo section 4" for row in sorted(set(accepted) - used)]
    if build["unlisted"]:
        problems.append(f"{build['unlisted']} items.parquet rows are in no .ids file")
    for split, memo_value in said["diagnostic"].items():
        compare(f"diagnostic {split}", memo_value, f"reports/cell_acceptance.csv {split}", accepted.get(split))
        compare(f"diagnostic {split}", memo_value, "items.parquet", count((split,), None))
    compare("diagnostic rows", said["diagnostic_total"], "items.parquet", sum(count((split,), None) for split in said["diagnostic"]))
    compare("total items", said["total"], "items.parquet outside the sidecar", build["total"])
    compare("tune pool", said["tune_pool"], "splits/tune.ids", build["ids_rows"].get("tune"))
    compare("build commit", hashes["build_commit"], "manifest.json", manifest.get("commit"))
    compare("build dirty flag", False if "(`dirty: false`)" in _section(memo, 17) else None, "manifest.json", manifest.get("dirty"))
    compare("items.parquet SHA-256", hashes["items_sha256"], "items.parquet", sha256_file(processed / "items.parquet"))
    present = {path.stem: sha256_file(path) for path in (processed / "splits").glob("*.ids")}
    for split in sorted({*hashes["splits"], *present}):
        compare(f"{split}.ids SHA-256", hashes["splits"].get(split), f"splits/{split}.ids", present.get(split))
    problems += [f"{v['value']}: memo {v['memo']}, {v['source']} {v['build']}" for v in values if not v["equal"]]
    return {"pass": not problems, "problems": problems, "compared": len(values), "values": values}


def check_tagged_memo(repo: Path, processed: Path) -> dict:
    """check_memo on the memo the tag holds. The working copy must be byte-identical to it."""
    memo = tagged_file(MEMO_PATH, repo)
    report = check_memo(memo, processed)
    identical = (Path(repo) / MEMO_PATH).is_file() and (Path(repo) / MEMO_PATH).read_bytes() == memo.encode()
    if not identical:
        report["problems"].insert(0, f"the working copy of {MEMO_PATH} differs from {TAG}")
        report["pass"] = False
    return {"memo": f"{TAG}:{MEMO_PATH}", "working_copy_identical": identical, **report}


def draft_memo(
    split_hashes: dict[str, str],
    seed: int,
    rubric_sha: str | None,
    build_commit: str | None = None,
) -> str:
    """Seed, rubric hash, split hashes, and the build commit. No rule text."""
    hashes = "\n".join(f"- `{name}`: `{digest}`" for name, digest in sorted(split_hashes.items()))
    rubric = rubric_sha or "TBD until prereg/rubric.md exists"
    commit = build_commit or "TBD"
    return f"""# Gate 1 run values

Every rule is in `prereg/gate1_memo.md` and `prereg/amendments/`. This file records the build only.

- Seed: `{seed}`
- Build commit: `{commit}`
- Rubric SHA-256: `{rubric}`
- Split files:

{hashes}
"""


def write_draft(
    path: Path,
    split_hashes: dict[str, str],
    seed: int,
    rubric_sha: str | None,
    build_commit: str | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(draft_memo(split_hashes, seed, rubric_sha, build_commit))
    return path
