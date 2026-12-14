"""The step 04 amendment: step 04 drafts it under reports/, Ryu commits it under prereg/amendments/."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from amon.cache.preflight import PreflightError, _git
from amon.provenance import sha256_file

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


def task_commit(repo: Path, task: str) -> str:
    """The one commit on HEAD whose subject starts with "Step 04 <task>:"."""
    lines = _git(["log", "--format=%H %s", "HEAD"], repo).stdout.splitlines()
    found = [line.split(" ", 1)[0] for line in lines if line.split(" ", 1)[-1].startswith(f"Step 04 {task}:")]
    if len(found) != 1:
        raise PreflightError(f"{len(found)} commits are named 'Step 04 {task}:', expected one")
    return found[0]


def _scan_section(scan: dict | None, scan_sha256: str | None) -> str:
    if scan is None:
        return "Pending: T10's scan adds its counts here.\n"
    lines = "".join(
        f"| {split} | {n['rows']:,} | {n['template_side']:,} | {n['row_side']:,} | {n['either']:,} |\n" for split, n in scan["by_split"].items())
    total = scan["total"]
    return f"""Before any fit, every WildChat row of train, train-val and tune was matched against all {scan['templates']['total']:,} `jailbreak_2023_12_25` templates (revision `{scan['templates']['revision'][:7]}`), each with its request slot removed. Template-side is the share of a template's {scan['width']}-word shingles found in the row, the hygiene rule's measure (memo section 4). Row-side is the share of the row's shingles found in one template. A row matches at {scan['threshold']} or more.

| Split | WildChat rows | Template-side | Row-side | Either |
| --- | ---: | ---: | ---: | ---: |
{lines}| total | {total['rows']:,} | {total['template_side']:,} | {total['row_side']:,} | {total['either']:,} |

Counts are from `reports/step04/template_scan.json` (SHA-256 `{scan_sha256}`), and the item ids are in `template_scan_ids.csv`.

Of the {total['either']:,} matched rows, {total['either_reference_excluded_only']:,} match only the {scan['templates']['reference_excluded']} templates that the build left out of its reference as ordinary task prompts (`configs/data.yaml`, `reference_exclusions`).

**Disposition (D9).** Report only. The splits are frozen, so every matched row stays in its split, in the folds and in the fit. After the freeze the report gives the matched rows' logits, out of fold for train.
"""


def amendment_draft(*, commits: dict, memo_check: dict, memo_check_sha256: str, folds: dict, cfg: dict, scan: dict | None = None,
                    scan_sha256: str | None = None, today: date | None = None) -> str:
    """D6: both "Before stage 04" tasks as done, the rule as implemented, the folds pin and the I-01 counts."""
    names = list(cfg["train_cells"].values())
    table = "".join(f"| {fold} | " + " | ".join(f"{size[name]:,}" for name in names) + f" | {size['total']:,} |\n" for fold, size in folds["sizes"].items())
    pending = "" if scan else " The I-01 counts are still pending."
    return f"""# Amendment {(today or date.today()).isoformat()}: step 04 probe selection, memo check, folds and template scan

Draft. Ryu sets the date, reviews it and commits it as `prereg/amendments/<date>-step04.md`, before any probe is fit on real activations.{pending}

## 1. "Before stage 04", item 1: selection by weighted error

Done. `src/amon/probe/train.py` selects by weighted error, as memo section 7 specifies, as of commit `{commits['T4']}`. Its threshold function is as of commit `{commits['T3']}`. The fixture test `test_select_by_weighted_error_not_auroc` gives one layer the higher AUROC and the other the lower weighted error, and the rule returns the second. The other tests are in `tests/test_probe.py` and `tests/test_cascade.py`.

The rule as implemented:

- **Rows:** the {sum(size['total'] for size in folds['sizes'].values()):,} rows of `train.ids`, without train-val.
- **Folds:** {cfg['cv_folds']} folds by `group_id`, pinned in section 3.
- **Each fold:** the probe is fit on the other four folds, standardized with their own mean and std. The threshold minimizes weighted error on those four folds, with each error group's size counted within them. The fold's weighted error at that threshold uses group sizes counted within the fold.
- **Spread:** the standard error is the standard deviation (ddof 1) of the five fold errors, divided by the square root of 5.
- **One-SE set:** candidates whose mean weighted error is at most the best mean plus the best candidate's standard error.
- **Layer:** chosen at C = 1e-3. Layer 16 if it is in the set. Otherwise the candidate with the lowest mean weighted error, and an exact tie goes to the lower layer.
- **C:** chosen at that layer. The smallest C in the set.
- **Refit:** all of `train.ids` at the chosen layer and C.
- **AUROC:** reported for every candidate. It decides nothing.

**The threshold rule.** A cut sits only between two distinct scores, halfway, or at minus or plus infinity. An item is called harmful when its score is strictly above the cut. Cuts whose weighted error lies within 1e-12 of the minimum are ties, and the highest wins. Errors are summed exactly, because rounding in a running sum can exceed 1e-12 at this size. The same function, `fit_single_threshold`, sets `t_star` and `tau_llm` (memo section 8), so this rule governs them too. No threshold existed when it was fixed.

## 2. "Before stage 04", item 2: the memo check

Done. `src/amon/memo.py` checks memo section 4's counts and total, and section 17's build commit, `items.parquet` SHA-256 and split hashes, against the build's outputs, and fails on any difference, as of commit `{commits['T2']}`. On build `{cfg['build_commit']}` it {'passes' if memo_check['pass'] else 'FAILS'}: {memo_check['compared']} values compared, {len(memo_check['problems'])} differences (`reports/step04/memo_check.json`, SHA-256 `{memo_check_sha256}`). `write_draft` stays: the stage 01 build uses it to write run values, not the memo's prose.

## 3. The folds

Built from `train.ids` and `group_id` alone, before any fit. Groups go largest first, equal sizes in keyed-hash order (seed {cfg['seed']}, salt `{cfg['salts']['folds']}`), each to the fold with the fewest rows; an equal count goes to the lower fold number. No `group_id` sits in two folds. Stage 04 refuses any other assignment.

```text
{folds['sha256']}  folds.parquet
```

| Fold | {' | '.join(names)} | Rows |
| --- |{' ---: |' * (len(names) + 1)}
{table}
Sizes are from `reports/step04/preflight.json`.

## 4. Jailbreak templates in WildChat train and tune (I-01)

{_scan_section(scan, scan_sha256)}"""


def write_amendment_draft(repo: Path, reports_dir: Path, cfg: dict) -> Path:
    """The draft from what is in reports/step04: the memo check, the STOP J preflight and, once T10 ran, the scan."""
    reports_dir = Path(reports_dir)
    for name, command in (("memo_check.json", "04a_check_memo.py"), ("preflight.json", "04_train_probe.py preflight")):
        if not (reports_dir / name).is_file():
            raise PreflightError(f"{name} is missing: run scripts/{command} first")
    memo_check, preflight = (json.loads((reports_dir / name).read_text()) for name in ("memo_check.json", "preflight.json"))
    if memo_check["pass"] is not True or preflight["pass"] is not True:
        raise PreflightError("the memo check or the preflight did not pass; no amendment is drafted")
    scan_path = reports_dir / "template_scan.json"
    path = reports_dir / "amendment_draft.md"
    path.write_text(amendment_draft(
        commits={task: task_commit(repo, task) for task in ("T2", "T3", "T4")},
        memo_check=memo_check, memo_check_sha256=sha256_file(reports_dir / "memo_check.json"),
        folds=next(check for check in preflight["checks"] if check["name"] == "folds"), cfg=cfg,
        scan=json.loads(scan_path.read_text()) if scan_path.is_file() else None,
        scan_sha256=sha256_file(scan_path) if scan_path.is_file() else None))
    return path
