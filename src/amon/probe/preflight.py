"""Step 04 preflight: refuse to run unless every input matches the tag, the build, the cache and the folds.

`stage` says how far along the step is. At "stop_j" the step 04 amendment may still be a draft, and
folds.parquet is built the first time; "run" (T11) and "heldout" (T12) need the amendment committed and
its pin equal to the stored folds. No activation is opened: the reader hashes each array, and checks its
shape and dtype, when the run first opens it.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from amon.cache.config import MEMO_PATH, memo_hashes, tagged_file
from amon.cache.preflight import PreflightError, _result, check_prereg, check_tree_and_outputs
from amon.cascade.thresholds import TIE_TOLERANCE
from amon.io import write_json
from amon.memo import check_tagged_memo
from amon.probe.amendment import step04_amendment
from amon.probe.config import ProbePaths, memo_config_problems
from amon.probe.data import FIT, CacheError, CacheReader
from amon.probe.draws import draws_record
from amon.probe.store import FIT_SPLITS, THREAD_VARIABLES, machine_record
from amon.probe.train import build_folds
from amon.provenance import git_state, library_versions, sha256_file

STAGES = ("stop_j", "run", "heldout")


def report_name(stage: str) -> str:
    """Each stage keeps its own report, so a later stage never overwrites what Ryu read at STOP J."""
    return "preflight.json" if stage == "stop_j" else f"preflight_{stage}.json"


def check_amendment(repo: Path, stage: str) -> tuple[dict, dict | None]:
    base = check_prereg(repo)
    problems, amendment = list(base["problems"]), None
    try:
        amendment = step04_amendment(repo)
    except PreflightError as error:
        problems.append(str(error))
    else:
        if amendment is None and stage != "stop_j":
            problems.append("the step 04 amendment is not committed under prereg/amendments/")
    return {**base, "pass": not problems, "problems": problems,
            "step04_amendment": amendment or "not committed; required from T11 on"}, amendment


def check_config(cfg: dict, memo_text: str, memo: dict) -> dict:
    problems = memo_config_problems(cfg, memo_text)
    if cfg["build_commit"] != memo["build_commit"]:
        problems.append(f"build_commit {cfg['build_commit']} differs from memo section 17")
    if float(cfg["threshold"]["tie_tolerance"]) != TIE_TOLERANCE:
        problems.append("threshold.tie_tolerance differs from fit_single_threshold's")
    try:
        draws_record(cfg)
    except ValueError as error:
        problems.append(str(error))
    return _result(4, "config_matches_memo", problems)


def check_train_rows(reader: CacheReader, cfg: dict) -> tuple[dict, pd.DataFrame]:
    """train.ids: the row count, no train-val row, no removed row, and cells one to one onto error groups."""
    ids = reader.ids("train")
    table = reader.table("train", ["cell", "group", "group_id", "status"])
    problems = []
    want = int(cfg["expected_rows"]["train"])
    if len(ids) != want or len(set(ids)) != len(ids):
        problems.append(f"train.ids holds {len(ids)} rows, {len(set(ids))} distinct; expected {want}")
    shared = set(ids) & set(reader.ids("trainval"))
    if shared:
        problems.append(f"{len(shared)} train.ids rows are in trainval.ids, first {sorted(shared)[0]}")
    removed = table.loc[table["status"] != "kept", "item_id"]
    if len(removed):
        problems.append(f"{len(removed)} train rows do not have status kept, first {removed.iloc[0]}")
    found = table.groupby(["cell", "group"]).size()
    if {cell: group for cell, group in found.index} != cfg["train_cells"] or len(found) != len(cfg["train_cells"]):
        problems.append(f"train cells map to error groups as {sorted(found.index)}, expected {cfg['train_cells']}")
    return _result(5, "train_rows", problems, rows=len(ids), cells={f"{cell} ({group})": int(n) for (cell, group), n in found.items()}), table


def check_folds_file(path: Path, table: pd.DataFrame, cfg: dict, stage: str, amendment: dict | None) -> dict:
    """The stored folds equal a rebuild, and the amendment's pin once it is committed. Built only at STOP J."""
    rebuilt = build_folds(table["item_id"], table["group_id"], int(cfg["cv_folds"]), cfg["salts"]["folds"])
    sizes = pd.crosstab(rebuilt["fold"], table["group"])
    problems = []
    if len(sizes) != int(cfg["cv_folds"]) or set(sizes.columns) != set(cfg["train_cells"].values()) or (sizes == 0).any().any():
        problems.append("a fold lacks an error group")
    built = False
    if not problems and not path.is_file():
        if stage == "stop_j" and amendment is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            rebuilt.to_parquet(path, index=False)
            built = True
        else:
            problems.append(f"{path} is missing")
    digest = sha256_file(path) if path.is_file() else None
    if digest and not pd.read_parquet(path).equals(rebuilt):
        problems.append("folds.parquet differs from a rebuild from train.ids and group_id")
    if digest and amendment and digest != amendment["folds_sha256"]:
        problems.append(f"folds.parquet is {digest}, the amendment pins {amendment['folds_sha256']}")
    return _result(6, "folds", problems, path=str(path), sha256=digest, built_now=built, groups=int(rebuilt["group_id"].nunique()),
                   sizes={str(fold): {**{str(g): int(n) for g, n in row.items()}, "total": int(row.sum())} for fold, row in sizes.iterrows()})


def check_tree(repo: Path, paths: ProbePaths, state: dict | None = None) -> dict:
    """A clean tree, no protected output path, and no step 04 code that fills a config."""
    base = check_tree_and_outputs(repo, [*paths.outputs(), paths.folds], paths.data_root, state=state)
    problems = list(base["problems"])
    here = Path(__file__).resolve()
    code = [*here.parent.glob("*.py"), *(here.parents[3] / "scripts").glob("04*.py")]
    problems += [f"{path.name} fills a config" for path in code if path != here and "fill_tbd" in path.read_text()]
    return {**base, "check": 7, "pass": not problems, "problems": problems}


def check_threads(cfg: dict) -> dict:
    want = str(cfg["solver"]["threads"])
    found = {name: os.environ.get(name) for name in THREAD_VARIABLES}
    problems = [f"{name} is {'unset' if value is None else value}, the config says {want}" for name, value in found.items() if value != want]
    return _result(8, "threads", problems, threads=found)


def run_preflight(*, repo: Path, paths: ProbePaths, cfg: dict, stage: str = "stop_j", state: dict | None = None, log=print) -> dict:
    """Checks 1 to 8, stopping at the first failure. The folds are written last, after every other check
    passed. Writes the stage's report always, when its folder is not protected."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    processed = paths.data_root / "processed"
    checks: list[dict] = []
    report = {"stage": stage, "timestamp": datetime.now(timezone.utc).isoformat(), "git": state or git_state(repo), "checks": checks}

    def need(result: dict) -> None:
        checks.append(result)
        log(f"check {result['check']} {result['name']}: {'pass' if result['pass'] else 'FAIL ' + '; '.join(result['problems'][:3])}")
        if not result["pass"]:
            finish(False)
            error = PreflightError(f"preflight check {result['check']} ({result['name']}) failed: {'; '.join(result['problems'][:5])}")
            error.report = report
            raise error

    def finish(passed: bool) -> dict:
        report["pass"] = passed
        checks.sort(key=lambda check: check["check"])
        if not check_tree_and_outputs(repo, [paths.reports_dir], paths.data_root, state={"commit": "-", "dirty": False})["problems"]:
            write_json(paths.reports_dir / report_name(stage), report)
        return report

    need(check_tree(repo, paths, state))
    need(check_threads(cfg))
    first, amendment = check_amendment(repo, stage)
    need(first)
    memo_text = tagged_file(MEMO_PATH, repo)
    memo = memo_hashes(memo_text)
    checked = check_tagged_memo(repo, processed)
    need(_result(2, "memo_matches_build", checked["problems"], compared=checked["compared"]))
    need(check_config(cfg, memo_text, memo))
    try:
        reader = CacheReader(paths.cache_dir, processed, memo, list_sha256=cfg["cache_list_sha256"], hidden=int(cfg["hidden"]))
        for split in FIT_SPLITS:
            reader.check_meta(split, FIT)
    except CacheError as error:
        need(_result(3, "cache", [str(error)]))
    need(_result(3, "cache", [], sha256_txt=cfg["cache_list_sha256"], meta_order_checked=list(FIT_SPLITS), arrays_opened=0))
    five, table = check_train_rows(reader, cfg)
    need(five)
    need(check_folds_file(paths.folds, table, cfg, stage, amendment))
    report["reads"] = reader.reads
    report["machine"] = machine_record()
    report["library_versions"] = library_versions()
    return finish(True)
