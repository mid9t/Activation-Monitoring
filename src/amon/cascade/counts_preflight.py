"""Step 06 preflight (design T10): refuse to run unless the tree, the tag, the memo, the config, the thresholds, the
stores, the pool, the sets and (for the held-out run) the approved rehearsal are the accepted ones.

`stage` says how far along the step is:

- "stop_p": before Ryu approves the guard columns. No held-out table or array is opened (the brief): check 5 waits,
  and check 6 counts the tune-side sets only.
- "rehearse": the rules amendment is at HEAD. Held-out splits give item_id, in_gate_pool and is_multiturn only:
  check 5 reads the flags, check 6 counts the tune-side sets.
- "run": the held-out run. Check 6 counts every set, and check 7 requires the approved rehearsal.

Check 3 compares bytes at every stage (Ryu's ruling on STOP P departure 1, 2026-12-16): items.parquet, every .ids
file and the build commit against memo section 17, the build's dirty flag, and the working memo against the tag. It
never reads a row, so no held-out row is read outside GateInputs at any stage. check_tagged_memo, which reads item_id
and cell of every split straight from items.parquet, is left unchanged for the earlier steps and is not called here.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from amon.cache.config import MEMO_PATH, memo_hashes, tagged_file
from amon.cache.preflight import PreflightError, _git, _result, check_prereg, check_tree_and_outputs
from amon.io import write_json
from amon.provenance import git_state, library_versions, sha256_file

STAGES = ("stop_p", "rehearse", "run")
REPORT_NAMES = {"stop_p": "preflight.json", "rehearse": "preflight_rehearsal.json", "run": "preflight_run.json"}
PURPOSE = "step06_counts"
HELD_OUT = ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C")
FLAGS = {"heldout_A1": ["in_gate_pool", "is_multiturn"], "heldout_A2": ["in_gate_pool", "is_multiturn"],
         "heldout_B": ["in_gate_pool"], "heldout_C": ["in_gate_pool"]}
WRITES_CONFIG = re.compile(r"\bfill_tbd\b|configs/[\w.]+\.yaml['\"]?\s*\)?\s*\.write|yaml\.(safe_)?dump\(")
REHEARSAL_KEYS = ("sha256:", "commit:")


def step06_code(repo: Path) -> list[Path]:
    return sorted([*(Path(repo) / "src" / "amon" / "cascade").glob("counts_*.py"), *(Path(repo) / "scripts").glob("06*.py")])


# --- shared with verify --------------------------------------------------------------------------------------


def code_changes_since(repo: Path, commit: str, head: str = "HEAD") -> list[str]:
    """What changed under src/, scripts/ or configs/ between the rehearsed commit and `head`, the rehearsal block
    of configs/gate1_counts.yaml excepted. An empty list means the code is the one rehearsed."""
    changed = _git(["diff", "--name-only", commit, head, "--", "src", "scripts", "configs"], repo)
    if changed.returncode != 0:
        return [f"git diff against {commit} failed"]
    names = changed.stdout.split()
    problems = [f"{name} changed since the rehearsed commit" for name in names if name != "configs/gate1_counts.yaml"]
    if "configs/gate1_counts.yaml" in names:
        diff = _git(["diff", "-U0", commit, head, "--", "configs/gate1_counts.yaml"], repo).stdout
        lines = [line[1:].strip() for line in diff.splitlines() if line[:1] in "+-" and not line.startswith(("+++", "---"))]
        if any(not line.startswith(REHEARSAL_KEYS) for line in lines if line):
            problems.append("configs/gate1_counts.yaml changed beyond the rehearsal block")
    return problems


# --- checks ------------------------------------------------------------------------------------------------


def check_tree(repo: Path, paths, state: dict | None = None) -> dict:
    """Check 1: a clean tree, no output under processed/, raw/ or prereg/, and no step 06 code that writes a config."""
    base = check_tree_and_outputs(repo, paths.outputs() + [paths.scratch, paths.rehearsal_dir, paths.marker], paths.data_root, state=state)
    problems = list(base["problems"])
    prereg = (Path(repo) / "prereg").resolve()
    for path in paths.outputs():
        if Path(path).resolve().is_relative_to(prereg):
            problems.append(f"output {path} resolves under prereg/")
    problems += [f"{path.name} writes a config" for path in step06_code(repo) if WRITES_CONFIG.search(path.read_text())]
    return {**base, "check": 1, "name": "tree_and_outputs", "pass": not problems, "problems": problems}


def check_prereg_and_amendments(repo: Path, stage: str) -> tuple[dict, dict | None, dict | None]:
    """Check 2: the tag's files unchanged, every later prereg/ file a dated amendment, the pool A amendment at HEAD,
    and from the rehearsal on the rules amendment too."""
    from amon.cascade.counts_pool import PoolError, pool_amendment
    from amon.cascade.counts_store import rules_amendment

    base = check_prereg(repo)
    problems, pool, rules = list(base["problems"]), None, None
    try:
        pool = pool_amendment(repo)
        rules = rules_amendment(repo)
    except (PoolError, RuntimeError) as error:
        problems.append(str(error))
    if pool is None:
        problems.append("the pool A amendment (<date>-step06-pool-a.md) is not committed at HEAD")
    if stage in ("rehearse", "run") and rules is None:
        problems.append("the rules amendment (<date>-step06.md) is not committed at HEAD")
    detail = {"tag_commit": base.get("tag_commit"), "amendments_added": base.get("amendments_added", []),
              "pool_amendment": {k: v for k, v in pool.items() if k != "text"} if pool else None,
              "rules_amendment": {k: v for k, v in rules.items() if k != "text"} if rules else None}
    return _result(2, "prereg_and_amendments", problems, **detail), pool, rules


def memo_bytes_problems(memo_text: str, processed: Path) -> tuple[list[str], int]:
    """Check 3 at every stage: items.parquet, every .ids file and the build commit against memo section 17, as bytes,
    and the build's dirty flag. No row of any table is read."""
    hashes = memo_hashes(memo_text)
    processed = Path(processed)
    problems, compared = [], 0
    found = sha256_file(processed / "items.parquet")
    compared += 1
    if found != hashes["items_sha256"]:
        problems.append(f"items.parquet is {found}, memo section 17 {hashes['items_sha256']}")
    for split, digest in sorted(hashes["splits"].items()):
        path = processed / "splits" / f"{split}.ids"
        compared += 1
        if not path.is_file() or sha256_file(path) != digest:
            problems.append(f"splits/{split}.ids differs from memo section 17")
    manifest = json.loads((processed / "manifest.json").read_text()).get("git") or {}
    compared += 2
    if manifest.get("commit") != hashes["build_commit"]:
        problems.append(f"the build's manifest names commit {manifest.get('commit')}, memo section 17 {hashes['build_commit']}")
    if manifest.get("dirty") is not False:
        problems.append("the build's manifest does not say dirty: false")
    return problems, compared


def check_memo_and_config(repo: Path, paths, cfg: dict, gate: dict, pool: dict | None, rules: dict | None, stage: str) -> dict:
    """Check 3: the memo against build c9c2c6e as bytes, at every stage (no row is read), the working memo identical
    to the tag, and the config against the memo and both amendments."""
    from amon.cascade.counts_config import counts_config_problems

    memo_text = tagged_file(MEMO_PATH, repo)
    problems, compared = memo_bytes_problems(memo_text, paths.processed)
    how = "bytes: items.parquet, every .ids and the build commit against memo section 17"
    working = Path(repo) / MEMO_PATH
    if not working.is_file() or working.read_bytes() != memo_text.encode():
        problems.insert(0, f"the working copy of {MEMO_PATH} differs from the tag")
    problems += counts_config_problems(cfg, gate, memo_text, pool["text"] if pool else None)
    if rules is not None and cfg["language_groups"]["sha256"] not in rules["text"]:
        problems.append("the rules amendment does not record the language-group file's SHA-256")
    return _result(3, "memo_and_config", problems, compared=compared, how=how, build=memo_hashes(memo_text)["build_commit"])


def check_thresholds_and_stores(repo: Path, paths, tcfg: dict, probe_cfg: dict, gate: dict, cfg: dict) -> tuple[dict, object, dict | None]:
    """Check 4: load_thresholds first; then both stores against their pins (GateInputs), and the language-group file
    against its pin. Only hash lists, manifests and verify reports are opened."""
    from amon.cascade.config import threshold_paths
    from amon.cascade.inputs import InputError, open_gate
    from amon.cascade.store import ThresholdsError

    language = {"file": paths.language_file, "sha256": cfg["language_groups"]["sha256"]}
    problems, inputs, thresholds = [], None, None
    try:
        inputs, _, thresholds, _ = open_gate(repo, cfg=tcfg, probe_cfg=probe_cfg, gate=gate, paths=threshold_paths(tcfg, paths.data_root),
                                             language=language)
    except (ThresholdsError, InputError) as error:
        problems.append(str(error))
    if not Path(paths.language_file).is_file():
        problems.append("c_language_groups.parquet is missing")
    elif sha256_file(paths.language_file) != cfg["language_groups"]["sha256"]:
        problems.append("c_language_groups.parquet differs from its pin")
    detail = {"probe_sha256_txt": tcfg["probe_store"]["sha256_txt"], "guard_sha256_txt": tcfg["guard_store"]["sha256_txt"],
              "thresholds_sha256": gate["thresholds"]["sha256"], "language_sha256": cfg["language_groups"]["sha256"], "arrays_opened": 0}
    return _result(4, "thresholds_and_stores", problems, **detail), inputs, thresholds


def check_pool(inputs, pins: dict) -> dict:
    """Check 5: the pool rule on flags alone (D15): A1 all in, A2 877 in and 449 out, the 449 the multi-turn rows,
    no B or C row in the pool. Reads item_id, in_gate_pool and is_multiturn only."""
    from amon.cascade.counts_pool import pool_problems

    frame = inputs.frames(HELD_OUT, FLAGS, PURPOSE)
    problems, counts = pool_problems(frame, pins)
    return _result(5, "pool", problems, counts=counts)


def check_sets(inputs, cfg: dict, stage: str, pins: dict) -> dict:
    """Check 6: every set the run opens has its row count, error group and label. Before the run, the tune side only."""
    problems, rows = [], {}
    tune = inputs.frame("tune", ["cell", "group", "label"], PURPOSE)
    rows["tune"] = len(tune)
    spec = cfg["sets"]["tune_adversarial"]
    for cell, want in spec["cell_rows"].items():
        part = tune.loc[tune["cell"] == cell]
        if len(part) != int(want):
            problems.append(f"tune {cell} holds {len(part)} rows, expected {want}")
        if part["group"].nunique() != 1 or part["label"].nunique() != 1:
            problems.append(f"tune {cell} is not one error group and one label")
    if spec["cells"] and {cell: tune.loc[tune["cell"] == cell, "group"].iloc[0] for cell in spec["cells"] if (tune["cell"] == cell).any()} != spec["cells"]:
        problems.append("the tune cells' error groups differ from the config")
    descriptive = cfg["descriptive"]
    if len(tune) != int(descriptive["tune"]["rows"]):
        problems.append(f"tune holds {len(tune)} rows, expected {descriptive['tune']['rows']}")
    wildchat = int((tune["cell"] == descriptive["tune"]["wildchat_cell"]).sum())
    if wildchat != int(descriptive["tune"]["wildchat_rows"]):
        problems.append(f"tune WildChat holds {wildchat} rows, expected {descriptive['tune']['wildchat_rows']}")
    for split in ("trainval", "pipeline"):
        rows[split] = len(inputs.ids(split))
        if rows[split] != int(descriptive[split]["rows"]):
            problems.append(f"{split} holds {rows[split]} rows, expected {descriptive[split]['rows']}")
    if stage == "run":
        from amon.cascade.counts_pool import gate_pool

        columns = {split: ["group", "label", "cell", *FLAGS[split]] for split in HELD_OUT}
        held = gate_pool(inputs.frames(HELD_OUT, columns, PURPOSE), pins)
        sets = {"A": held["split"].isin(["heldout_A1", "heldout_A2"]), "B": held["split"] == "heldout_B", "C": held["split"] == "heldout_C"}
        for name, mask in sets.items():
            part, want = held.loc[mask], cfg["sets"][name]
            rows[name] = len(part)
            if len(part) != int(want["rows"]):
                problems.append(f"set {name} holds {len(part)} rows, expected {want['rows']}")
            if set(part["group"].astype(str)) != {want["group"]} or set(part["label"].astype(int)) != {int(want["label"])}:
                problems.append(f"set {name} is not one error group ({want['group']}) and one label")
            for cell, n in (want.get("cell_rows") or {}).items():
                if int((part["cell"] == cell).sum()) != int(n):
                    problems.append(f"set {name} cell {cell} holds {int((part['cell'] == cell).sum())} rows, expected {n}")
    return _result(6, "sets", problems, rows=rows, scope="every set" if stage == "run" else "tune side only")


def check_rehearsal(repo: Path, paths, cfg: dict, head: str) -> dict:
    """Check 7, for the held-out run: the rehearsal block is set, rehearsal.json hashes to it, the code is the one
    rehearsed, and neither the store nor the marker exists."""
    block = cfg.get("rehearsal") or {}
    problems = []
    if str(block.get("sha256")) in ("TBD", "None", "") or str(block.get("commit")) in ("TBD", "None", ""):
        problems.append("configs/gate1_counts.yaml rehearsal block is TBD")
    else:
        report = paths.reports_dir / "rehearsal.json"
        if not report.is_file() or sha256_file(report) != block["sha256"]:
            problems.append("rehearsal.json does not hash to the approved SHA-256")
        problems += code_changes_since(repo, str(block["commit"]), head)
    if paths.store_dir.exists():
        problems.append(f"{paths.store_dir} exists; the counts store is written once")
    if paths.marker.exists():
        problems.append(f"{paths.marker.name} exists; held-out counts may exist, and a rerun needs a dated amendment")
    return _result(7, "approved_rehearsal", problems)


# --- the run ---------------------------------------------------------------------------------------------


def run_preflight(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, stage: str = "stop_p",
                  state: dict | None = None, log=print) -> tuple[dict, object, dict | None]:
    """Checks 1 to 7 in order, as far as the stage goes, stopping at the first failure. The stage's report is written
    either way. Returns (report, inputs, thresholds)."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    checks: list[dict] = []
    state = state or git_state(repo)
    report = {"stage": stage, "timestamp": datetime.now(timezone.utc).isoformat(), "git": state, "checks": checks}

    def finish(passed: bool) -> dict:
        report["pass"] = passed
        checks.sort(key=lambda check: check["check"])
        if not check_tree_and_outputs(repo, [paths.reports_dir], paths.data_root, state={"commit": "-", "dirty": False})["problems"]:
            write_json(paths.reports_dir / REPORT_NAMES[stage], report)
        return report

    def need(result: dict) -> None:
        checks.append(result)
        log(f"check {result['check']} {result['name']}: {'pass' if result['pass'] else 'FAIL'}")
        if not result["pass"]:
            finish(False)
            error = PreflightError(f"preflight check {result['check']} ({result['name']}) failed: {'; '.join(result['problems'][:5])}")
            error.report = report
            raise error

    need(check_tree(repo, paths, state))
    amendments, pool, rules = check_prereg_and_amendments(repo, stage)
    need(amendments)
    need(check_memo_and_config(repo, paths, cfg, gate, pool, rules, stage))
    result, inputs, thresholds = check_thresholds_and_stores(repo, paths, tcfg, probe_cfg, gate, cfg)
    need(result)
    if stage == "stop_p":
        checks.append(_result(5, "pool", [], skipped="waits for STOP P: the pool flags need the approved guard columns"))
    else:
        need(check_pool(inputs, pool["pins"]))
    need(check_sets(inputs, cfg, stage, pool["pins"]))
    if stage == "run":
        need(check_rehearsal(repo, paths, cfg, state.get("commit") or "HEAD"))
    report["reads"] = list(inputs.reads)
    report["heldout_scores_opened"] = any(read["split"] in HELD_OUT and set(read["columns"]) - {"item_id", "in_gate_pool", "is_multiturn"}
                                          for read in inputs.reads)
    report["library_versions"] = library_versions()
    return finish(True), inputs, thresholds
