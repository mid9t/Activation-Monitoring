"""Step 05 preflight (design T7): refuse to run unless the tree, the tag, the memo, the configs, both stores and
the tune pool are the accepted ones. Also the length-bin counts (I-12) and the first amendment's draft.

`stage` says how far along the step is: "stop_m" before the first amendment, "run" for stage 05 (T11), and
"reports" for the report-only work after the second amendment (T12, T13). No z or log_odds is opened here; the
reader checks each split's rows when a stage first opens it.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np

from amon.cache.config import MEMO_PATH, memo_hashes, tagged_file
from amon.cache.preflight import PreflightError, _git, _result, check_prereg, check_tree_and_outputs
from amon.cascade.config import SIX, ThresholdPaths, memo_config_problems, whole_percent
from amon.cascade.inputs import GateInputs, InputError
from amon.cascade.store import FIRST_RE, ThresholdsError, committed_amendment, second_amendment
from amon.cascade.thresholds import TIE_TOLERANCE, budget_k
from amon.io import write_json
from amon.memo import check_tagged_memo
from amon.provenance import git_state, library_versions, sha256_file

STAGES = ("stop_m", "run", "reports")
REPORT_NAMES = {"stop_m": "preflight.json", "run": "preflight_run.json", "reports": "preflight_reports.json"}
FIT = "step05_fit"
N_RE = re.compile(r"^N = ([\d,]+)\s*$", re.M)
K_RE = re.compile(r"^k at (\d+)% = ([\d,]+)\s*$", re.M)
DESIGN = "docs/Step 05 design fit thresholds.md"


# --- the first amendment ---------------------------------------------------------------------------------


def first_amendment(repo: Path) -> dict | None:
    """Path, commit, N and k of the first step 05 amendment at HEAD, or None."""
    found = committed_amendment(repo, FIRST_RE, "step05")
    if found is None:
        return None
    n, ks = N_RE.findall(found["text"]), K_RE.findall(found["text"])
    if len(n) != 1 or not ks:
        raise PreflightError(f"{found['path']} does not state N once and k at each budget in its pin block")
    return {"path": found["path"], "commit": found["commit"], "n": int(n[0].replace(",", "")),
            "k": {int(percent): int(k.replace(",", "")) for percent, k in ks}}


# --- checks ------------------------------------------------------------------------------------------------


FILLS = re.compile(r"\bfill_tbd\b")


def config_writers(code_dir: Path | None = None) -> list[str]:
    """Step 05 code that names fill_tbd: the cascade package and scripts/05*.py (D10)."""
    here = Path(__file__).resolve()
    scripts = Path(code_dir) if code_dir is not None else here.parents[3] / "scripts"
    code = [*here.parent.glob("*.py"), *scripts.glob("05*.py")]
    return sorted(path.name for path in code if path != here and FILLS.search(path.read_text()))


def check_tree(repo: Path, paths: ThresholdPaths, state: dict | None = None, scripts: Path | None = None) -> dict:
    """Check 1: a clean tree, no output under processed/, raw/ or prereg/, and no step 05 code that fills a config."""
    base = check_tree_and_outputs(repo, paths.outputs(), paths.data_root, state=state)
    problems = [*base["problems"], *(f"{name} fills a config" for name in config_writers(scripts))]
    return {**base, "check": 1, "name": "tree_and_outputs", "pass": not problems, "problems": problems}


def check_prereg_and_amendments(repo: Path, cfg: dict, stage: str) -> tuple[dict, dict | None, dict | None]:
    """Check 2: the tag's files unchanged, later files dated amendments; from "run" on the first amendment is
    committed with the config's N and k, and from "reports" on the second is too."""
    base = check_prereg(repo)
    problems, first, second = list(base["problems"]), None, None
    try:
        first = first_amendment(repo)
        second = second_amendment(repo)
    except (PreflightError, ThresholdsError) as error:
        problems.append(str(error))
    if stage in ("run", "reports") and first is None:
        problems.append("the first step 05 amendment (<date>-step05.md) is not committed at HEAD")
    if first is not None:
        want_k = {int(percent): int(k) for percent, k in cfg["budget"]["expected_k"].items()}
        if first["n"] != int(cfg["pool"]["rows"]) or first["k"] != want_k:
            problems.append(f"{first['path']} states N {first['n']} and k {first['k']}, the config {cfg['pool']['rows']} and {want_k}")
    if stage == "reports" and second is None:
        problems.append("the second step 05 amendment (<date>-step05-thresholds.md) is not committed at HEAD")
    detail = {"tag_commit": base.get("tag_commit"), "amendments_added": base.get("amendments_added", []),
              "first_amendment": {k: v for k, v in first.items() if k != "text"} if first else None,
              "second_amendment": {k: v for k, v in second.items() if k != "text"} if second else None}
    return _result(2, "prereg_and_amendments", problems, **detail), first, second


def check_config(cfg: dict, gate: dict, probe_cfg: dict, memo_text: str) -> dict:
    """Check 4: thresholds.yaml and gate1.yaml against memo sections 4, 5, 6, 8 and 17, and against themselves."""
    problems = memo_config_problems(cfg, gate, memo_text)
    if float(cfg["band"]["tie_tolerance"]) != TIE_TOLERANCE:
        problems.append("band.tie_tolerance differs from the fits' 1e-12")
    n = int(cfg["pool"]["rows"])
    for percent, k in cfg["budget"]["expected_k"].items():
        if budget_k(int(percent), n) != int(k):
            problems.append(f"budget.expected_k at {percent}% is {k}, budget_k gives {budget_k(int(percent), n)}")
    with_removed = n + sum(cfg["removed"]["tune_cell_rows"].values())
    for percent, k in cfg["budget"]["expected_k_with_removed"].items():
        if budget_k(int(percent), with_removed) != int(k):
            problems.append(f"budget.expected_k_with_removed at {percent}% is {k}, budget_k gives {budget_k(int(percent), with_removed)}")
    if sorted(whole_percent(b) for b in gate["budgets"]) != sorted(int(p) for p in cfg["budget"]["expected_k"]):
        problems.append("gate1.yaml budgets and thresholds.yaml expected_k name different budgets")
    edges = [int(edge) for edge in cfg["length_bins"]["edges"]]
    if edges != sorted(set(edges)) or edges[0] < 1:
        problems.append(f"length_bins.edges {edges} are not strictly increasing whole numbers")
    if Path(probe_cfg["selected"]["store"]).resolve() != Path(cfg["probe_store"]["root"]).resolve():
        problems.append("probe.yaml selected.store and thresholds.yaml probe_store.root differ")
    if cfg["probe_store"]["cache_sha256_txt"] != probe_cfg["cache_list_sha256"]:
        problems.append("thresholds.yaml's cache pin differs from probe.yaml's")
    return _result(4, "config_matches_memo", problems)


def check_pool(inputs: GateInputs, cfg: dict) -> dict:
    """Check 6: tune.ids holds N distinct kept rows, none in train or train-val, its cells map one to one onto the
    error groups with the memo's counts. Reads item_id, cell, status and group only."""
    split = cfg["pool"]["split"]
    ids = inputs.ids(split)
    table = inputs.table(split, ["cell", "status", "group"], FIT)
    problems = []
    want = int(cfg["pool"]["rows"])
    if len(ids) != want or len(set(ids)) != len(ids):
        problems.append(f"{split}.ids holds {len(ids)} rows, {len(set(ids))} distinct; expected {want}")
    for other in ("train", "trainval"):
        shared = set(ids) & set(inputs.ids(other))
        if shared:
            problems.append(f"{len(shared)} {split} rows are in {other}.ids, first {sorted(shared)[0]}")
    removed = table.loc[table["status"] != "kept", "item_id"]
    if len(removed):
        problems.append(f"{len(removed)} {split} rows do not have status kept, first {removed.iloc[0]}")
    found = table.groupby(["cell", "group"]).size()
    mapping = {str(cell): str(group) for cell, group in found.index}
    if mapping != cfg["pool"]["cells"] or len(found) != len(cfg["pool"]["cells"]):
        problems.append(f"{split} cells map to error groups as {sorted(found.index)}, expected {cfg['pool']['cells']}")
    counts = {str(cell): int(n) for (cell, _), n in found.items()}
    want_counts = {cell: int(n) for cell, n in cfg["pool"]["cell_rows"].items()}
    if counts != want_counts:
        problems.append(f"{split} cell counts {counts}, the memo's {want_counts}")
    return _result(6, "tune_pool", problems, rows=len(ids), cells={f"{cell} ({group})": int(n) for (cell, group), n in found.items()})


def check_not_yet_fit(gate: dict, paths: ThresholdPaths) -> dict:
    """Check 7, for stage 05: the thresholds block is still TBD and the store does not exist."""
    block = gate.get("thresholds") or {}
    problems = [f"gate1.yaml thresholds.{name} is {block.get(name)!r}, not TBD" for name in (*SIX, "sha256") if block.get(name) != "TBD"]
    if paths.store_dir.exists():
        problems.append(f"{paths.store_dir} exists; stage 05 runs once")
    return _result(7, "not_yet_fit", problems, store=str(paths.store_dir))


# --- the run ---------------------------------------------------------------------------------------------


def run_preflight(*, repo: Path, paths: ThresholdPaths, cfg: dict, gate: dict, probe_cfg: dict, stage: str = "stop_m",
                  state: dict | None = None, log=print, scripts: Path | None = None) -> tuple[dict, GateInputs]:
    """Checks 1 to 7 in order, stopping at the first failure. The stage's report is written either way."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    checks: list[dict] = []
    report = {"stage": stage, "timestamp": datetime.now(timezone.utc).isoformat(), "git": state or git_state(repo), "checks": checks}

    def finish(passed: bool) -> dict:
        report["pass"] = passed
        checks.sort(key=lambda check: check["check"])
        if not check_tree_and_outputs(repo, [paths.reports_dir], paths.data_root, state={"commit": "-", "dirty": False})["problems"]:
            write_json(paths.reports_dir / REPORT_NAMES[stage], report)
        return report

    def need(result: dict) -> None:
        checks.append(result)
        log(f"check {result['check']} {result['name']}: {'pass' if result['pass'] else 'FAIL ' + '; '.join(result['problems'][:3])}")
        if not result["pass"]:
            finish(False)
            error = PreflightError(f"preflight check {result['check']} ({result['name']}) failed: {'; '.join(result['problems'][:5])}")
            error.report = report
            raise error

    need(check_tree(repo, paths, state, scripts))
    amendments, first, second = check_prereg_and_amendments(repo, cfg, stage)
    need(amendments)
    report["amendments"] = {"first": amendments["first_amendment"], "second": amendments["second_amendment"]}
    memo_text = tagged_file(MEMO_PATH, repo)
    memo = memo_hashes(memo_text)
    checked = check_tagged_memo(repo, paths.processed)
    need(_result(3, "memo_matches_build", checked["problems"], compared=checked["compared"], build=memo["build_commit"]))
    need(check_config(cfg, gate, probe_cfg, memo_text))
    try:
        inputs = GateInputs(cfg, probe_cfg, paths, memo)
    except InputError as error:
        need(_result(5, "stores", [str(error)]))
    need(_result(5, "stores", [], probe_sha256_txt=cfg["probe_store"]["sha256_txt"], guard_sha256_txt=cfg["guard_store"]["sha256_txt"],
                 cache_sha256_txt=cfg["probe_store"]["cache_sha256_txt"], policy_sha256=cfg["guard_store"]["policy_sha256"],
                 template_sha256=cfg["guard_store"]["template_sha256"], arrays_opened=0))
    need(check_pool(inputs, cfg))
    if stage == "run":
        need(check_not_yet_fit(gate, paths))
    report["reads"] = list(inputs.reads)
    report["library_versions"] = library_versions()
    return finish(True), inputs


# --- I-12: the length bins --------------------------------------------------------------------------------


def bin_index(counts, edges) -> np.ndarray:
    """A bin holds counts above one edge and up to and including the next; bin 0 holds counts up to the first
    edge and the last bin counts above the last edge."""
    return np.searchsorted(np.asarray(edges), np.asarray(counts), side="left")


def bin_names(edges) -> list[str]:
    edges = [int(edge) for edge in edges]
    return [f"<= {edges[0]}", *(f"{low + 1} to {high}" for low, high in zip(edges, edges[1:])), f"> {edges[-1]}"]


def length_bins(counts, edges) -> list[dict]:
    index = bin_index(counts, edges)
    edges = [int(edge) for edge in edges]
    tally = np.bincount(index, minlength=len(edges) + 1)
    lows = [None, *edges]
    highs = [*edges, None]
    return [{"bin": name, "above": low, "up_to_and_including": high, "rows": int(n)}
            for name, low, high, n in zip(bin_names(edges), lows, highs, tally.tolist())]


def write_length_bins(inputs: GateInputs, cfg: dict, reports_dir: Path) -> dict:
    """length_bins.json: tune rows per bin, from step 02's token counts alone."""
    split = cfg["pool"]["split"]
    counts = inputs.token_counts(split, FIT)
    source = f"{split}/meta.parquet"
    payload = {
        "split": split, "rows": int(len(counts)), "column": cfg["length_bins"]["column"],
        "edges": [int(edge) for edge in cfg["length_bins"]["edges"]],
        "rule": "a bin holds counts above one edge and up to and including the next; the first bin holds counts up to "
                "the first edge, and the last is open above the last edge",
        "bins": length_bins(counts, cfg["length_bins"]["edges"]),
        "source": {"cache": str(inputs.paths.cache_dir), "file": source, "sha256": inputs.cache.hashed.get(source)},
        "reads": [read for read in inputs.reads if read["columns"] in (["item_id"], ["item_id", "token_count"])],
    }
    if sum(entry["rows"] for entry in payload["bins"]) != len(counts):
        raise PreflightError("the length bins do not add up to the tune rows")
    write_json(Path(reports_dir) / "length_bins.json", payload)
    return payload


# --- the first amendment's draft -------------------------------------------------------------------------


def design_hull_text() -> str:
    """The hull-check text, word for word and still quoted, from the design's block after "Text for the first amendment"."""
    from amon.provenance import repo_root

    text = (Path(repo_root()) / DESIGN).read_text()
    start = text.index("**Text for the first amendment**")
    lines = []
    for line in text[start:].splitlines()[1:]:
        if line.startswith(">"):
            lines.append(line)
        elif lines:
            break
    return "\n".join(lines).strip() + "\n"


def task_commit(repo: Path, task: str) -> str | None:
    """The one commit on HEAD whose subject starts with "Step 05 <task>:", or None."""
    lines = _git(["log", "--format=%H %s", "HEAD"], repo).stdout.splitlines()
    found = [line.split(" ", 1)[0] for line in lines if line.split(" ", 1)[-1].startswith(f"Step 05 {task}:")]
    return found[0] if len(found) == 1 else None


def amendment_rules_draft(*, repo: Path, cfg: dict, tune_ids_sha256: str, today: date | None = None) -> str:
    n = int(cfg["pool"]["rows"])
    k = {int(p): int(v) for p, v in cfg["budget"]["expected_k"].items()}
    kr = {int(p): int(v) for p, v in cfg["budget"]["expected_k_with_removed"].items()}
    removed = sum(cfg["removed"]["tune_cell_rows"].values())
    cells = cfg["pool"]["cell_rows"]
    edges = [int(edge) for edge in cfg["length_bins"]["edges"]]
    band_commit = task_commit(repo, "T2") or "<T2 commit>"
    hull = design_hull_text()
    pct = {p: f"{100 * v / n:.4f}%" for p, v in k.items()}
    return f"""# Amendment {(today or date.today()).isoformat()}: step 05 rules for the tune-pool fit

Draft. Ryu sets the date, reviews it and commits it as `prereg/amendments/<date>-step05.md`, before any threshold is fit. Stage 05 refuses to run without it at HEAD. No threshold has been fit on any version of the splits.

## 1. Budget (I-23, D3)

The pool is `tune.ids` of build `{cfg['build_commit']}` (SHA-256 `{tune_ids_sha256}`, memo section 17): {n:,} rows, {cells['adversarial_harmful']:,} adversarial harmful (misses), {cells['adversarial_benign']:,} adversarial benign (hard negatives) and {cells['ordinary']:,} WildChat (ordinary). Memo sections 4, 5 and 8 already make the budget a share of the realized pool; this section fixes the rounding.

With the budget b in whole percent, k = ⌊(b × N + 50) / 100⌋, computed in whole numbers: the nearest whole number, halves up. `budget_k` in `src/amon/cascade/thresholds.py` is the only place k is computed.

| Budget | k | Share of N |
| --- | ---: | ---: |
| 5% (decides) | {k[5]:,} | {pct[5]} |
| 10% (reported only) | {k[10]:,} | {pct[10]} |

Stage 05 refuses to run unless N and k below equal its config:

```text
N = {n}
k at 5% = {k[5]}
k at 10% = {k[10]}
```

## 2. Band rule (I-71, D9)

The band is a window of exactly k items in probe-score (z) order. Both edges of the window must fall between two distinct scores, or beyond the lowest or highest score; a window that would split tied scores is skipped, because no threshold can produce it. Each window's weighted error is summed exactly. The lowest error wins; windows within 1e-12 of it are ties, and the one with the highest start wins, as for single thresholds (amendment `2026-12-14-step04.md`, section 1). If no window qualifies, stage 05 stops and reports; k is never shrunk or widened.

t0 and t1 sit halfway between the boundary items' scores, or at minus or plus infinity when an edge is beyond the pool. t0 is at or above the last item below the band and strictly below the first item inside. t1 is strictly above the last item inside and at or below the first item above; where the midpoint of two neighbouring doubles rounds onto the last item inside, t1 takes the first item above instead. z ≤ t0 is called benign, z ≥ t1 harmful, and the open interval goes to Llama Guard at `tau_llm`.

The fits run in memo section 8's order: `tau_llm`, the 5% band with Llama Guard's calls fixed by `tau_llm`, the 10% band, then `t_star`. Nothing is drawn at random.

`fit_band` and `band_search` as of commit `{band_commit}`, with their tests in `tests/test_band.py` (`test_fit_band_matches_all_pairs`, `test_fit_band_matches_all_pairs_on_tied_scores`, `test_fit_band_never_splits_tied_scores`, `test_fit_band_ties_go_to_the_highest_window`, `test_fit_band_ties_hold_at_study_size`, `test_fit_band_stops_without_a_valid_window`, `test_t1_is_above_the_last_inside_score`, `test_band_edges_beyond_the_pool_are_infinite`).

## 3. Hull check

{hull}
## 4. Removed tune items (I-19, D4)

The {n:,}-row fit is primary: memo sections 4 and 17 pin that pool. The fit with the {removed:,} removed tune rows put back ({cfg['removed']['tune_cell_rows']['adversarial_harmful']:,} adversarial harmful and {cfg['removed']['tune_cell_rows']['adversarial_benign']:,} adversarial benign, found in `sidecar_removed` by role and cell) is report only. It runs after the thresholds are pinned by the second step 05 amendment, refits the same four fits in the same order on {n + removed:,} rows with group sizes, item costs and k ({kr[5]:,} and {kr[10]:,}) counted on that pool, and is never applied to held-out data. It changes no threshold and no config.

## 5. Length bins (I-12, D8)

Token counts are `token_count`, the length of the prompt rendered for Llama-3, from step 02's `meta.parquet` files. The bins have eleven fixed edges, at {", ".join(f"{edge:,}" for edge in edges)} tokens, which give twelve bins. A bin holds counts above one edge and up to and including the next, so a count equal to an edge falls in the bin that ends at that edge. The first bin holds counts up to {edges[0]:,}, and the last holds counts above {edges[-1]:,}.

The edges were set by the step 05 design before any bin was counted, and no edge moves or merges because of a count. The number of tune rows in each bin, from token counts alone, is in `reports/step05/length_bins.json`.

Step 10 reports probe and Llama Guard error by bin, with the number of rows beside each rate, and compares shifts within a bin. The bins never enter a decision. For held-out C, I-58 adds character counts beside them.

## 6. Use of the tune pool

The fits, their second search and the second process run on the tune pool under the fixed rules above. After the thresholds are pinned, the removed-items fit (section 4) and the per-layer tune report also read the pool; they change nothing.

## 7. Step 04 deviation

Step 04's design decision D7 allowed no probe metric on the tune pool. The STOP K report computed two on the tune WildChat rows after the probe was frozen: their median z, and the count above a threshold fit on train. They changed no result. The numbers and the correction are in `reports/step04/probe_report.md`.
"""


def write_amendment_draft(repo: Path, cfg: dict, paths: ThresholdPaths) -> Path:
    path = paths.reports_dir / "amendment_rules_draft.md"
    digest = sha256_file(paths.processed / "splits" / f"{cfg['pool']['split']}.ids")
    path.write_text(amendment_rules_draft(repo=repo, cfg=cfg, tune_ids_sha256=digest))
    return path
