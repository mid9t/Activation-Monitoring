"""Step 05 verify (design: Verification checks). The store is accepted only when all fourteen checks pass.

Every threshold is read back from thresholds.json and applied; the searches run in whole numbers through
frontier.py, which shares no code with the fits. A failed check is reported, never repaired.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from amon.cache.config import forbidden_output
from amon.cache.preflight import _git
from amon.cascade.config import SIX
from amon.cascade.frontier import Frontier, FrontierError, hull_check, integer_costs, tolerance_units
from amon.cascade.store import read_thresholds
from amon.cascade.thresholds import budget_k, cascade_predict, llm_predict
from amon.provenance import sha256_file

CHECKS = ("inputs", "amendment", "pool", "single_thresholds", "band_search", "stored_thresholds", "tie_rule", "hull", "budget",
          "not_the_refit_threshold", "determinism", "guard", "manifest", "outputs")
STUDY_SEED = 20261026
STEP05_FIT = "step05_fit"


def _check(number: int, problems: list[str], **detail) -> dict:
    return {"check": number, "name": CHECKS[number - 1], "pass": not problems, "problems": problems[:50], **detail}


def _units(value: int, D: int) -> float:
    return value / D


# --- checks 3 to 10: the fits, from the file ------------------------------------------------------------


def fit_checks(*, z, log_odds, y, groups, weights: dict, values: dict, facts: dict, cfg: dict, refit_threshold: float) -> tuple[list[dict], dict]:
    """Checks 3 to 10 on one pool, with the thresholds as read back from the file. Returns the checks and the
    details that go to checks/search.json and checks/hull.json."""
    z, log_odds, y, groups = (np.asarray(a) for a in (z, log_odds, y, groups))
    z, log_odds = z.astype(np.float64), log_odds.astype(np.float64)
    n, tolerance = len(z), float(cfg["band"]["tie_tolerance"])
    costs, D = integer_costs(groups, weights)
    slack = tolerance_units(tolerance, D)
    checks, search, hull = [], {"denominator": D, "tolerance": tolerance}, {}

    # 3. Pool.
    problems = []
    sizes = {str(name): int(count) for name, count in zip(*np.unique(groups.astype(str), return_counts=True))}
    want = {cfg["pool"]["cells"][cell]: int(rows) for cell, rows in cfg["pool"]["cell_rows"].items()}
    if n != int(cfg["pool"]["rows"]) or facts.get("n") != n:
        problems.append(f"the pool holds {n} rows, the file says {facts.get('n')}, the config {cfg['pool']['rows']}")
    if sizes != want or facts.get("group_sizes") != sizes:
        problems.append(f"group sizes {sizes}, the file {facts.get('group_sizes')}, the config {want}")
    if int(costs.sum()) != sum(int(w) for w in weights.values()) * D:
        problems.append(f"item costs sum to {Fraction(int(costs.sum()), D)}, not {sum(weights.values())}")
    checks.append(_check(3, problems, rows=n, group_sizes=sizes, cost_sum=str(Fraction(int(costs.sum()), D))))

    # 4. Single thresholds: every cut between distinct scores, in whole numbers.
    problems, single = [], {}
    for name, scores in (("tau_llm", log_odds), ("t_star", z)):
        f = Frontier(scores, np.zeros(n, dtype=np.int64), y, costs, D)
        found = f.windows(0, tolerance)
        cut = values[name]
        benign = int(np.sum(scores <= cut))
        error = int(np.sum(costs * ((scores > cut).astype(np.int64) != y)))
        single[name] = {**found, "stored_error": _units(error, D), "stored_benign": benign}
        if abs(error - found["minimum"]) > slack:
            problems.append(f"{name}: the stored cut's error {error / D!r} differs from the search's minimum {found['minimum'] / D!r}")
        if benign != found["highest_tied_start"]:
            problems.append(f"{name}: the stored cut calls {benign} benign; the highest tied cut calls {found['highest_tied_start']}")
    search["single_thresholds"] = single
    checks.append(_check(4, problems, **{name: {"minimum": entry["minimum_error"], "tied": entry["tied"]} for name, entry in single.items()}))

    # 5 to 9: both bands.
    llm = llm_predict(log_odds, values["tau_llm"])
    frontier = Frontier(z, llm, y, costs, D)
    try:
        curve = frontier.deferral_curve()
        vertices = frontier.hull(curve)
    except FrontierError as error:
        vertices, curve_error = None, str(error)
    else:
        curve_error = None
    bands = {}
    problems5, problems6, problems7, problems8, problems9 = [], [], [], [], []
    for percent, (t0_name, t1_name) in ((5, ("t0", "t1")), (10, ("t0_10", "t1_10"))):
        k_file = (facts.get("budgets") or {}).get(str(percent), {}).get("k")
        k = budget_k(percent, n)
        if k != int(cfg["budget"]["expected_k"][percent]) or k_file != k:
            problems9.append(f"{percent}%: budget_k gives {k}, the config {cfg['budget']['expected_k'][percent]}, the file {k_file}")
        t0, t1 = values[t0_name], values[t1_name]
        try:
            found = frontier.windows(k, tolerance)
        except FrontierError as error:
            problems5.append(f"{percent}%: {error}")
            continue
        pred = cascade_predict(z, llm, t0, t1)
        deferred = int(np.sum((z > t0) & (z < t1)))
        error = int(np.sum(costs * (pred != y)))
        start = int(np.sum(z <= t0))
        entry = {**found, "stored_error": _units(error, D), "stored_deferred": deferred, "stored_start": start}
        bands[str(percent)] = entry
        if abs(error - found["minimum"]) > slack:
            problems5.append(f"{percent}%: the search's minimum is {found['minimum'] / D!r}, the stored band's error {error / D!r}")
        if deferred != k:
            problems6.append(f"{percent}%: the stored band defers {deferred} items, k is {k}")
        if abs(error - found["minimum"]) > slack:
            problems6.append(f"{percent}%: applying the stored t0 and t1 gives {error / D!r}, not the minimum {found['minimum'] / D!r}")
        if start != found["highest_tied_start"]:
            problems7.append(f"{percent}%: the stored band starts after {start} items; the highest tied window after {found['highest_tied_start']}")
        if vertices is None:
            problems8.append(f"{percent}%: {curve_error}")
        else:
            result = hull_check(frontier, vertices, deferred, error, tolerance)
            hull[str(percent)] = result
            if not result["pass"]:
                problems8.append(f"{percent}%: the band is {result['gap']!r} below the hull at {deferred}")
        share, file_share = deferred / n, (facts.get("budgets") or {}).get(str(percent), {}).get("share")
        if deferred != k or file_share != k / n:
            problems9.append(f"{percent}%: realized deferral {deferred} / {n}, the file's share {file_share}, k / N {k / n}")
    search["bands"] = bands
    checks.append(_check(5, problems5, **{p: {"minimum": b["minimum_error"], "windows": b["windows"], "skipped": b["skipped"], "tied": b["tied"]}
                                           for p, b in bands.items()}))
    checks.append(_check(6, problems6, **{p: {"deferred": b["stored_deferred"], "error": b["stored_error"]} for p, b in bands.items()}))
    checks.append(_check(7, problems7, **{p: {"start": b["stored_start"], "highest_tied_start": b["highest_tied_start"]} for p, b in bands.items()}))
    checks.append(_check(8, problems8, **{p: {"gap": h["gap"], "pass": h["pass"]} for p, h in hull.items()}))
    checks.append(_check(9, problems9, **{p: {"deferred": b["stored_deferred"], "share": b["stored_deferred"] / n} for p, b in bands.items()}))

    # 10. t_star is a cut between neighbouring tune scores and is not chosen.json's refit threshold.
    problems = []
    t_star, ordered = values["t_star"], np.sort(z)
    if not np.isinf(t_star):
        i = int(np.searchsorted(ordered, t_star, side="right"))
        if not (0 < i < n and ordered[i - 1] <= t_star < ordered[i]):
            problems.append(f"t_star {t_star!r} does not sit between two neighbouring tune scores")
    if t_star == float(refit_threshold):
        problems.append(f"t_star equals chosen.json's refit threshold {refit_threshold!r}, which was fit on train")
    checks.append(_check(10, problems, t_star=repr(t_star), refit_threshold=repr(float(refit_threshold))))
    return checks, {"search": search, "hull": hull}


# --- checks 1, 2 and 11 to 14: the run ------------------------------------------------------------------


def check_inputs(run: dict, cfg: dict, paths) -> dict:
    problems = [] if run.get("preflight_pass") is True else ["the preflight did not pass"]
    ends = {"probe_store": sha256_file(paths.probe_store / "sha256.txt"), "guard_store": sha256_file(paths.guard_store / "sha256.txt"),
            "cache": sha256_file(paths.cache_dir / "sha256.txt")}
    pins = {"probe_store": cfg["probe_store"]["sha256_txt"], "guard_store": cfg["guard_store"]["sha256_txt"], "cache": cfg["probe_store"]["cache_sha256_txt"]}
    problems += [f"{name}'s sha256.txt is {ends[name]} at the end of the run, the pin is {pins[name]}" for name in pins if ends[name] != pins[name]]
    return _check(1, problems, end=ends)


def check_amendment(run: dict, facts: dict, repo: Path) -> dict:
    """The first amendment was committed before the run started: it is in the run's own commit, and its N and k
    equal the run's."""
    problems = []
    first = run.get("first_amendment")
    if not first:
        return _check(2, ["the run names no first amendment"])
    commit = run["commit"]
    if _git(["merge-base", "--is-ancestor", first["commit"], commit], repo).returncode != 0:
        problems.append(f"the first amendment's commit {first['commit']} is not in the run's commit {commit}")
    if _git(["cat-file", "-e", f"{commit}:{first['path']}"], repo).returncode != 0:
        problems.append(f"{first['path']} is not in the run's commit {commit}")
    ks = {int(p): entry.get("k") for p, entry in (facts.get("budgets") or {}).items()}
    if first.get("n") != facts.get("n") or {int(p): int(k) for p, k in first.get("k", {}).items()} != ks:
        problems.append(f"the amendment states N {first.get('n')} and k {first.get('k')}, the run {facts.get('n')} and {ks}")
    return _check(2, problems, path=first.get("path"), commit=first.get("commit"))


def check_determinism(scratch: Path) -> dict:
    path = Path(scratch) / "checks" / "determinism.json"
    if not path.is_file():
        return _check(11, ["checks/determinism.json is missing"])
    record = json.loads(path.read_text())
    problems = []
    if record.get("equal") is not True or len(set(record.get("sha256", []))) != 1 or record["sha256"][0] != sha256_file(Path(scratch) / "thresholds.json"):
        problems.append("the second process did not write the same thresholds.json")
    if len(set(record.get("pids", []))) != 2:
        problems.append("the two runs did not come from two processes")
    return _check(11, problems, **record)


def check_guard(reads: list[dict], allowed: tuple[str, ...] = (STEP05_FIT,), splits: tuple[str, ...] = ("tune",)) -> dict:
    problems = [f"a read of {read.get('split')} {read.get('columns')} under {read.get('purpose')!r}" for read in reads
                if read.get("purpose") not in allowed or read.get("split") not in splits]
    if not reads:
        problems.append("no guarded read was logged")
    return _check(12, problems, reads=len(reads), splits=sorted({read.get("split") for read in reads}))


def check_manifest(scratch: Path, run: dict) -> dict:
    path = Path(scratch) / "manifest.json"
    if not path.is_file():
        return _check(13, ["manifest.json is missing"])
    manifest = json.loads(path.read_text())
    problems = []
    for name, digest in manifest.get("files", {}).items():
        if not (Path(scratch) / name).is_file() or sha256_file(Path(scratch) / name) != digest:
            problems.append(f"{name} does not match the manifest")
    for name in ("thresholds.json", "checks/search.json", "checks/hull.json", "checks/determinism.json"):
        if name not in manifest.get("files", {}):
            problems.append(f"the manifest does not list {name}")
    commits = manifest.get("commits", {})
    if commits.get("code") != run.get("commit") or commits.get("code_dirty") is not False:
        problems.append(f"the manifest's code commit is {commits.get('code')} dirty {commits.get('code_dirty')}")
    for key in ("build", "gate1_prereg_tag", "step05_amendment"):
        if not commits.get(key):
            problems.append(f"the manifest names no {key} commit")
    draws = manifest.get("draws", {})
    if draws.get("seed") != STUDY_SEED or draws.get("salts") != []:
        problems.append(f"the manifest's seed is {draws.get('seed')} with salts {draws.get('salts')}")
    if not manifest.get("library_versions"):
        problems.append("the manifest has no library versions")
    return _check(13, problems, files=len(manifest.get("files", {})))


def check_outputs(scratch: Path, paths, run: dict, repo: Path) -> dict:
    problems = []
    for path in (scratch, paths.store_dir, paths.reports_dir):
        hit = forbidden_output(path, paths.data_root, repo)
        if hit:
            problems.append(f"{path} resolves under {hit}")
    configs = run.get("configs", {})
    problems += [f"configs/{name} changed during the run" for name, ends in configs.items() if ends.get("start") != ends.get("end")]
    if not configs:
        problems.append("the run recorded no config hashes")
    if _git(["diff", "--quiet", run["commit"], "--", "configs"], repo).returncode != 0:
        problems.append("configs/ differs from the run's commit")
    return _check(14, problems)


def verify_run(*, scratch: Path, repo: Path, paths, cfg: dict, weights: dict, pool: dict, run: dict, refit_threshold: float) -> tuple[dict, dict]:
    """All fourteen checks, reading the thresholds back from scratch/thresholds.json. Returns the report and the
    search and hull details."""
    scratch = Path(scratch)
    values = read_thresholds(scratch / "thresholds.json")
    facts = json.loads((scratch / "thresholds.json").read_text())
    fits, details = fit_checks(z=pool["z"], log_odds=pool["log_odds"], y=pool["y"], groups=pool["groups"], weights=weights, values=values,
                               facts=facts, cfg=cfg, refit_threshold=refit_threshold)
    checks = [check_inputs(run, cfg, paths), check_amendment(run, facts, repo), *fits, check_determinism(scratch),
              check_guard(run.get("reads", [])), check_manifest(scratch, run), check_outputs(scratch, paths, run, repo)]
    checks.sort(key=lambda check: check["check"])
    report = {"pass": all(check["pass"] for check in checks) and len(checks) == len(CHECKS), "checks": checks,
              "thresholds": {name: repr(values[name]) for name in SIX}}
    return report, details
