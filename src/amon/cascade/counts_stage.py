"""Stage 06 (design T11): the rehearsal's two parts and the held-out run.

- `rehearse`: part 1 runs the whole computation on a synthetic study at the config's size, with planted counts,
  clustering and faults; part 2 runs the tune side on the real stores and reads only item_id, in_gate_pool and
  is_multiturn on held-out splits. Part 2's results go to the sealed scratch reports/step06/rehearsal/; rehearsal.json
  and stop_q.json say pass or fail.
- `run`: the held-out run. It refuses without the approved rehearsal, writes the marker before its first held-out
  count, computes in a scratch folder, runs itself again in a second process, writes the manifest, runs verify, and
  moves the store into place only when all sixteen checks pass. stop_r.json holds the allowlisted fields only.

Every line the stage logs is on LOG_RE's allowlist; a line that is not stops the stage before it is printed.
"""

from __future__ import annotations

import json
import os
import platform
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cascade import counts_build as cb
from amon.cascade.counts_store import (FINDER_FILES, PROJECTION_BASIS, SealError, StoreWriter, check_entries, json_bytes, publish,
                                       remove_finder_files, scan_for_values, sealed_payload, write_hash_list)
from amon.provenance import git_state, library_versions, sha256_file

LOG_RE = re.compile(r"^(check|verify) \d+ [a-z_]+: (pass|FAIL)$"
                    r"|^part [12] [a-z_]+: (pass|FAIL)$"
                    r"|^lap [a-z_0-9]+: \d+\.\d s$"
                    r"|^(marker|store|scratch|rehearsal|stop_q|stop_r) written: \S+$"
                    r"|^scratch (removed|kept): \S+$")
SCRATCH_COUNTS = "counts"
SCRATCH_TWIN = "twin"
DEFF_SHAPE = {"a1_templates": 100, "a1_requests": 200, "a2_in": 877, "a2_out": 449}   # the design's planted cases
DEFF_B = 2000
DEFF_TOLERANCE = 0.15
SKIP_IN_TWIN = ("manifest.json", "checks/determinism.json", "checks/recount.json", "verify/report.json", "sha256.txt")


class StageError(RuntimeError):
    """The stage stopped. The message names the step or check, never a value."""


def allowed_log(line: str) -> bool:
    return bool(LOG_RE.match(line))


class Log:
    """Every line checked against the allowlist before it is printed."""

    def __init__(self, sink=print):
        self.sink, self.lines = sink, []

    def __call__(self, line: str) -> None:
        if not allowed_log(line):
            raise SealError("a log line is not on the allowlist")
        self.lines.append(line)
        self.sink(line)


def _peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    scale = 1 / (1024 * 1024) if sys.platform == "darwin" else 1 / 1024     # bytes on macOS, KiB on Linux
    return round(max(peak, children) * scale, 1)


def _laps(log):
    laps, mark = {}, [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        laps[name] = round(now - mark[0], 1)
        mark[0] = now
        log(f"lap {name}: {laps[name]:.1f} s")

    return laps, lap


# --- frames ------------------------------------------------------------------------------------------------------


def read_frames(inputs, splits) -> dict[str, pd.DataFrame]:
    """Each split on its own, in .ids order, through GateInputs under step06_counts."""
    return {split: inputs.frame(split, cb.COLUMNS[split], cb.PURPOSE).assign(split=split) for split in splits}


def _ids_to_scan(frame: pd.DataFrame, column: str) -> tuple[list[str], int]:
    """The distinct values of `column` to scan for, and how many rows were skipped because their value is their own
    row's item_id. The build sets a WildChat row's user_id (and so its group_id) to its item_id when the row has no
    user id (src/amon/data/build.py); item_id is an allowed column, so that value is no leak. A value is skipped only
    when every row that carries it carries its own item_id."""
    values = frame[column].fillna("").astype(str)
    own = values.to_numpy() == frame["item_id"].astype(str).to_numpy()
    real = {v for v in values[~own] if v}
    skipped_values = {v for v in values[own] if v} - real
    return sorted(real), int(sum(1 for v in values[own] if v in skipped_values))


def scan_values(frames: dict, cfg: dict) -> tuple[dict[str, list[str]], dict[str, int]]:
    """The real held-out C user ids and tune WildChat group ids, held in memory for the scan (Ryu's A3), and the
    number of rows skipped by kind because the id is the row's own item_id (reported in verify/report.json only)."""
    marks, skipped = {"user_id": [], "group_id": []}, {"user_id": 0, "group_id": 0}
    if "heldout_C" in frames:
        marks["user_id"], skipped["user_id"] = _ids_to_scan(frames["heldout_C"], "user_id")
    tune = frames.get("tune")
    if tune is not None:
        wild = tune.loc[tune["cell"] == cfg["descriptive"]["tune"]["wildchat_cell"]]
        marks["group_id"], skipped["group_id"] = _ids_to_scan(wild, "group_id")
    return marks, skipped


def compute(frames: dict, pins: dict, thresholds: dict, cfg: dict, weights: dict, *, held: bool = True) -> dict:
    tune = cb.tune_side(frames, thresholds, cfg, weights)
    if not held:
        return {k: v for k, v in tune.items() if not k.startswith("_")}
    side = cb.heldout_side(frames, pins, thresholds, cfg, weights)
    return cb.assemble(tune, side, cfg, thresholds)


def write_outputs(root: Path, outputs: dict, store_cfg: dict) -> list[str]:
    return cb.write(outputs, StoreWriter(root, store_cfg))


def same_files(a: Path, b: Path, skip=SKIP_IN_TWIN) -> tuple[bool, list[str]]:
    """Every file under `a` equals its twin under `b`, byte for byte, and neither has a file the other lacks."""
    def names(root):
        return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*")
                      if p.is_file() and p.relative_to(root).as_posix() not in skip and p.name not in FINDER_FILES)

    left, right = names(a), names(b)
    equal = left == right and all((Path(a) / n).read_bytes() == (Path(b) / n).read_bytes() for n in left)
    return equal, left


# --- the second process ----------------------------------------------------------------------------------------


def twin_main(spec_path: str, out: str) -> None:
    """The second process: it opens the inputs again and writes the same files."""
    from amon.cascade.config import threshold_paths
    from amon.cascade.counts_synthetic import load

    spec = json.loads(Path(spec_path).read_text())
    out = Path(out)
    cfg = spec["cfg"]
    if spec["kind"] == "synthetic":
        frames = load(Path(spec["root"]), spec["store_pins"], spec["splits"])
        reads = []
    else:
        from amon.cascade.inputs import open_gate

        tcfg = spec["tcfg"]
        inputs, _, thresholds, _ = open_gate(Path(spec["repo"]), cfg=tcfg, probe_cfg=spec["probe_cfg"], gate=spec["gate"],
                                             paths=threshold_paths(tcfg, Path(spec["data_root"])), language=spec["language"])
        if thresholds != spec["thresholds"]:
            raise StageError("the second process read other thresholds")
        frames = read_frames(inputs, spec["splits"])
        reads = list(inputs.reads)
    outputs = compute(frames, spec["pins"], spec["thresholds"], cfg, spec["weights"], held=spec["held"])
    write_outputs(out / "files", outputs, cfg["store"])
    (out / "facts.json").write_text(json.dumps({"pid": os.getpid(), "reads": reads, "peak_mb": _peak_mb()}))


def run_twin(spec: dict, folder: Path) -> dict:
    folder.mkdir(parents=True)
    (folder / "spec.json").write_text(json.dumps(spec, default=str))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    code = "import sys; from amon.cascade.counts_stage import twin_main; twin_main(sys.argv[1], sys.argv[2])"
    done = subprocess.run([sys.executable, "-c", code, str(folder / "spec.json"), str(folder / "out")], env=env,
                          capture_output=True, text=True)
    if done.returncode != 0:
        (folder / "stderr.txt").write_text(done.stderr or "")        # sealed with the folder: never printed
        (folder / "stdout.txt").write_text(done.stdout or "")
        raise StageError(f"the second process failed with exit code {done.returncode}; its error is in {folder / 'stderr.txt'}")
    return json.loads((folder / "out" / "facts.json").read_text())


# --- shared by part 1 and the run --------------------------------------------------------------------------------


class LoadedFrames:
    """GateInputs.frames over frames already loaded (part 1's synthetic study), so preflight check 5 runs as written."""

    def __init__(self, frames: dict):
        self._frames = frames

    def frames(self, splits, columns, purpose: str) -> pd.DataFrame:
        per_split = columns if isinstance(columns, dict) else {split: columns for split in splits}
        return pd.concat([self._frames[split][["item_id", *per_split[split]]].assign(split=split) for split in splits],
                         ignore_index=True)


def requested_reads(splits) -> list[dict]:
    """The reads read_frames asks GateInputs for: item_id and counts_build.COLUMNS on each split, under step06_counts.
    Part 1 hands these to verify check 14, as the run hands it GateInputs' log."""
    return [{"split": split, "columns": sorted({"item_id", *cb.COLUMNS[split]}), "purpose": cb.PURPOSE} for split in splits]


def record_determinism(root: Path, cfg: dict, equal: bool, compared: list[str], twin_pid: int) -> None:
    StoreWriter(root, cfg["store"]).json("checks/determinism.json", {"pids": [os.getpid(), twin_pid], "equal": equal, "files": compared})


def stop_r_draft(root: Path, state: dict) -> dict:
    """stop_r.json's fields that come from the store, before verify."""
    condition = json.loads((root / "condition_a.json").read_text())
    return {"stage": "run", "commit": state["commit"], "code_dirty": state["dirty"], "condition_a_pass": bool(condition["pass"]),
            "condition_a_verdicts": [{"set": name, "llm_lower": bool(row["llm_lower"])} for name, row in sorted(condition["sets"].items())],
            "deff_below_one": bool(json.loads((root / "counts_A.json").read_text())["deff_below_one"])}


def scratch_files(*folders: Path) -> list[Path]:
    return [p for folder in folders for p in Path(folder).rglob("*") if p.is_file() and p.name not in FINDER_FILES]


# --- rehearsal part 1: the synthetic study -----------------------------------------------------------------------


def _check(name: str, passed: bool) -> dict:
    return {"check": name, "pass": bool(passed)}


def planted_counts_match(root: Path, expected: dict) -> bool:
    files = {"A": "counts_A.json", "B": "counts_B.json", "C": "counts_C.json", "A2_multiturn": "multiturn_A2.json"}
    for name, file in files.items():
        payload, want = json.loads((root / file).read_text()), expected[name]
        whole = payload["condition_a"]["whole_numbers"]
        if payload["n"] != want["N"] or whole["probe"] != want["probe_errors"] or whole["llm"] != want["llm_errors"]:
            return False
        for budget in ("5", "10"):
            if any(payload["budgets"][budget][key] != want[budget][key] for key in ("D", "F", "U", "I", "R")):
                return False
    return True


def deff_cases(cfg: dict, thresholds: dict, weights: dict) -> dict[str, bool]:
    """A at the study's shape, three ways: F on a tenth of the templates (DEFF about 200), 19 or 21 F per template
    (about 0.056, flagged), and 20 F on every template (the zero-variance rule gives 1)."""
    from amon.cascade.counts_synthetic import build

    shaped = json.loads(json.dumps(cfg))
    shaped["pool"].update(DEFF_SHAPE, a=DEFF_SHAPE["a1_templates"] * DEFF_SHAPE["a1_requests"] + DEFF_SHAPE["a2_in"])
    results = {}
    for case in ("clustered", "even", "equal"):
        syn = build(shaped, thresholds, case=case, a2_f=False)
        a = pd.concat([syn.frames["heldout_A1"], syn.frames["heldout_A2"].loc[syn.frames["heldout_A2"]["in_gate_pool"]]], ignore_index=True)
        schemes = {"templates": cb.a_plan(a, "template_id"), "items": cb.a_plan(a, None)}
        payload, boots, _ = cb.summarize("A", a, thresholds, weights, metric="rate", schemes=schemes, decides="templates", B=DEFF_B,
                                         seed=int(cfg["bootstrap"]["seed"]), label="decides")
        cb.add_deff_and_gain(payload, boots, clustered="templates", items="items", weight=5.0, factor=float(cfg["gain"]["factor"]))
        value, flagged = payload["deff"], payload["deff_below_one"]
        if case == "clustered":
            results["deff_clustered"] = abs(value - DEFF_SHAPE["a1_requests"]) <= DEFF_TOLERANCE * DEFF_SHAPE["a1_requests"] and not flagged
        elif case == "even":
            n1, p = DEFF_SHAPE["a1_templates"] * DEFF_SHAPE["a1_requests"], 0.1
            want = DEFF_SHAPE["a1_templates"] / (n1 * p * (1 - p))
            results["deff_even_flagged"] = abs(value - want) <= DEFF_TOLERANCE * want and flagged is True
        else:
            results["deff_equal_is_one"] = value == 1.0 and payload["deff_detail"]["zero_variance"] is not None
    return results


def planted_faults(work: Path, syn, pins: dict, thresholds: dict, cfg: dict, weights: dict) -> dict[str, bool]:
    """Each fault must stop the stage: a multi-turn row in the pool, a true flag on a B row, a changed byte in each
    synthetic store."""
    from amon.cascade.counts_pool import PoolError
    from amon.cascade.counts_synthetic import STORES, SyntheticError, load

    out = {}
    for name, split, change in (("fault_multiturn_in_pool", "heldout_A2", "multi"), ("fault_b_in_pool", "heldout_B", "b")):
        frames = {k: v.copy() for k, v in syn.frames.items()}
        frame = frames[split]
        row = frame.index[frame["is_multiturn"].astype(bool)][0] if change == "multi" else frame.index[0]
        frame.loc[row, "in_gate_pool"] = True
        try:
            cb.heldout_side(frames, pins, thresholds, cfg, weights)
            out[name] = False
        except PoolError:
            out[name] = True
    for store in STORES:
        copy = work / f"fault_{store}"
        shutil.copytree(work / "stores", copy)
        target = next(p for p in sorted((copy / store).iterdir()) if p.name != "sha256.txt")
        data = bytearray(target.read_bytes())
        data[len(data) // 2] ^= 0x01
        target.write_bytes(bytes(data))
        try:
            load(copy, syn.pins, list(syn.frames))
            out[f"fault_changed_byte_{store}"] = False
        except SyntheticError:
            out[f"fault_changed_byte_{store}"] = True
        shutil.rmtree(copy)
    return out


def part1(work: Path, cfg: dict, thresholds: dict, weights: dict, log, *, repo: Path, paths, tcfg: dict, gate: dict,
          state: dict, preflight: dict, configs_start: dict, started) -> tuple[list[dict], dict]:
    """The synthetic study, end to end, through the held-out run's own functions: compute and write_outputs, the
    second process, the determinism record, the manifest, the stop_r draft and run_verify with the leak scan. Every
    verify check runs; all but check 3 (rehearsal), which needs the approved rehearsal block, become part 1 checks.
    Returns (checks, timings and memory)."""
    from amon.cascade import counts_verify as verify
    from amon.cascade.counts_preflight import check_pool, step06_code
    from amon.cascade.counts_synthetic import build, load, write_stores

    laps, lap = _laps(log)
    if work.exists():
        shutil.rmtree(work)             # synthetic, never sealed: a fresh rehearsal starts from nothing
    work.mkdir(parents=True)
    syn = build(cfg, thresholds, case="clustered")
    syn.pins = write_stores(work / "stores", syn)
    splits = list(syn.frames)
    frames = load(work / "stores", syn.pins, splits)
    lap("synthetic_build")
    pins = {key: int(cfg["pool"][key]) for key in ("a1_in", "a2_in", "a2_out", "a")}
    pool = check_pool(LoadedFrames(frames), pins)
    outputs = compute(frames, pins, thresholds, cfg, weights)
    root = work / "store"
    written = write_outputs(root, outputs, cfg["store"])
    lap("synthetic_run")
    facts = run_twin({"kind": "synthetic", "root": str(work / "stores"), "store_pins": syn.pins, "pins": pins, "splits": splits,
                      "cfg": cfg, "thresholds": thresholds, "weights": weights, "held": True}, work / "twin")
    equal, compared = same_files(root, work / "twin" / "out" / "files")
    record_determinism(root, cfg, equal, compared, facts["pid"])
    lap("synthetic_second_process")
    checks = [_check("planted_counts", planted_counts_match(root, syn.expected))]
    checks += [_check(name, ok) for name, ok in deff_cases(cfg, thresholds, weights).items()]
    lap("deff_cases")
    checks += [_check(name, ok) for name, ok in planted_faults(work, syn, pins, thresholds, cfg, weights).items()]
    checks.append(_check("second_process_same_bytes", equal))
    draft = stop_r_draft(root, state)
    sealed = True
    try:
        sealed_payload("stop_r", draft)
    except SealError:
        sealed = False
    try:
        sealed_payload("stop_r", {**draft, "rates": {"A": 0.1}})
        sealed = False
    except SealError:
        pass
    checks.append(_check("seal_allowlist", sealed))
    lap("synthetic_checks")
    reads = requested_reads(splits)
    configs = {name: (configs_start.get(name), digest) for name, digest in _config_hashes(repo).items()}
    StoreWriter(root, cfg["store"]).json("manifest.json", manifest(
        repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, gate=gate, state=state, preflight=preflight, inputs=None, reads=reads,
        configs={k: {"start": a, "end": b} for k, (a, b) in configs.items()}, started=started,
        files={name: sha256_file(root / name) for name in sorted(written)}))
    marks, skipped = scan_values(frames, cfg)
    del frames
    summary = verify.run_verify(root=root, run={"commit": state["commit"], "preflight_pass": preflight["pass"], "pool": pool["counts"]},
                                paths=paths, cfg=cfg, tcfg=tcfg, gate=gate, thresholds=thresholds, repo=repo, reads=reads,
                                code_files=step06_code(repo), files=scratch_files(root, work / "twin"), marks=marks, skipped=skipped,
                                configs=configs, stop_r=draft, logs=list(log.lines), allowed_log=allowed_log)
    del marks
    checks += [_check(f"store_{c['name']}", c["pass"]) for c in summary["checks"] if c["name"] != "rehearsal"]
    checks.append(_check("preflight_pool", pool["pass"]))
    lap("synthetic_verify")
    for check in checks:
        log(f"part 1 {check['check']}: {'pass' if check['pass'] else 'FAIL'}")
    return checks, {"laps": laps, "second_process_peak_mb": facts["peak_mb"]}


# --- rehearsal part 2: the real tune side --------------------------------------------------------------------------


def tune_recount(frames: dict, payload: dict, thresholds: dict, cfg: dict, weights: dict) -> bool:
    """A second implementation of the tune comparison: pandas on an item table remade from z and log_odds."""
    from amon.cascade.counts_compute import calls
    from amon.cascade.counts_verify import recount_table
    from amon.cascade.frontier import integer_costs

    tune = frames["tune"]
    adversarial = tune.loc[tune["cell"].isin(list(cfg["sets"]["tune_adversarial"]["cells"]))].reset_index(drop=True)
    called = calls(adversarial["z"].to_numpy(dtype=np.float64), adversarial["log_odds"].to_numpy(dtype=np.float64),
                   adversarial["label"].to_numpy().astype(np.int64), thresholds)
    table = cb.item_table(adversarial, called, list(cfg["store"]["item_columns"]))
    mine = recount_table(table, thresholds)
    if not mine["stored_calls_agree"] or any(not mine[b]["stored_outcomes_agree"] for b in ("5", "10")):
        return False
    for budget in ("5", "10"):
        if any(payload["budgets"][budget][k] != mine[budget][k] for k in ("D", "F", "U", "I", "R", "probe_errors_inside_band")):
            return False
    costs, denominator = integer_costs(table["group"].astype(str).to_numpy(), weights)
    y = table["label"].to_numpy()
    whole = payload["condition_a"]["whole_numbers"]
    return (whole["denominator"] == denominator and whole["probe"] == int(costs[table["probe_pred"].to_numpy() != y].sum())
            and whole["llm"] == int(costs[table["llm_pred"].to_numpy() != y].sum()))


def known_facts(frames: dict, thresholds: dict, tcfg: dict, cfg: dict) -> bool:
    """The bands defer exactly k of the tune rows at 5% and 10%, and the stated number of 5% deferrals lie above t_star."""
    z = frames["tune"]["z"].to_numpy(dtype=np.float64)
    k = {int(p): int(n) for p, n in tcfg["budget"]["expected_k"].items()}
    d5 = (z > thresholds["t0"]) & (z < thresholds["t1"])
    d10 = (z > thresholds["t0_10"]) & (z < thresholds["t1_10"])
    above = int(np.sum(d5 & (z > thresholds["t_star"])))
    return int(d5.sum()) == k[5] and int(d10.sum()) == k[10] and above == int(cfg["rehearsal_facts"]["deferred_above_t_star_5"])


def part2(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, inputs, thresholds: dict, log) -> tuple[list[dict], dict]:
    """The tune side on the real stores. Its files go to the sealed scratch; the checks say pass or fail."""
    laps, lap = _laps(log)
    frames = read_frames(inputs, cb.TUNE_SIDE)
    lap("tune_read")
    outputs = compute(frames, {}, thresholds, cfg, gate["weights"], held=False)
    sealed = paths.rehearsal_dir
    if sealed.exists():
        raise StageError(f"{sealed} remains from an earlier rehearsal; move it aside unopened")
    write_outputs(sealed, outputs, cfg["store"])
    lap("tune_side")
    facts = run_twin({"kind": "tune", "repo": str(repo), "tcfg": tcfg, "probe_cfg": probe_cfg, "gate": gate, "cfg": cfg,
                      "data_root": str(paths.data_root), "language": {"file": str(paths.language_file), "sha256": cfg["language_groups"]["sha256"]},
                      "pins": {}, "thresholds": thresholds, "weights": gate["weights"], "splits": list(cb.TUNE_SIDE), "held": False},
                     paths.reports_dir / "rehearsal_twin")
    equal, _ = same_files(sealed, paths.reports_dir / "rehearsal_twin" / "out" / "files")
    shutil.rmtree(paths.reports_dir / "rehearsal_twin")
    lap("tune_second_process")
    heldout = [read for read in [*inputs.reads, *facts["reads"]] if read["split"] in cb.HELD_OUT]
    flags_only = all(set(read["columns"]) <= {"item_id", "in_gate_pool", "is_multiturn"} for read in heldout)
    files = [p for p in sealed.rglob("*") if p.is_file()]
    checks = [_check("known_facts", known_facts(frames, thresholds, tcfg, cfg)),
              _check("second_implementation", tune_recount(frames, outputs["json"]["tune_side.json"]["condition_a_tune_adversarial"],
                                                           thresholds, cfg, gate["weights"])),
              _check("second_process_same_bytes", equal),
              _check("heldout_reads_flags_only", flags_only),
              _check("no_group_id_in_outputs", scan_for_values(files, {"group_id": scan_values(frames, cfg)[0]["group_id"]}) == [])]
    lap("tune_checks")
    for check in checks:
        log(f"part 2 {check['check']}: {'pass' if check['pass'] else 'FAIL'}")
    return checks, {"laps": laps, "reads": [*inputs.reads, *(r for r in facts["reads"] if r not in inputs.reads)]}


# --- failures --------------------------------------------------------------------------------------------------

# Raised on purpose, with messages built to name a check, a step or a file and never a value: these keep their message.
DELIBERATE = (StageError,)


def _step(log: Log) -> str:
    """Where the stage was, from its last allowlisted log line: never a value."""
    for line in reversed(log.lines):
        words = line.split()
        if words[0] == "lap":
            return f"after lap {words[1].rstrip(':')}"
        if words[0] in ("check", "verify"):
            return f"after {'preflight' if words[0] == 'check' else 'verify'} check {words[1]}"
        if words[0] == "part":
            return f"after part {words[1]} check {words[2].rstrip(':')}"
        if len(words) > 1 and words[1].startswith("written"):
            return f"after {words[0]} written"
    return "before its first step"


def failure_folder(paths, command: str, log: Log) -> Path:
    """Where a failure's traceback goes: the run's scratch folder once this run has written the marker; otherwise
    reports/step06/failures/, so a failure before any held-out count never leaves a scratch folder behind."""
    if command == "run" and any(line.startswith("marker written:") for line in log.lines):
        return paths.scratch
    return paths.reports_dir / "failures"


def sealed_failure(paths, command: str, log: Log, error: BaseException) -> Path:
    folder = failure_folder(paths, command, log)
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = folder / f"{command}_traceback_{stamp}.txt"
    path.write_text("".join(traceback.format_exception(error)))
    return path


def _guarded(command: str, body, *, paths, sink, **kwargs) -> dict:
    """Run `body`; on any error, write its traceback to a sealed file (failure_folder) first. A deliberate StageError
    or PreflightError keeps its message, which names no value. Any other error is replaced by one naming only the
    step and the error's type."""
    from amon.cache.preflight import PreflightError

    log = Log(sink)
    try:
        return body(paths=paths, log=log, **kwargs)
    except BaseException as error:
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        path = sealed_failure(paths, command, log, error)
        if isinstance(error, (*DELIBERATE, PreflightError)):
            raise
        raise StageError(f"{command} stopped {_step(log)}: {type(error).__name__}; the traceback is sealed in {path}") from None


def rehearse(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None = None, sink=print) -> dict:
    """Both parts, then rehearsal.json and stop_q.json. Refuses once held-out counts may exist."""
    return _guarded("rehearse", _rehearse, paths=paths, sink=sink, repo=repo, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate,
                    state=state)


def _rehearse(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None, log: Log) -> dict:
    from amon.cascade.counts_preflight import run_preflight

    started, clock = datetime.now(timezone.utc), time.perf_counter()
    state = state or git_state(repo)
    configs_start = _config_hashes(repo)
    if paths.marker.exists():
        raise StageError("run_started.json exists: held-out counts may exist, and the rehearsal is over")
    preflight, inputs, thresholds = run_preflight(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate,
                                                  stage="rehearse", state=state, log=log)
    synthetic_checks, synthetic_facts = part1(paths.reports_dir / "rehearsal_synthetic", cfg, thresholds, gate["weights"], log,
                                              repo=repo, paths=paths, tcfg=tcfg, gate=gate, state=state, preflight=preflight,
                                              configs_start=configs_start, started=started)
    tune_checks, tune_facts = part2(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate, inputs=inputs,
                                    thresholds=thresholds, log=log)
    pool = next(c for c in preflight["checks"] if c["check"] == 5)["counts"]
    a2 = "heldout_A2"
    pool_view = {"a1_in": pool.get("heldout_A1_in"), "a2_in": pool.get(f"{a2}_in"), "a2_out": pool.get(f"{a2}_out"), "a": pool.get("a"),
                 "heldout_B_true": pool.get("heldout_B_true", 0), "heldout_C_true": pool.get("heldout_C_true", 0)}
    seconds = round(time.perf_counter() - clock, 1)
    synthetic_seconds = sum(synthetic_facts["laps"].values())
    report = {
        "stage": "rehearse", "commit": state["commit"], "code_dirty": state["dirty"],
        "checks": check_entries(preflight["checks"]),
        "parts": {"synthetic": {"checks": check_entries(synthetic_checks), "pass": all(c["pass"] for c in synthetic_checks)},
                  "tune_side": {"checks": check_entries(tune_checks), "pass": all(c["pass"] for c in tune_checks)}},
        "pool": pool_view,
        "row_counts": {split: len(inputs.ids(split)) for split in (*cb.TUNE_SIDE, *cb.HELD_OUT)},
        "timings": {"synthetic": synthetic_facts["laps"], "tune_side": tune_facts["laps"]},
        "memory": {"peak_rss_mb": _peak_mb(), "second_process_peak_mb": synthetic_facts["second_process_peak_mb"]},
        "projection": {"full_run_seconds": round(synthetic_seconds + sum(tune_facts["laps"].values()), 1),
                       "basis": PROJECTION_BASIS},
        "reads": tune_facts["reads"],
        "heldout_scores_opened": preflight["heldout_scores_opened"] or not next(c for c in tune_checks if c["check"] == "heldout_reads_flags_only")["pass"],
        "pool_amendment": next(c for c in preflight["checks"] if c["check"] == 2)["pool_amendment"]["commit"],
        "rules_amendment": next(c for c in preflight["checks"] if c["check"] == 2)["rules_amendment"]["commit"],
        "started": started.isoformat(), "ended": datetime.now(timezone.utc).isoformat(), "seconds": seconds,
        "machine": {"platform": platform.platform(), "python": platform.python_version()},
    }
    report["pass"] = bool(preflight["pass"] and report["parts"]["synthetic"]["pass"] and report["parts"]["tune_side"]["pass"]
                          and not report["heldout_scores_opened"])
    sealed_payload("stop_q", report)
    path = paths.reports_dir / "rehearsal.json"
    path.write_bytes(json_bytes(report))
    digest = sha256_file(path)
    log(f"rehearsal written: {path}")
    stop = {**report, "rehearsal_sha256": digest, "rehearsed_commit": state["commit"], "hashes": {"rehearsal.json": digest}}
    (paths.reports_dir / "stop_q.json").write_bytes(json_bytes(sealed_payload("stop_q", stop)))
    log(f"stop_q written: {paths.reports_dir / 'stop_q.json'}")
    return stop


# --- the held-out run -----------------------------------------------------------------------------------------


def _config_hashes(repo: Path) -> dict[str, str]:
    return {name: sha256_file(Path(repo) / "configs" / name) for name in ("gate1_counts.yaml", "gate1.yaml", "thresholds.yaml", "probe.yaml")
            if (Path(repo) / "configs" / name).is_file()}


def manifest(*, repo: Path, paths, cfg: dict, tcfg: dict, gate: dict, state: dict, preflight: dict, inputs, reads: list, configs: dict,
             started, files: dict) -> dict:
    from amon.cache.config import MEMO_PATH, TAG, memo_hashes, tagged_file
    from amon.cache.preflight import _git

    memo = memo_hashes(tagged_file(MEMO_PATH, repo))
    amendments = next(c for c in preflight["checks"] if c["check"] == 2)
    from amon.cascade.store import second_amendment

    thresholds_amendment = second_amendment(repo)
    return {
        "commits": {"code": state["commit"], "code_dirty": state["dirty"], "build": memo["build_commit"],
                    "gate1_prereg_tag": _git(["rev-parse", f"{TAG}^{{commit}}"], repo).stdout.strip(),
                    "pool_amendment": amendments["pool_amendment"]["commit"], "rules_amendment": amendments["rules_amendment"]["commit"],
                    "thresholds_amendment": thresholds_amendment["commit"] if thresholds_amendment else None},
        "inputs": {"ids": {split: {"sha256": sha256_file(paths.processed / "splits" / f"{split}.ids"), "memo": digest}
                           for split, digest in memo["splits"].items() if (paths.processed / "splits" / f"{split}.ids").is_file()},
                   "items_parquet": {"sha256": sha256_file(paths.processed / "items.parquet"), "memo": memo["items_sha256"]},
                   "thresholds": {"sha256": sha256_file(paths.thresholds_store / "thresholds.json"), "pin": gate["thresholds"]["sha256"]},
                   "probe_store": {"root": str(paths.probe_store), "sha256_txt": sha256_file(paths.probe_store / "sha256.txt")},
                   "guard_store": {"root": str(paths.guard_store), "sha256_txt": sha256_file(paths.guard_store / "sha256.txt")},
                   "language_groups": {"file": str(paths.language_file), "sha256": sha256_file(paths.language_file)},
                   "cache": {"sha256_txt": sha256_file(paths.cache_dir / "sha256.txt")},
                   "configs": configs, "files": files},
        "method": {"resampling": cfg["resampling"], "B": int(cfg["bootstrap"]["B"]), "seed": int(cfg["bootstrap"]["seed"]),
                   "study_seed": int(cfg["seed"]), "deff": cfg["deff"], "gain": cfg["gain"], "rehearsal_sha256": cfg["rehearsal"]["sha256"],
                   "rehearsed_commit": cfg["rehearsal"]["commit"]},
        "machine": {"platform": platform.platform(), "python": platform.python_version(), "library_versions": library_versions()},
        "run": {"start": started.isoformat(), "end": datetime.now(timezone.utc).isoformat()},
        "reads": reads,
    }


def run_stage(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None = None, sink=print) -> dict:
    """The held-out run, once. Returns stop_r.json's fields. On any failure after the marker, every file is kept."""
    return _guarded("run", _run_stage, paths=paths, sink=sink, repo=repo, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate,
                    state=state)


def _run_stage(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None, log: Log) -> dict:
    from amon.cascade import counts_verify as verify
    from amon.cascade.counts_preflight import run_preflight, step06_code

    started, clock = datetime.now(timezone.utc), time.perf_counter()
    state = state or git_state(repo)
    configs_start = _config_hashes(repo)
    if paths.scratch.exists():
        raise StageError(f"{paths.scratch} remains from an earlier run; a rerun needs a dated amendment")
    preflight, inputs, thresholds = run_preflight(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate,
                                                  stage="run", state=state, log=log)
    amendments = next(c for c in preflight["checks"] if c["check"] == 2)
    from amon.cascade.counts_pool import pool_amendment

    pins = pool_amendment(repo)["pins"]
    laps, lap = _laps(log)
    frames = read_frames(inputs, cb.TUNE_SIDE)
    lap("tune_read")
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    paths.marker.write_bytes(json_bytes({"commit": state["commit"], "started": started.isoformat(), "pid": os.getpid(),
                                         "note": "written before the first held-out count; a rerun needs a dated amendment"}))
    log(f"marker written: {paths.marker}")
    frames.update(read_frames(inputs, cb.HELD_OUT))
    marks, skipped = scan_values(frames, cfg)
    lap("heldout_read")
    outputs = compute(frames, pins, thresholds, cfg, gate["weights"])
    del frames
    root = paths.scratch / SCRATCH_COUNTS
    written = write_outputs(root, outputs, cfg["store"])
    lap("counts")
    facts = run_twin({"kind": "run", "repo": str(repo), "tcfg": tcfg, "probe_cfg": probe_cfg, "gate": gate, "cfg": cfg,
                      "data_root": str(paths.data_root), "language": {"file": str(paths.language_file), "sha256": cfg["language_groups"]["sha256"]},
                      "pins": pins, "thresholds": thresholds, "weights": gate["weights"], "splits": [*cb.TUNE_SIDE, *cb.HELD_OUT], "held": True},
                     paths.scratch / SCRATCH_TWIN)
    equal, compared = same_files(root, paths.scratch / SCRATCH_TWIN / "out" / "files")
    record_determinism(root, cfg, equal, compared, facts["pid"])
    writer = StoreWriter(root, cfg["store"])
    lap("second_process")
    reads = [*inputs.reads, *(read for read in facts["reads"] if read not in inputs.reads)]
    files = {name: sha256_file(root / name) for name in sorted(written)}
    configs = {name: (configs_start.get(name), digest) for name, digest in _config_hashes(repo).items()}
    writer.json("manifest.json", manifest(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, gate=gate, state=state, preflight=preflight,
                                          inputs=inputs, reads=reads, configs={k: {"start": a, "end": b} for k, (a, b) in configs.items()},
                                          started=started, files=files))
    draft = stop_r_draft(root, state)
    remove_finder_files(paths.scratch)
    every = scratch_files(paths.scratch) + [paths.marker]
    summary = verify.run_verify(root=root, run={"commit": state["commit"], "preflight_pass": preflight["pass"],
                                                "pool": next(c for c in preflight["checks"] if c["check"] == 5)["counts"]},
                                paths=paths, cfg=cfg, tcfg=tcfg, gate=gate, thresholds=thresholds, repo=repo, reads=reads,
                                code_files=step06_code(repo), files=every, marks=marks, skipped=skipped,
                                configs={k: v for k, v in configs.items()}, stop_r=draft, logs=list(log.lines), allowed_log=allowed_log)
    del marks
    lap("verify")
    for check in summary["checks"]:
        log(f"verify {check['check']} {check['name']}: {'pass' if check['pass'] else 'FAIL'}")
    stop = {**draft, "verify": check_entries(summary["checks"]), "pass": summary["pass"],
            "failed_checks": [c["name"] for c in summary["checks"] if not c["pass"]],
            "marker": str(paths.marker), "rehearsal_sha256": cfg["rehearsal"]["sha256"], "rehearsed_commit": cfg["rehearsal"]["commit"],
            "pool_amendment": amendments["pool_amendment"]["commit"], "rules_amendment": amendments["rules_amendment"]["commit"],
            "started": started.isoformat(), "ended": datetime.now(timezone.utc).isoformat(), "seconds": round(time.perf_counter() - clock, 1)}
    if summary["pass"]:
        remove_finder_files(root)
        digest = write_hash_list(root)
        publish(root, paths.store_dir)
        stop["store_sha256_txt"] = digest
        stop["hashes"] = {"counts/sha256.txt": digest}
        log(f"store written: {paths.store_dir}")
    # stop_r.json is written before any clean-up, so a failed clean-up can neither lose it nor turn a pass into a fail.
    (paths.reports_dir / "stop_r.json").write_bytes(json_bytes(sealed_payload("stop_r", stop)))
    log(f"stop_r written: {paths.reports_dir / 'stop_r.json'}")
    if not summary["pass"]:
        raise StageError(f"verify failed: {stop['failed_checks']}; every file is kept under {paths.scratch}")
    clean_scratch(paths.scratch, log)
    return stop


def clean_scratch(scratch: Path, log: Log) -> bool:
    """After a passing run: the second process's files and the then-empty scratch folder go. Best effort: if anything
    stays, the folder is kept and logged, and the run's result is unchanged."""
    try:
        shutil.rmtree(scratch / SCRATCH_TWIN, ignore_errors=False) if (scratch / SCRATCH_TWIN).exists() else None
        remove_finder_files(scratch)
        scratch.rmdir()
    except OSError:
        log(f"scratch kept: {scratch}")
        return False
    log(f"scratch removed: {scratch}")
    return True
