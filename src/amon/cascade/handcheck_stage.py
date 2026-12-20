"""Step 07 stage: the draw (design: The draw; Outputs; Verification checks; T6, T9).

Order: preflight (load_thresholds, load_counts with (a) passed, the pool A amendment, the rehearsal), the marker,
then the held-out reads under step07_handcheck, the strata, the draw, the store in a scratch folder beside it, a
second process that draws again, the manifest, verify, and only then the hash list and the move into place. Any
failure leaves no store; after the marker, the scratch folder is kept, sealed, beside the store.

Nothing here prints a value: every line goes through the Sink, every refusal names a check, and an unexpected error is
replaced by its type, with its traceback sealed under the hand-check root.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from amon.cascade.counts_store import json_bytes, remove_finder_files
from amon.cascade.handcheck_store import HandcheckWriter, Sink, failure_message, publish, sealed_payload, write_hash_list
from amon.provenance import git_state, sha256_file

PURPOSE = "step07_handcheck"
COMPARED = ("sheet/sample.csv", "sheet/sheet.html", "sheet/labels_template.csv", "sheet/guess_template.csv",
            "sealed/key.csv", "sealed/allocation.json")


class StageError(RuntimeError):
    """Stage 07 refuses or stops. The message names a check and at most a file, never a value."""

    def __init__(self, check: str, file: str | None = None):
        super().__init__(failure_message(check, file))
        self.check = check


def _peak_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024, 1)


# --- reads, strata and the draw --------------------------------------------------------------------------------------


def read_rows(inputs, cfg: dict, pins: dict) -> tuple[pd.DataFrame, list[str]]:
    """Every held-out row the draw may use: A through gate_pool(turns=False), B and C whole. Each read names the
    purpose and only its split's listed columns. Returns the frame (shift, split, item_id, label, z, log_odds, messages)
    and the pool's problems, which name a check only."""
    from amon.cascade.counts_pool import PoolError, gate_pool

    parts, problems = [], []
    for shift in cfg["shifts"]:
        splits = list(cfg["splits"][shift])
        columns = {split: [c for c in cfg["reads"]["columns"][split] if c != "item_id"] for split in splits}
        frame = inputs.frames(splits, columns, cfg["reads"]["purpose"])
        if shift == "A":
            try:
                frame = gate_pool(frame, pins, turns=False)
            except PoolError:
                problems.append("pool A: the flags do not give the pool A amendment's pins")
                raise StageError("pool") from None
            frame = frame.drop(columns=["in_gate_pool"])
        parts.append(frame.assign(shift=shift).reset_index(drop=True))
    return pd.concat(parts, ignore_index=True), problems


def mark_rows(rows: pd.DataFrame, thresholds: dict) -> tuple[pd.DataFrame, dict]:
    """The marked frame (every row, with its stratum and text) and item_id -> messages for verify check 11."""
    from amon.cascade.handcheck_draw import mark
    from amon.data.textutil import user_text

    parts = []
    for shift, frame in rows.groupby("shift", sort=False):
        frame = frame.assign(text=frame["messages"].map(user_text))
        parts.append(mark(frame, shift, thresholds))
    marked = pd.concat(parts, ignore_index=True)
    return marked, dict(zip(rows["item_id"].astype(str), rows["messages"]))


def draw_into(folder: Path, rows: pd.DataFrame, thresholds: dict, cfg: dict, round_n: int = 1, shift: str | None = None,
              on_sheet=()):
    """Strata, the draw and the sheet files in `folder`. Returns (marked, messages, sheet, allocation, writer)."""
    from amon.cascade.handcheck_draw import draw_round1, draw_tiebreak
    from amon.cascade.handcheck_store import write_round

    marked, messages = mark_rows(rows, thresholds)
    if int(round_n) == 1:
        sheet, allocation = draw_round1(marked, cfg)
    else:
        sheet, allocation = draw_tiebreak(marked, cfg, shift, set(on_sheet), int(round_n))
    writer = write_round(folder, sheet, allocation, cfg)
    return marked, messages, sheet, allocation, writer


# --- the second process ----------------------------------------------------------------------------------------------


def twin_main(spec_path: str, out: str) -> None:
    """The second process: it opens the inputs again, draws again and writes the same files."""
    spec = json.loads(Path(spec_path).read_text())
    cfg = spec["cfg"]
    if spec["kind"] == "frames":                         # the rehearsal's synthetic rows: no held-out split
        rows = pd.read_parquet(spec["frames"])
        reads = []
    else:
        from amon.cascade.config import threshold_paths
        from amon.cascade.inputs import open_gate

        tcfg = spec["tcfg"]
        inputs, _, thresholds, _ = open_gate(Path(spec["repo"]), cfg=tcfg, probe_cfg=spec["probe_cfg"], gate=spec["gate"],
                                             paths=threshold_paths(tcfg, Path(spec["data_root"])))
        if thresholds != spec["thresholds"]:
            raise StageError("inputs")
        rows, _ = read_rows(inputs, cfg, spec["pins"])
        reads = list(inputs.reads)
    draw_into(Path(out) / "files", rows, spec["thresholds"], cfg, int(spec.get("round_n", 1)), spec.get("shift"),
              spec.get("on_sheet", []))
    (Path(out) / "facts.json").write_text(json.dumps({"pid": os.getpid(), "reads": reads, "peak_mb": _peak_mb()}))


def run_twin(spec: dict, folder: Path) -> dict:
    folder.mkdir(parents=True)
    (folder / "spec.json").write_text(json.dumps(spec, default=str))
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2])}
    code = "import sys; from amon.cascade.handcheck_stage import twin_main; twin_main(sys.argv[1], sys.argv[2])"
    done = subprocess.run([sys.executable, "-c", code, str(folder / "spec.json"), str(folder / "out")], env=env,
                          capture_output=True, text=True)
    if done.returncode != 0:
        (folder / "stderr.txt").write_text(done.stderr or "")        # sealed with the folder: never printed
        raise StageError("determinism", "stderr.txt")
    return json.loads((folder / "out" / "facts.json").read_text())


def same_files(a: Path, b: Path) -> bool:
    return all((Path(a) / name).read_bytes() == (Path(b) / name).read_bytes() for name in COMPARED)


# --- the manifest ----------------------------------------------------------------------------------------------------


def config_hashes(repo: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted((Path(repo) / "configs").glob("*.yaml"))}


def build_manifest(*, repo: Path, paths, cfg: dict, tcfg: dict, state: dict, got: dict, reads: list, started, clock,
                   rehearsal: dict) -> dict:
    from amon.cache.config import MEMO_PATH, memo_hashes, tagged_file
    from amon.cascade.config import threshold_paths
    from amon.cascade.counts_store import rules_amendment
    from amon.cascade.store import second_amendment

    memo = memo_hashes(tagged_file(MEMO_PATH, repo))
    splits = ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C")
    inputs = {"items.parquet": sha256_file(paths.processed / "items.parquet"),
              "thresholds.json": sha256_file(threshold_paths(tcfg, paths.data_root).store_dir / "thresholds.json"),
              "counts/sha256.txt": sha256_file(paths.counts_store / "sha256.txt"),
              **{f"splits/{s}.ids": sha256_file(paths.processed / "splits" / f"{s}.ids") for s in splits}}
    files = got.get("amendment_files", {})

    def ref(found):
        return {"path": found["path"], "commit": found["commit"]} if found else None

    return {
        "code": {"commit": state["commit"], "dirty": state["dirty"]},
        "amendments": {"pool_a": ref(got.get("pool")), "step06_rules": ref(rules_amendment(repo)),
                       "step06_counts": {"path": got["counts"].amendment["path"], "commit": got["counts"].amendment["commit"]},
                       "step05_thresholds": ref(second_amendment(repo)), "rubric": ref(files.get("rubric")),
                       "rules": ref(files.get("rules"))},
        "inputs": inputs,
        "memo_section_17": {"items.parquet": memo["items_sha256"], **{f"splits/{s}.ids": memo["splits"][s] for s in splits}},
        "counts_pin": got["counts"].amendment["sha256"],
        "seed": int(cfg["seed"]), "salts": dict(cfg["salts"]),
        "machine": {"platform": platform.platform(), "python": platform.python_version()},
        "started": started.isoformat(), "ended": datetime.now(timezone.utc).isoformat(),
        "seconds": round(time.perf_counter() - clock, 1), "reads": reads, "rehearsal": rehearsal,
    }


# --- the draw --------------------------------------------------------------------------------------------------------


def sealed_failure(paths, command: str, error: BaseException) -> Path:
    paths.failures.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = paths.failures / f"{command}_traceback_{stamp}.txt"
    path.write_text("".join(traceback.format_exception(error)))
    return path


def guarded(command: str, body, *, paths, **kwargs):
    """Run `body`. A StageError or PreflightError keeps its message, which names a check. Any other error is sealed
    with its traceback and replaced by one naming only the check "stage_error" and the file."""
    from amon.cache.preflight import PreflightError
    from amon.cascade.handcheck_draw import DrawError

    try:
        return body(paths=paths, **kwargs)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as error:
        path = sealed_failure(paths, command, error)
        if isinstance(error, StageError):
            raise
        if isinstance(error, (PreflightError, DrawError)):
            raise StageError(getattr(error, "check", None) or str(error).split()[1]) from None
        raise StageError("stage_error", f"failures/{path.name}") from None


def run_draw(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None = None,
             sink=None, inputs=None) -> dict:
    """Round 1's draw, once. `inputs` replaces GateInputs only in tests and the rehearsal."""
    return guarded("draw", _run_draw, paths=paths, repo=repo, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate,
                   state=state, sink=sink or Sink(paths.reports_dir / "draw.log", row_count=int(cfg["allowlist"]["row_count"])),
                   inputs=inputs)


def run_draw_tiebreak(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None = None,
                      sink=None, inputs=None, tiebreak=None, round_reader=None) -> dict:
    """A tie-break round (rules section 5; step 08's D8), once. It refuses before anything else unless the latest pinned
    blind record names a shift. The shift comes from stage08_tiebreak_shift and the round's number from
    tiebreak_round_number (the record's rounds covered, plus one); no argument of script 07 can name either. Only the
    rehearsals and tests pass planted readers as `tiebreak` and `round_reader`."""
    from amon.cascade.handcheck_labels import stage08_tiebreak_shift, tiebreak_round_number

    reader = tiebreak or (lambda p: stage08_tiebreak_shift(p, repo=repo, cfg=cfg))
    numbered = round_reader or (lambda p: tiebreak_round_number(p, repo=repo, cfg=cfg))
    return guarded("draw_tiebreak", _run_tiebreak, paths=paths, repo=repo, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg,
                   gate=gate, state=state, sink=sink or Sink(paths.reports_dir / "draw_tiebreak.log",
                                                             row_count=int(cfg["allowlist"]["row_count"])),
                   inputs=inputs, reader=reader, numbered=numbered)


def _run_tiebreak(*, paths, reader, numbered, **kwargs) -> dict:
    from amon.cascade.score_config import max_round

    shift = reader(paths)
    if not shift or shift not in tuple(kwargs["cfg"]["shifts"]):
        raise StageError("tiebreak_record")
    round_n = numbered(paths)
    if not isinstance(round_n, int) or isinstance(round_n, bool) or not 2 <= round_n <= max_round(kwargs["cfg"]):
        raise StageError("tiebreak_record")
    return _run_draw(paths=paths, round_n=round_n, shift=shift, **kwargs)


def sheet_ids(paths, round_n: int) -> list[str]:
    """Every item id on the sheets of rounds 1 to round_n - 1, read from their sealed keys in code only."""
    from amon.cascade.handcheck_verify import read_csv

    ids = []
    for n in range(1, int(round_n)):
        rows = read_csv(paths.round_dir(n) / "sealed" / "key.csv")
        at = rows[0].index("item_id")
        ids += [row[at] for row in rows[1:]]
    return ids


def round1_ids(paths) -> list[str]:
    """Every item id on round 1's sheet (step 07's rehearsal)."""
    return sheet_ids(paths, 2)


def _run_draw(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None, sink,
              inputs=None, round_n: int = 1, shift: str | None = None) -> dict:
    from amon.cascade import handcheck_verify as verify
    from amon.cascade.config import threshold_paths
    from amon.cascade.counts_pool import pool_amendment
    from amon.cascade.counts_store import load_counts
    from amon.cascade.handcheck_amend import draw_draft
    from amon.cascade.handcheck_preflight import run_preflight, step07_code
    from amon.cascade.inputs import open_gate
    from amon.cascade.store import load_thresholds

    started, clock = datetime.now(timezone.utc), time.perf_counter()
    state = state or git_state(repo)
    configs_start = config_hashes(repo)
    laps = {}

    def lap(name: str, since: list = [clock]) -> None:      # noqa: B006 - one lap clock per run
        now = time.perf_counter()
        laps[name] = round(now - since[0], 2)
        since[0] = now
        sink(f"lap {name}: {laps[name]} s")

    stage = "draw" if round_n == 1 else "draw_tiebreak"
    report, got = run_preflight(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, gate=gate, stage=stage, state=state, log=sink,
                                round_n=round_n)
    on_sheet = sheet_ids(paths, round_n) if round_n != 1 else []
    marker = paths.marker_for(round_n)
    thresholds, counts, pins = got["thresholds"], got["counts"], got["pool"]["pins"]
    if inputs is None:
        inputs, _, _, _ = open_gate(repo, cfg=tcfg, probe_cfg=probe_cfg, gate=gate, paths=threshold_paths(tcfg, paths.data_root))
    # The marker, just before the first held-out read.
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    marker.write_bytes(json_bytes({"commit": state["commit"], "started": started.isoformat(), "pid": os.getpid(),
                                   "note": "written before the first held-out read; a redraw needs a dated amendment"}))
    sink(f"wrote {marker.name}")
    rows, pool_problems = read_rows(inputs, cfg, pins)
    lap("read")
    scratch = paths.scratch(round_n)
    root = scratch / f"round{round_n}"
    marked, messages, sheet, allocation, writer = draw_into(root, rows, thresholds, cfg, round_n, shift, on_sheet)
    lap("draw")
    facts = run_twin({"kind": "gate" if not hasattr(inputs, "frames_path") else "frames",
                      "frames": getattr(inputs, "frames_path", None), "repo": str(repo), "tcfg": tcfg,
                      "probe_cfg": probe_cfg, "gate": gate, "cfg": cfg, "data_root": str(paths.data_root), "pins": pins,
                      "thresholds": thresholds, "round_n": round_n, "shift": shift, "on_sheet": on_sheet},
                     scratch / "twin")
    equal = same_files(root, scratch / "twin" / "out" / "files")
    writer.json("sealed/checks/determinism.json", {"pids": [os.getpid(), facts["pid"]], "same_bytes": equal,
                                                   "files": list(COMPARED)})
    lap("second_process")
    reads = [*inputs.reads, *(read for read in facts["reads"] if read not in inputs.reads)]
    block = cfg["rehearsal"] if round_n == 1 else cfg["rehearsal_step08"]
    rehearsal = {"sha256": block["sha256"], "commit": block["commit"]}
    writer.json("sealed/manifest.json", build_manifest(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, state=state, got=got,
                                                       reads=reads, started=started, clock=clock, rehearsal=rehearsal))
    end_pins = {}
    try:
        end_pins["thresholds"] = load_thresholds(threshold_paths(tcfg, paths.data_root).store_dir, repo=repo, gate=gate) == thresholds
    except Exception:
        end_pins["thresholds"] = False
    try:
        end_pins["counts"] = load_counts(paths.counts_store, repo=repo).amendment["sha256"] == counts.amendment["sha256"]
    except Exception:
        end_pins["counts"] = False
    end_pins["pool_a"] = (pool_amendment(repo) or {}).get("commit") == got["pool"]["commit"]
    n = int(cfg["allowlist"]["row_count"])
    draft = {"stage": stage, "commit": state["commit"], "code_dirty": bool(state["dirty"]),
             **({"rows": n} if round_n == 1 else {}), "marker": marker.name, "rehearsal_sha256": rehearsal["sha256"], "rehearsed_commit": rehearsal["commit"],
             "amendments": {k: v for k, v in got["amendments"].items()}, "started": started.isoformat()}
    configs = {name: (configs_start.get(name), digest) for name, digest in config_hashes(repo).items()}
    # Every output outside the store (reports, log, marker, sealed failures) is searched for ids and text; the second
    # process's copy is sealed scratch and goes once verify passes.
    every = [marker, *(p for p in paths.reports_dir.rglob("*") if p.is_file()),
             *(p for p in paths.failures.rglob("*") if p.is_file())]
    summary = verify.run_verify(root=root, marked=marked, messages=messages, cfg=cfg, counts=counts,
                                run={"preflight": report, "state": state, "amendments": got["amendments"],
                                     "amendment_files": got["amendment_files"], "pool_problems": pool_problems},
                                repo=repo, paths=paths, reads=reads, code_files=step07_code(repo), logs=list(sink.lines),
                                stop_draft=draft, configs=configs, every_file=every, twin_equal=equal, end_pins=end_pins,
                                round_n=round_n, shift=shift, on_sheet=on_sheet)
    del marked, messages, rows
    writer.json("sealed/checks/verify.json", summary)
    lap("verify")
    for check in summary["checks"]:
        sink(f"check {check['check']} {check['name']}: {'pass' if check['pass'] else 'FAIL'}")
    stop = {**draft, "checks": [{"check": c["check"], "name": c["name"], "pass": c["pass"]} for c in summary["checks"]],
            "pass": summary["pass"], "failed_checks": [c["name"] for c in summary["checks"] if not c["pass"]],
            "timings": laps, "memory": {"peak_rss_mb": _peak_mb(), "second_process_peak_mb": float(facts["peak_mb"])},
            "machine": {"platform": platform.platform(), "python": platform.python_version()}}
    if summary["pass"]:
        remove_finder_files(root)
        digest = write_hash_list(root)
        key_sha, sheet_sha = sha256_file(root / "sealed" / "key.csv"), sha256_file(root / "sheet" / "sample.csv")
        import shutil

        shutil.rmtree(scratch / "twin")
        publish(root, paths.round_dir(round_n))
        scratch.rmdir()
        stop.update(store_sha256_txt=digest, key_sha256=key_sha, sheet_sha256=sheet_sha,
                    hashes={"sha256.txt": digest, "key.csv": key_sha, "sample.csv": sheet_sha})
        draft_name = "amendment_draw_draft.md" if round_n == 1 else f"amendment_round{round_n}_draw_draft.md"
        (paths.reports_dir / draft_name).write_text(draw_draft(round_n, digest, key_sha, sheet_sha, state["commit"], rehearsal))
        sink(f"wrote {draft_name}")
    stop.update(ended=datetime.now(timezone.utc).isoformat(), seconds=round(time.perf_counter() - clock, 1))
    stop_name = "stop_v.json" if round_n == 1 else f"stop_round{round_n}.json"
    (paths.reports_dir / stop_name).write_bytes(json_bytes(sealed_payload(stop, n)))
    sink(f"wrote {stop_name}")
    if not summary["pass"]:
        raise StageError("verify", stop_name)
    if round_n == 1:
        sink(f"rows: {n}")
    for name, digest in stop["hashes"].items():
        sink(f"{name} SHA-256: {digest}")
    return stop
