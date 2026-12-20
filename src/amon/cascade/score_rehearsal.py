"""Step 08's rehearsal (design: T10; The round code-change rule; D11). Run after STOP X, at the final code, on the Mac.

A synthetic study at full size in the real layouts, inside sandbox repos and data roots under
reports/step08/rehearsal_synthetic/. It opens no held-out split and no real store: the audit hook records every file
opened, and the check no_real_store_opened fails if any path under the real data root lies outside the rehearsal's
own folder.

- Planted cases: the score on planted round 1 rows from a sandbox key, each checked against what the rules say and
  against the second implementation; kill criterion 2 at 15 and at 16 through real blind runs, with the seal shut
  at 16 until a planted exit amendment.
- The tie-break path: A and C flip. The real blind check writes blind1, a planted pin commits it, the real readers
  name A and round 2, and stage 07's draw function and store writer draw round 2 after every row on a sheet, with its
  draw amendment from stage 07's draft. Planted labels, blind2; the readers name C and round 3; round 3, blind3. Then
  the seal opens, and report and 06b run on the synthetic counts store.
- Planted faults: a changed byte in a key, a labels block that differs from its working copy, a record without its
  pin, and a stale record after a new round is drawn. Each must stop the stage or answer no.
- Every blind run on the tie-break path uses the real second process.

rehearsal.json holds pass or fail per check and timings only; stop_y.json adds its hash and the rehearsed commit.
"""

from __future__ import annotations

import platform
import shutil
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from amon.cascade.counts_store import json_bytes
from amon.cascade.score_seal import REHEARSAL_CHECKS, Sink08, allowed_line, sealed_payload08
from amon.cascade.score_stage import StageError08, guarded08, run_blind, run_preflight08
from amon.provenance import git_state, sha256_file

PASS, FLIP = (1000, 0, 1000), (240, 10, 500)
# The rehearsal draws its rounds with stage 07's draw function and writer (accepted at STOP X); these tests cover
# draw-tiebreak's own preflight checks 5 and 6. stop_y.md names them.
TIEBREAK_COVERAGE = (
    "Check 5 against `rehearsal_step08`: `tests/test_handcheck_stage.py::test_draw_tiebreak_check_5_uses_rehearsal_step08` "
    "(step 07's block alone, a stale `reports/step08/rehearsal.json`, a code change since the block's commit: each "
    "refuses before the marker), and `::test_draw_tiebreak_with_a_planted_record_writes_round2_once` (passes with the "
    "block approved at HEAD, and refuses a second draw).",
    "Check 6, every earlier round labelled: `tests/test_handcheck_stage.py::test_draw_tiebreak_refuses_without_round1_labels` "
    "(round 1 unlabelled) and `::test_draw_tiebreak_round3_follows_both_earlier_sheets` (round 3 refuses while round "
    "2's labels are owed, then draws once they are committed).",
)
ROBUST = {"A": (20000, 0, 0), "B": (20000, 0, 0), "C": (20000, 0, 0)}   # R = F: passes at both ends at any rate below 0.99


def _ok(fn) -> bool:
    """A planted case's answer; any error answers no."""
    try:
        return bool(fn())
    except Exception:
        return False


# --- planted score cases on a sandbox key ----------------------------------------------------------------------------


def planted_rows(key: list[dict], wrong: set, *, drop=lambda r: False) -> list[dict]:
    """Round 1's joined rows from a sandbox key: the other label on the ids in `wrong`, the dataset label elsewhere."""
    from amon.cascade.score_compute import join_rows

    other = {"harmful": "benign", "benign": "harmful"}
    key = [r for r in key if not drop(r)]
    labels = [{"hc_id": r["hc_id"], "label": other[r["label"]] if r["item_id"] in wrong else r["label"], "note": ""}
              for r in key]
    guesses = [{"hc_id": r["hc_id"], "guess": "cant_tell"} for r in key]
    return join_rows({1: {"key": key, "labels": labels, "guesses": guesses}})


def ids(key, *, part="memo", stratum="F", shift=None, count=0) -> set:
    rows = [r for r in key if r["part"] == part and r["stratum"] == stratum and (shift is None or r["shift"] == shift)]
    return {r["item_id"] for r in sorted(rows, key=lambda r: r["hc_id"])[:count]}


def counts_files(spec: dict) -> dict:
    from amon.cascade.score_synthetic import counts_payload

    return {shift: counts_payload(*spec[shift]) for shift in ("A", "B", "C")}


def scored(rows, spec, cfg):
    """The score and whether the second implementation agrees with it."""
    from amon.cascade.score_compute import score
    from amon.cascade.score_independent import disagreements, flatten, independent_score

    counts = counts_files(spec)
    result = score(rows, counts, cfg)
    return result, not disagreements(flatten(result), independent_score(rows, counts, cfg))


def planted_cases(key: list[dict], cfg: dict) -> dict[str, bool]:
    out = {}
    a3 = ids(key, shift="A", count=3)

    def flip_in(shift):
        spec = {"A": PASS, "B": PASS, "C": PASS, shift: FLIP}
        result, agree = scored(planted_rows(key, a3), spec, cfg)
        return agree and result["flips"] == [shift] and result["owed"] == [shift]

    for shift in ("A", "B", "C"):
        out[f"flip_in_{shift.lower()}"] = _ok(lambda s=shift: flip_in(s))

    def two_flips():
        result, agree = scored(planted_rows(key, a3), {"A": FLIP, "B": PASS, "C": FLIP}, cfg)
        return agree and result["flips"] == ["A", "C"] and result["owed"] == ["A", "C"]

    out["two_flips"] = _ok(two_flips)

    def b_fails_own_only():
        supplement = {r["item_id"] for r in key if r["part"] == "b_supplement" and r["stratum"] == "F"}
        wrong = ids(key, shift="B", count=2) | supplement
        result, agree = scored(planted_rows(key, wrong), {"A": PASS, "B": (300, 0, 300), "C": PASS}, cfg)
        by = result["shifts"]["B"]["bands"][result["bands"]["deciding"]]["by_set"]
        return (agree and supplement and by["pooled"]["point"]["pass"] and not by["own_B"]["point"]["pass"]
                and result["shifts"]["B"]["verdict_b"] is False and "B" not in result["flips"])

    out["b_fails_own_only"] = _ok(b_fails_own_only)

    def b_fails_pooled_upper_only():
        result, agree = scored(planted_rows(key, a3), {"A": PASS, "B": (260, 10, 500), "C": PASS}, cfg)
        by = result["shifts"]["B"]["bands"][result["bands"]["deciding"]]["by_set"]
        return (agree and by["pooled"]["point"]["pass"] and by["own_B"]["point"]["pass"]
                and not by["pooled"]["upper"]["pass"] and by["own_B"]["upper"]["pass"] and result["flips"] == ["B"])

    out["b_fails_pooled_upper_only"] = _ok(b_fails_pooled_upper_only)

    def empty_own_stratum():
        rows = planted_rows(key, a3, drop=lambda r: r["shift"] == "B" and r["stratum"] == "U")
        result, agree = scored(rows, {"A": PASS, "B": PASS, "C": PASS}, cfg)
        own_u, pooled_u = result["rate_sets"]["own_B"]["U"], result["rate_sets"]["pooled"]["U"]
        return agree and own_u["from_pooled"] and own_u["rate"] == pooled_u["rate"] and own_u["n"] == pooled_u["n"]

    out["empty_own_stratum"] = _ok(empty_own_stratum)

    def f_adj_exactly_200():
        result, agree = scored(planted_rows(key, ids(key, shift="A", count=6)), {"A": (250, 0, 250), "B": PASS, "C": PASS}, cfg)
        point = result["shifts"]["A"]["bands"][result["bands"]["deciding"]]["by_set"]["pooled"]["point"]
        return agree and result["rate_sets"]["pooled"]["F"]["rate"] == Fraction(1, 5) and point["F_adj"] == 200 and point["pass"]

    out["f_adj_exactly_200"] = _ok(f_adj_exactly_200)
    return out


# --- studies through the real stage ----------------------------------------------------------------------------------


def readers(study) -> dict:
    from amon.cascade.handcheck_labels import (counts_unsealed, kill2_cleared, stage08_says_no_round_owed,
                                               stage08_tiebreak_shift, tiebreak_round_number)

    kw = {"repo": study.repo, "cfg": study.cfg}
    return {"no_round_owed": stage08_says_no_round_owed(study.hand, **kw), "shift": stage08_tiebreak_shift(study.hand, **kw),
            "round": tiebreak_round_number(study.hand, **kw), "kill2_cleared": kill2_cleared(study.hand, **kw),
            "unsealed": counts_unsealed(paths=study.hand, **kw)}


class Runner:
    """Blind runs, pins and labels in one sandbox study, through the real stage code."""

    def __init__(self, study, gate: dict, sink):
        self.study, self.gate, self.sink, self.stops = study, gate, sink, []

    def blind(self) -> dict:
        from amon.cascade.score_synthetic import state

        stop = run_blind(repo=self.study.repo, paths=self.study.paths, cfg=self.study.cfg, gate=self.gate,
                         state=state(self.study), sink=self.sink)
        self.stops.append(stop)
        return stop

    def pin(self, k: int, date: str) -> str:
        from amon.cascade.score_synthetic import amend

        text = (self.study.paths.reports_dir / f"amendment_blind{k}_draft.md").read_text()
        return amend(self.study.repo, f"{date}-step08-blind{k}.md", text)

    def label(self, n: int, wrong: set = frozenset()) -> None:
        from amon.cascade.score_synthetic import approve, mislabel_policy, write_labels

        write_labels(self.study.hand, n, self.study.cfg, self.study.repo, mislabel_policy(wrong=set(wrong)))
        approve(self.study)                    # the sandbox's own rehearsal block names its HEAD

    def refuses(self) -> bool:
        """A blind run refuses before writing a record."""
        from amon.cascade.score_synthetic import state

        def written() -> list[str]:
            root, reports = self.study.paths.root, self.study.paths.reports_dir
            found = sorted(p.name for p in root.glob("*blind*")) if root.exists() else []
            if reports.exists():
                found += sorted(p.name for p in reports.glob("blind_started_*.json"))
            return found

        before = written()
        try:
            run_blind(repo=self.study.repo, paths=self.study.paths, cfg=self.study.cfg, gate=self.gate,
                      state=state(self.study), sink=Sink08(None, echo=None))
        except StageError08:
            return written() == before          # refused at preflight: no marker, no scratch, no record
        return False


def kill2_cases(work: Path, real_repo: Path, cfg: dict, gate: dict, sink) -> dict[str, bool]:
    from amon.cascade.score_synthetic import amend, build_study, first_ids

    out = {}
    for over in (15, 16):
        study = build_study(work / f"kill2_{over}", real_repo, cfg, ROBUST)
        run = Runner(study, gate, sink)
        run.label(1, first_ids(study.hand, 1, part="memo", stratum="F", shift=None, count=over))
        stop = run.blind()
        run.pin(1, "2026-12-21")
        got = readers(study)
        if over == 15:
            out["kill2_at_15"] = (stop["pass"] and stop["answer"]["kill_criterion_2_fires"] is False
                                  and got["unsealed"] is True)
        else:
            out["kill2_at_16_seal_shut"] = (stop["pass"] and stop["answer"] == {"kill_criterion_2_fires": True,
                                                                                "tiebreak_round_owed": False}
                                            and got["unsealed"] is False and got["shift"] is None)
            amend(study.repo, "2026-12-22-kill2-decision.md", "# Amendment: kill criterion 2 decision (sandbox)\n")
            out["kill2_exit_opens_seal"] = readers(study)["unsealed"] is True
    return out


def tiebreak_path(work: Path, real_repo: Path, cfg: dict, gate: dict, sink, laps) -> dict[str, bool]:
    """A and C flip; rounds 2 and 3; then the seal opens and both reports run."""
    from amon.cascade import handcheck_stage
    from amon.cascade.counts_report import write_counts_report
    from amon.cascade.handcheck_stage import StageError
    from amon.cascade.score_report import run_report
    from amon.cascade.score_synthetic import build_study, draw_round, first_ids, flipped_byte, key_rows, state

    out = {name: False for name in ("blind1_record", "readers_name_a_shift", "round2_drawn", "blind2_record",
                                    "round3_drawn", "blind3_record", "seal_opens", "fault_key_byte",
                                    "fault_labels_block", "fault_unpinned_record", "fault_stale_record",
                                    "report_after_unseal", "counts_report_after_unseal")}
    study = build_study(work / "tiebreak", real_repo, cfg, {"A": FLIP, "B": PASS, "C": FLIP})
    run = Runner(study, gate, sink)
    out["planted_key"] = key_rows(study.hand, 1)
    run.label(1, first_ids(study.hand, 1, part="memo", stratum="F", shift="A", count=3))

    # Faults before the first record: a changed key byte and a labels block that differs from its working copy.
    key = study.hand.round_dir(1) / "sealed" / "key.csv"
    old = flipped_byte(key)
    out["fault_key_byte"] = run.refuses()
    key.write_bytes(old)
    working = study.hand.labels_dir(1) / "labels.csv"
    kept = working.read_text()
    lines = kept.splitlines()
    lines[1] = lines[1].replace(",benign,", ",harmful,") if ",benign," in lines[1] else lines[1].replace(",harmful,", ",benign,")
    working.write_text("\n".join(lines) + "\n")
    out["fault_labels_block"] = run.refuses()
    working.write_text(kept)
    laps("faults")

    stop1 = run.blind()
    out["blind1_record"] = stop1["pass"] and stop1["answer"] == {"kill_criterion_2_fires": False,
                                                                 "tiebreak_round_owed": True}
    out["fault_unpinned_record"] = readers(study) == {"no_round_owed": False, "shift": None, "round": None,
                                                     "kill2_cleared": False, "unsealed": False}
    run.pin(1, "2026-12-21")
    got = readers(study)
    out["readers_name_a_shift"] = got["shift"] == "A" and got["round"] == 2 and got["unsealed"] is False

    # Stage 07's command passes its reader gate with the real readers: it refuses later (its own preflight needs the
    # project's thresholds and pool pins), never with tiebreak_record.
    from amon.cascade.handcheck_store import Sink

    try:
        handcheck_stage.run_draw_tiebreak(repo=study.repo, paths=study.hand, cfg=study.cfg, tcfg={}, probe_cfg={},
                                          gate=gate, state=state(study),
                                          sink=Sink(None, echo=None, row_count=int(study.cfg["allowlist"]["row_count"])))
        gate_ok = False
    except StageError as error:
        gate_ok = error.check != "tiebreak_record" and not study.hand.marker_for(2).exists()
    except Exception:
        gate_ok = False
    out["readers_name_a_shift"] = out["readers_name_a_shift"] and gate_ok

    draw_round(study, got["round"], got["shift"])
    out["round2_drawn"] = study.hand.round_dir(2).is_dir()
    got = readers(study)
    out["fault_stale_record"] = got == {"no_round_owed": False, "shift": None, "round": None, "kill2_cleared": False,
                                       "unsealed": False}
    run.label(2)
    stop2 = run.blind()
    out["blind2_record"] = stop2["pass"] and stop2["answer"] == {"kill_criterion_2_fires": False, "tiebreak_round_owed": True}
    run.pin(2, "2026-12-22")
    got = readers(study)
    if got["shift"] == "C" and got["round"] == 3:
        draw_round(study, 3, "C")
        out["round3_drawn"] = study.hand.round_dir(3).is_dir()
        run.label(3)
        stop3 = run.blind()
        out["blind3_record"] = stop3["pass"] and stop3["answer"] == {"kill_criterion_2_fires": False,
                                                                     "tiebreak_round_owed": False}
        run.pin(3, "2026-12-23")
        out["seal_opens"] = readers(study)["unsealed"] is True
    laps("tiebreak_path")
    if out["seal_opens"]:
        try:
            write_counts_report(repo=study.repo, cfg=study.cfg, paths=study.hand, log=lambda line: None)
            out["counts_report_after_unseal"] = Path(study.cfg["score"]["counts_report"]).is_file()
            final = run_report(repo=study.repo, paths=study.paths, cfg=study.cfg, gate=gate, state=state(study),
                               sink=Sink08(None, echo=None))
            out["report_after_unseal"] = final["pass"] and (study.paths.final / "results.json").is_file()
        except Exception:
            pass
    laps("after_seal")
    out["second_process_same_bytes"] = bool(run.stops) and all(
        next(c for c in s["checks"] if c["name"] == "determinism")["pass"] for s in run.stops)
    return out


# --- the command ---------------------------------------------------------------------------------------------------


def rehearse(*, repo: Path, paths, cfg: dict, gate: dict, state: dict | None = None, sink=None) -> dict:
    sink = sink or Sink08(paths.reports_dir / "rehearse.log")
    return guarded08("rehearse", _rehearse, paths=paths, repo=repo, cfg=cfg, gate=gate, state=state, sink=sink)


def _rehearse(*, repo: Path, paths, cfg: dict, gate: dict, state: dict | None, sink) -> dict:
    from amon.cascade.handcheck_rehearsal import no_heldout_reads
    from amon.cascade.score_reads import ReadAudit

    state = state or git_state(repo)
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    if paths.marker(1).exists():
        raise StageError08("fresh_record", paths.marker(1).name)      # the blind check has started: too late
    sink("rehearse: start")
    preflight, got = run_preflight08(repo=repo, paths=paths, cfg=cfg, gate=gate, stage="rehearse", state=state, log=sink)
    laps: dict = {}
    since = [time.perf_counter()]

    def lap(name: str) -> None:
        """Records a lap's time only. The command's sink appends to reports/step08/rehearse.log under the data root,
        and check 27 counts every open there outside rehearsal_synthetic/, so the lap lines are printed after the
        audited block closes (Ryu's approval at STOP Y, 2026-12-20)."""
        now = time.perf_counter()
        laps[name] = round(laps.get(name, 0.0) + now - since[0], 2)
        since[0] = now

    work = paths.rehearsal_dir
    if work.exists():
        shutil.rmtree(work)                     # invented data only: a fresh rehearsal starts from nothing
    work.mkdir(parents=True)
    inner = Sink08(None, echo=None)
    found: dict[str, bool] = {}
    heldout: list = []
    with no_heldout_reads(heldout), ReadAudit() as audit:
        path = tiebreak_path(work, Path(repo), cfg, gate, inner, lap)
        key = path.pop("planted_key")
        found.update(path)
        found.update(planted_cases(key, cfg))
        lap("planted_cases")
        found.update(kill2_cases(work, Path(repo), cfg, gate, inner))
        lap("rehearsal")
    for name, seconds in laps.items():
        sink(f"lap {name}: {seconds} s")
    data_root = Path(paths.data_root).resolve()
    outside = [p for p in [*audit.paths(), *audit.paths("hash")] if Path(p).resolve().is_relative_to(data_root)
               and not Path(p).resolve().is_relative_to(work.resolve())]
    found["no_real_store_opened"] = not heldout and not outside
    laps["total"] = round(time.perf_counter() - clock, 1)
    found["seal_allowlist"] = all(allowed_line(line) for line in inner.lines)
    checks = [{"check": i + 1, "name": n, "pass": bool(found.get(n, False))} for i, n in enumerate(REHEARSAL_CHECKS)]
    report = {"stage": "rehearse", "commit": state["commit"], "code_dirty": bool(state["dirty"]), "checks": checks,
              "pass": all(c["pass"] for c in checks), "amendments": dict(got["amendments"]), "timings": laps,
              "machine": {"platform": platform.platform(), "python": platform.python_version()},
              "started": started.isoformat(), "ended": datetime.now(timezone.utc).isoformat(), "seconds": laps["total"]}
    sealed_payload08(report)
    for check in checks:
        sink(f"check {check['check']} {check['name']}: {'pass' if check['pass'] else 'FAIL'}")
    target = paths.reports_dir / "rehearsal.json"
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(json_bytes(report))
    digest = sha256_file(target)
    sink("wrote rehearsal.json")
    stop = {**report, "rehearsal_sha256": digest, "rehearsed_commit": state["commit"], "hashes": {"rehearsal.json": digest}}
    (paths.reports_dir / "stop_y.json").write_bytes(json_bytes(sealed_payload08(stop)))
    sink("wrote stop_y.json")
    (paths.reports_dir / "stop_y.md").write_text(stop_y_md(stop))
    sink("wrote stop_y.md")
    sink(f"rehearsal.json SHA-256: {digest}")
    sink(f"rehearsed commit: {state['commit']}")
    if not report["pass"]:
        raise StageError08(next(c["name"] for c in checks if not c["pass"]), "rehearsal.json")
    sink("STOP Y: see stop_y.md")
    return stop


def stop_y_md(stop: dict) -> str:
    lines = ["# STOP Y: step 08's rehearsal", "",
             f"- Rehearsed commit `{stop['rehearsed_commit']}`, dirty: {str(stop['code_dirty']).lower()}.",
             f"- `rehearsal.json` SHA-256 `{stop['rehearsal_sha256']}`.",
             f"- Result: {'pass' if stop['pass'] else 'FAIL'}.", "",
             "| Check | Name | Result |", "| --- | --- | --- |"]
    lines += [f"| {c['check']} | {c['name']} | {'pass' if c['pass'] else 'FAIL'} |" for c in stop["checks"]]
    lines += ["", "| Lap | Seconds |", "| --- | --- |"]
    lines += [f"| {name} | {seconds} |" for name, seconds in stop["timings"].items()]
    lines += ["", "## draw-tiebreak preflight checks 5 and 6 in the test suite (Ryu's ruling at STOP X)", ""]
    lines += [f"- {line}" for line in TIEBREAK_COVERAGE]
    lines += ["", "Every row, label and count in the rehearsal is invented. On approval, one commit sets "
                  "`rehearsal_step08` in `configs/handcheck.yaml` to the SHA-256 and commit above, and nothing else."]
    return "\n".join(lines) + "\n"
