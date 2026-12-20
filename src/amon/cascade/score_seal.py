"""Step 08's output seal (design: The blind check, "What leaves the seal"; Verification check 10).

Before counts_unsealed() is true, terminal lines, logs and stop files hold only: stage, commit, dirty flag, pass or
fail per check, hashes, file names, the rounds covered, the marker, timings, the fixed row counts (90 for round 1, 65
per tie-break round) and the blind check's two yes/no answers. Never a shift name, count, rate, interval, verdict, id
or label. The writer reuses stage 07's Sink and field validators with stage 08's own allowlist.
"""

from __future__ import annotations

import re

from amon.cascade.handcheck_store import Sink, SealError, _bool, _file, _hex, _map, _no, _seconds, _TIME

PREFLIGHT_CHECKS = ("tree_and_outputs", "prereg_and_amendments", "rules_and_config", "counts_and_condition_a",
                    "labels_committed", "approved_rehearsal", "fresh_record")
VERIFY_CHECKS = ("inputs", "amendments", "rehearsal", "rows", "rate_sets", "second_implementation", "direction",
                 "owed_shifts", "determinism", "seal", "reads", "outputs_and_manifest")
FINAL_CHECKS = ("seal_open", "recompute", "llama_guard_call", "tables_add_up", "citations", "reads_final", "results",
                "outputs_and_manifest_final")
TIEBREAK_CHECKS = ("tiebreak_record", "earlier_rounds_labelled")
REHEARSAL_CHECKS = (
    "kill2_at_15", "kill2_at_16_seal_shut", "kill2_exit_opens_seal", "flip_in_a", "flip_in_b", "flip_in_c",
    "b_fails_own_only", "b_fails_pooled_upper_only", "two_flips", "empty_own_stratum", "f_adj_exactly_200",
    "blind1_record", "readers_name_a_shift", "round2_drawn", "blind2_record", "round3_drawn", "blind3_record",
    "seal_opens", "fault_key_byte", "fault_labels_block", "fault_unpinned_record", "fault_stale_record",
    "report_after_unseal", "counts_report_after_unseal", "second_process_same_bytes", "seal_allowlist",
    "no_real_store_opened",
)
CHECK_NAMES = frozenset({*PREFLIGHT_CHECKS, *VERIFY_CHECKS, *FINAL_CHECKS, *TIEBREAK_CHECKS, *REHEARSAL_CHECKS})
STAGES = frozenset({"preflight", "rehearse", "blind", "report", "counts_report"})
ANSWERS = ("kill_criterion_2_fires", "tiebreak_round_owed")
LAP_NAMES = frozenset({"preflight", "read", "score", "second_process", "verify", "write", "rehearsal", "total",
                       "synthetic_build", "planted_cases", "tiebreak_path", "faults", "after_seal"})
AMENDMENT_KEY = re.compile(r"(rubric|rules07|rules08|step06_counts|labels_[1-4]|draw_[1-4]|blind_[1-4]|exit)")
ROW_COUNTS = {1: 90, 2: 65, 3: 65, 4: 65}
STOP_FIELDS = frozenset({"stage", "commit", "code_dirty", "pass", "checks", "failed_checks", "hashes", "rounds_covered",
                         "marker", "started", "ended", "seconds", "timings", "machine", "answer", "rehearsal_sha256",
                         "rehearsed_commit", "amendments", "rows"})


def _checks(path, value):
    if not isinstance(value, list):
        _no(path, "must be a list of check entries")
    for i, entry in enumerate(value):
        where = f"{path}[{i}]"
        if not isinstance(entry, dict) or set(entry) - {"check", "name", "pass"}:
            _no(where, "must hold check, name and pass only")
        if entry.get("name") not in CHECK_NAMES:
            _no(f"{where}.name", "is not a listed check")
        _bool(f"{where}.pass", entry.get("pass"))
        number = entry.get("check")
        if number is not None and (isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= 30):
            _no(f"{where}.check", "must be a check number")


def _rounds(path, value):
    if not isinstance(value, list) or not value or value != list(range(1, len(value) + 1)) or len(value) > 4:
        _no(path, "must be the rounds covered, 1 to k")


def _answer(path, value):
    if not isinstance(value, dict) or set(value) != set(ANSWERS):
        _no(path, "must hold the two answers only")
    for key in ANSWERS:
        _bool(f"{path}.{key}", value[key])


def _rows(path, value):
    if not isinstance(value, dict) or not value:
        _no(path, "must map rounds to their fixed row counts")
    for key, count in value.items():
        if not str(key).isdigit() or ROW_COUNTS.get(int(key)) != count or isinstance(count, bool):
            _no(path, "must be the fixed row counts")


SCHEMA = {
    "stage": lambda p, v: v in STAGES or _no(p, "is not a listed stage"),
    "commit": _hex, "rehearsal_sha256": lambda p, v: v is None or _hex(p, v),
    "rehearsed_commit": lambda p, v: v is None or _hex(p, v), "code_dirty": _bool, "pass": _bool, "checks": _checks,
    "failed_checks": lambda p, v: isinstance(v, list) and all(x in CHECK_NAMES for x in v) or _no(p, "must list check names"),
    "hashes": lambda p, v: _map(p, v, lambda k: bool(re.fullmatch(r"[\w./-]+\.(json|csv|txt|md)", k)), _hex),
    "rounds_covered": _rounds, "marker": _file, "seconds": _seconds,
    "started": lambda p, v: (isinstance(v, str) and _TIME.fullmatch(v)) or _no(p, "must be a UTC time"),
    "ended": lambda p, v: (isinstance(v, str) and _TIME.fullmatch(v)) or _no(p, "must be a UTC time"),
    "timings": lambda p, v: _map(p, v, lambda k: k in LAP_NAMES, _seconds),
    "machine": lambda p, v: _map(p, v, lambda k: k in {"platform", "python"}, lambda q, x: isinstance(x, str) or _no(q, "must be text")),
    "answer": _answer,
    "amendments": lambda p, v: _map(p, v, lambda k: bool(AMENDMENT_KEY.fullmatch(k)), lambda q, x: x is None or _hex(q, x)),
    "rows": _rows,
}


def sealed_payload08(payload: dict) -> dict:
    """A stage 08 stop file (preflight.json, rehearsal.json, stop_z<k>.json): only allowlisted fields, each in its
    shape. Raises SealError naming the field, never its value."""
    if not isinstance(payload, dict):
        raise SealError("the payload must be an object")
    extra = sorted(set(payload) - STOP_FIELDS)
    if extra:
        raise SealError(f"fields {extra} are not on the allowlist")
    for field, value in payload.items():
        SCHEMA[field](field, value)
    return payload


LINE_FORMS = (
    re.compile(r"check (\d{1,2} )?[a-z0-9_]+: (pass|FAIL)"),
    re.compile(r"check [a-z0-9_]+ failed(; see [\w./-]+)?"),
    re.compile(r"[\w./-]+ SHA-256: [0-9a-f]{64}"),
    re.compile(r"(commit|rehearsed commit): [0-9a-f]{7,40}"),
    re.compile(r"lap [a-z_]+: \d+(\.\d+)? s"),
    re.compile(r"wrote [\w./-]+\.(json|csv|txt|md|log)"),
    re.compile(r"(preflight|rehearse|blind|report|counts_report|verify|counts_unsealed|labels_committed\([1-4]\)): "
               r"(pass|FAIL|start|done|false|true)"),
    re.compile(r"rounds covered: [1-4](, [1-4]){0,3}"),
    re.compile(r"(kill_criterion_2_fires|tiebreak_round_owed): (true|false)"),
    re.compile(r"rows: (90|65)"),
    re.compile(r"STOP (X|Y|Z[1-4]|AA): see [\w./-]+\.md"),
)


def allowed_line(line: str) -> bool:
    return any(form.fullmatch(line) for form in LINE_FORMS)


class Sink08(Sink):
    """Stage 07's Sink with stage 08's line forms."""

    def __call__(self, line: str) -> None:
        if not allowed_line(line):
            raise SealError("a line outside the allowlist's forms would be printed")
        self.lines.append(line)
        if self.echo is not None:
            self.echo(line)
        if self.log is not None:
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("a") as handle:
                handle.write(line + "\n")


def answer_payload(answer: dict) -> dict:
    """answer.json: the two booleans and nothing else."""
    _answer("answer", answer)
    return {key: bool(answer[key]) for key in ANSWERS}
