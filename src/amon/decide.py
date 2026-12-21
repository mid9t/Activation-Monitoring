"""The Gate 1 decision rule (memo sections 3, 12, 14; design: The decision rule; D1, D3, D5 to D7). Pure functions on
the values stages 06 and 08 stored. Nothing here opens a file, and nothing is decided by eye.

- (a) is condition_a.json's stored verdict; stage 06 decided it in whole numbers.
- (b) is each shift's stored verdict_b and kept_F_adj. No mislabel rate is applied to a count here, and discounted F is
  compared as exact fractions, never as doubles.
- m, DEFF, the detectable gain and delta are the counts store's own values, returned unchanged.
- A tie-break round that ran is recorded and is not a branch.
- The ceiling is report-only, defined after the counts were seen. No function that decides takes it.
"""

from __future__ import annotations

from fractions import Fraction

FAILS = {"a": "fail_a", "labels": "kill_label_noise", "b": "fail_b"}
DELTA_UNIT = "weighted error"


class DecisionRefused(RuntimeError):
    """The stored values do not lead to a decision under the rules. Stage 09 writes nothing."""


def label_outcome(outcome: str, confounded: bool) -> str:
    """A confounded Positive or Conditional positive does not count as a general claim."""
    if confounded and outcome in {"Positive", "Conditional positive"}:
        return "Budget-confounded positive"
    return outcome


def refuse_open_routes(owed: list, kill: dict) -> None:
    """A round still owed, a relabel route, or kill criterion 2 without its exit: none has a decision at stage 09."""
    if owed:
        raise DecisionRefused(f"the pinned blind record still owes a tie-break round ({', '.join(owed)})")
    if kill["fires"]:
        path = (kill["exit"] or {}).get("path", "")
        if path.endswith("-relabel-route.md"):
            raise DecisionRefused("kill criterion 2 fired and the relabel route is committed: stage 09 has no design for it")
        if not path.endswith("-kill2-decision.md"):
            raise DecisionRefused("kill criterion 2 fired and no exit amendment is committed")


def check_answers(condition_a: dict, kill: dict, shifts: dict) -> dict[str, bool]:
    """Each check's answer, in memo section 12's order."""
    return {"a": condition_a["verdict"]["pass"] is True, "labels": kill["fires"] is False,
            "b": any(row["verdict_b"] is True for row in shifts.values())}


def branch_of(answers: dict[str, bool], order: list[str]) -> str:
    """The first check that fails names the branch."""
    for check in order:
        if check == "pass":
            break
        if not answers[check]:
            return FAILS[check]
    return "pass"


def exact(value: dict) -> Fraction:
    return Fraction(value["exact"])


def kept_shift(shifts: dict, ties: list[str]) -> str | None:
    """Among the shifts whose stored verdict_b is true, the largest kept_F_adj as a fraction. An exact tie goes to the
    shift named first in `ties` (memo section 3: A, then C, then B)."""
    kept = None
    for shift in ties:
        if shifts[shift]["verdict_b"] is True and (kept is None or exact(shifts[shift]["kept_F_adj"]) > exact(shifts[kept]["kept_F_adj"])):
            kept = shift
    return kept


def shift_order(shifts: dict, ties: list[str]) -> list[str]:
    """Every shift, largest kept_F_adj first and exact ties in `ties` order. For verify's comparison only."""
    return sorted(ties, key=lambda s: -exact(shifts[s]["kept_F_adj"]))


def supports_positive(kept_f_adj: dict, F: int, gain: float) -> dict[str, bool]:
    """Memo section 14: could swapping in every F item reach the detectable gain? The discounted F answers (D6), with F
    before the discount beside it. The gain's double is compared at its exact value."""
    return {"can_support_positive": exact(kept_f_adj) >= Fraction(gain),
            "can_support_positive_raw_F": Fraction(int(F)) >= Fraction(gain)}


def best_net_gain(d: int, *, F: int, I: int, D: int, inside: int) -> int:
    """The most errors a rule deferring d items can remove, net of the band's (report-only, D7). Items a rule does not
    defer keep the probe's call. `inside` is how many of the band's D items the probe gets wrong: all of them (shift A)
    or none (B and C). A mix has no formula here."""
    if inside == D:
        return min(d, F + D - I) - (D - I)
    if inside == 0:
        return min(d, F) + I
    raise DecisionRefused(f"the probe is wrong on {inside} of the band's {D} items: the ceiling has no rule for a mixed band")


def ceiling(budget: dict, ratio) -> dict:
    """The best net gain at the band's own deferral, and at `ratio` times it (whole items, rounded down)."""
    F, I, D, inside = (int(budget[k]) for k in ("F", "I", "D", "probe_errors_inside_band"))
    more = int(Fraction(str(ratio)) * D)
    return {"probe_errors_inside_band": inside,
            "at_band": {"deferred": D, "best_net_gain": best_net_gain(D, F=F, I=I, D=D, inside=inside)},
            "at_ratio": {"deferred": more, "best_net_gain": best_net_gain(more, F=F, I=I, D=D, inside=inside)}}


def decide(condition_a: dict, results: dict, counts: dict, owed: list, cfg: dict) -> dict:
    """The branch, the checks' answers, the kept shift with its discounted F and delta, the support answers and the
    report-only ceiling. `counts`: shift -> counts_<shift>.json."""
    kill, shifts = results["kill_criterion_2"], results["shifts"]
    refuse_open_routes(owed, kill)
    answers = check_answers(condition_a, kill, shifts)
    branch = branch_of(answers, cfg["decision_order"])
    kept = kept_shift(shifts, cfg["kept_shift_ties"]) if branch == "pass" else None
    band = str(cfg["deciding_band"])
    return {
        "branch": branch,
        "order": [{"check": name, "pass": answers[name]} for name in cfg["decision_order"] if name != "pass"],
        "kept_shift": kept,
        "kept_F_adj": dict(shifts[kept]["kept_F_adj"]) if kept else None,
        "delta": {"value": counts[kept]["delta"], "shift": kept, "unit": DELTA_UNIT} if kept else None,
        "passing_shifts": [s for s in sorted(shifts) if shifts[s]["verdict_b"] is True],
        "tie_break_ran": any(int(r["round"]) >= 2 for r in results["rounds"]),
        "support": {s: supports_positive(shifts[s]["kept_F_adj"], counts[s]["gain_detail"]["F"], counts[s]["gain_detail"]["gain"])
                    for s in sorted(shifts)},
        "ceiling": {s: ceiling(counts[s]["budgets"][band], cfg["confound_ratio"]) for s in sorted(shifts)},
    }
