"""Stage 09's second version of the rule, for verify check 5 (design: T3; Verify). It shares no code with amon.decide:
it reads the order from the memo's text rather than the config, compares discounted F by whole-number cross-multiplication
and ranks every shift.
"""

from __future__ import annotations

import re


def whole(text: str) -> tuple[int, int]:
    top, bottom = text.split("/")
    return int(top), int(bottom)


def larger(x: str, y: str) -> int:
    """1, 0 or -1 as the fraction x is above, equal to or below y. Denominators are positive."""
    (a, b), (c, d) = whole(x), whole(y)
    return (a * d > c * b) - (a * d < c * b)


def memo_ties(memo: str) -> list[str]:
    found = re.search(r"largest discounted F\. Ties go to (\w), then (\w), then (\w)\.", memo)
    return list(found.groups())


def ranked(shifts: dict, ties: list[str]) -> list[str]:
    """Every shift, largest discounted F first, equal ones in the memo's tie order. Insertion by pairwise comparison."""
    out: list[str] = []
    for shift in ties:
        at = len(out)
        while at > 0 and larger(shifts[shift]["kept_F_adj"]["exact"], shifts[out[at - 1]]["kept_F_adj"]["exact"]) > 0:
            at -= 1
        out.insert(at, shift)
    return out


def second_decision(condition_a: dict, results: dict, memo: str, min_wins: int) -> dict:
    """branch, kept shift, and the order of shifts. (a) is counted again from the stored whole numbers."""
    wins = sum(1 for row in condition_a["sets"].values() if row["whole_numbers"]["llm"] < row["whole_numbers"]["probe"])
    order = ranked(results["shifts"], memo_ties(memo))
    passing = [s for s in order if results["shifts"][s]["verdict_b"]]
    kill = results["kill_criterion_2"]
    if wins < min_wins:
        branch = "fail_a"
    elif kill["k"] > kill["over"]:
        branch = "kill_label_noise"
    elif not passing:
        branch = "fail_b"
    else:
        branch = "pass"
    return {"branch": branch, "kept_shift": passing[0] if branch == "pass" else None, "order_of_shifts": order}


def reaches(exact: str, gain: float) -> bool:
    """Is the fraction at least the double, by whole numbers?"""
    (a, b), (c, d) = whole(exact), float(gain).as_integer_ratio()
    return a * d >= c * b


def second_ceiling(budget: dict, d: int) -> int:
    """The best net gain with d items deferred, counted as errors: start from no deferral, fix as many as d allows, and
    take the result from the band's own errors."""
    probe_alone = budget["F"] + budget["U"] + budget["probe_errors_inside_band"]
    fixable = budget["F"] + (budget["D"] - budget["I"] if budget["probe_errors_inside_band"] else 0)
    return budget["R"] - (probe_alone - min(d, fixable))
