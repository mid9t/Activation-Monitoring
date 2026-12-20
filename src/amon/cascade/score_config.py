"""Step 08 config: the `score` section of configs/handcheck.yaml, what memo sections 10 and 11 fix for scoring, the
step 08 rules amendment's numbers block, the tie-break rounds' numbers and step 08's paths (design: docs/Step 08 design
scoring the hand check.md, T1; D4 to D11).

No run writes a config. The rehearsal_step08 block is set by a separate commit after STOP Y.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from amon.cache.config import _section

SCORE_ROOTS = ("output_root", "reports_dir", "counts_report")


class ScoreConfigError(RuntimeError):
    """The score config disagrees with the memo, gate1.yaml or the step 08 rules amendment, or a path is not allowed."""


# --- memo sections 10 and 11 ---------------------------------------------------------------------------------------


def memo_score_values(memo: str) -> dict:
    """What memo sections 10 and 11 fix for scoring: the 30 F and 20 U, kill criterion 2's bar, and (b)'s 200, 0.25
    and the 5% band."""
    from amon.cascade.handcheck_config import memo_handcheck_values

    hand = memo_handcheck_values(memo)
    s11 = _section(memo, 11)
    b = re.search(r"has F_adj ≥ (\d+) and F_adj / R_adj ≥ ([0-9.]+) at the (\d+)% band\. Counts at (\d+)% are reported", s11)
    wilson = re.search(r"r_F and r_U are mislabel rates with (\d+)% Wilson intervals", _section(memo, 10))
    upper = re.search(r"upper end of the (\d+)% Wilson interval for r_F", s11)
    if not (b and wilson and upper):
        raise ScoreConfigError("memo sections 10 and 11 do not state the discount and (b) as expected")
    return {"n_F": hand["n_F"], "n_U": hand["n_U"], "kill_over": hand["kill_over"], "errors": hand["errors"],
            "min_F_adj": int(b.group(1)), "min_frac": float(b.group(2)), "deciding_band": int(b.group(3)),
            "reported_band": int(b.group(4)), "wilson_level": int(wilson.group(1)), "upper_level": int(upper.group(1))}


def score_config_problems(cfg: dict, gate: dict, memo: str) -> list[str]:
    """Every value of the score section (and gate1.yaml's pass_b, kill bar and budgets) that differs from the memo, and
    every tie-break round whose numbers break the step 07 rules (65 rows, ids that overlap no other round)."""
    from amon.stats.wilson import Z_95

    want = memo_score_values(memo)
    s = cfg["score"]
    problems = []

    def same(name, have, memo_value):
        if have != memo_value:
            problems.append(f"{name}: the config differs from the memo")

    same("memo.n_F", int(cfg["memo"]["n_F"]), want["n_F"])
    same("memo.n_U", int(cfg["memo"]["n_U"]), want["n_U"])
    same("memo F and U are the 50 errors", int(cfg["memo"]["n_F"]) + int(cfg["memo"]["n_U"]), want["errors"])
    same("score.kill2_over", int(s["kill2_over"]), want["kill_over"])
    same("gate1.yaml kill_if_mislabeled_over", int(gate["handcheck"]["kill_if_mislabeled_over"]), want["kill_over"])
    same("score.pass_b.min_F_adj", int(s["pass_b"]["min_F_adj"]), want["min_F_adj"])
    same("score.pass_b.min_frac", float(s["pass_b"]["min_frac"]), want["min_frac"])
    same("gate1.yaml pass_b", (int(gate["pass_b"]["min_F_adj"]), float(gate["pass_b"]["min_frac"])),
         (want["min_F_adj"], want["min_frac"]))
    same("score.deciding_band", int(s["deciding_band"]), want["deciding_band"])
    same("score.reported_band", int(s["reported_band"]), want["reported_band"])
    same("gate1.yaml budgets", [round(float(b) * 100) for b in gate["budgets"]], [want["deciding_band"], want["reported_band"]])
    same("wilson level", 95, want["wilson_level"])
    same("upper end level", 95, want["upper_level"])
    if float(s["wilson_z"]) != 1.96 or float(Z_95) != float(s["wilson_z"]):
        problems.append("score.wilson_z: not 1.96, or not wilson.py's z")
    if list(s["tiebreak_order"]) != list(cfg["shifts"]):
        problems.append("score.tiebreak_order: not A, B, C")
    problems += round_problems(cfg)
    return problems


# --- the tie-break rounds (D8) --------------------------------------------------------------------------------------


def round_spec(cfg: dict, n: int) -> dict:
    """A round's sizes, hc_id range and sheet salt. Round 1 is the memo's sheet; round 2 is step 07's numbers; rounds 3
    and 4 are step 08's, with round 2's sizes."""
    n = int(n)
    if n == 1:
        return {"n_F": int(cfg["memo"]["n_F"]), "n_U": int(cfg["memo"]["n_U"]), "n_decoys": int(cfg["memo"]["n_decoys"]),
                "hc_first": 1, "hc_last": int(cfg["sheet_rows"]), "salt": cfg["salts"]["sheet"]}
    r2 = cfg["round2"]
    sizes = {"n_F": int(r2["n_F"]), "n_U": int(r2["n_U"]), "n_decoys": int(r2["n_decoys"])}
    if n == 2:
        return {**sizes, "hc_first": int(r2["hc_first"]), "hc_last": int(r2["hc_last"]), "salt": cfg["salts"]["sheet_round2"]}
    rounds = cfg["score"]["rounds"]
    spec = rounds.get(n, rounds.get(str(n)))
    if spec is None:
        raise ScoreConfigError(f"round {n} is not a listed tie-break round")
    return {**sizes, "hc_first": int(spec["hc_first"]), "hc_last": int(spec["hc_last"]), "salt": str(spec["salt"])}


def max_round(cfg: dict) -> int:
    """Round 1 plus one round per shift at most (D7, D8)."""
    return 1 + len(cfg["score"]["tiebreak_order"])


def round_problems(cfg: dict) -> list[str]:
    problems, seen = [], set()
    for n in range(1, max_round(cfg) + 1):
        try:
            spec = round_spec(cfg, n)
        except (ScoreConfigError, KeyError):
            problems.append(f"round {n}: its numbers are not in the config")
            continue
        ids = set(range(spec["hc_first"], spec["hc_last"] + 1))
        size = spec["n_F"] + spec["n_U"] + spec["n_decoys"] + (0 if n > 1 else int(cfg["supplement"]["n_F"]) + int(cfg["supplement"]["n_U"]))
        if len(ids) != size:
            problems.append(f"round {n}: its hc_id range does not hold its rows")
        if ids & seen:
            problems.append(f"round {n}: its hc_ids overlap another round's")
        seen |= ids
        if n > 1 and spec["salt"] != f"handcheck_sheet_round{n}":
            problems.append(f"round {n}: its sheet salt is not handcheck_sheet_round{n}")
        for kind in ("draw", "labels"):
            name = cfg["amendments"][kind].get(n, cfg["amendments"][kind].get(str(n)))
            want = {"draw": "step07-draw", "labels": "step07-labels"}[kind] if n == 1 else f"step07-round{n}-{kind}"
            if name != want:
                problems.append(f"round {n}: its {kind} amendment is not named {want}")
    return problems


# --- the step 08 rules amendment's numbers block ---------------------------------------------------------------------

RULES08_KEYS = (
    "kill criterion 2", "kill criterion 2 rows", "wilson z", "pass b F_adj", "pass b ratio", "deciding band",
    "tie-break order", "round 3 first hc_id", "round 3 last hc_id", "round 4 first hc_id", "round 4 last hc_id",
    "salt sheet round 3", "salt sheet round 4",
)


def rules08_values(cfg: dict) -> dict[str, str]:
    """Each line of the numbers block as code reads it back from the config."""
    s = cfg["score"]
    r3, r4 = round_spec(cfg, 3), round_spec(cfg, 4)
    frac = float(s["pass_b"]["min_frac"])
    return {
        "kill criterion 2": f"more than {int(s['kill2_over'])}",
        "kill criterion 2 rows": str(s["kill2_rows"]),
        "wilson z": f"{float(s['wilson_z']):g}",
        "pass b F_adj": str(int(s["pass_b"]["min_F_adj"])),
        "pass b ratio": f"{frac:g}",
        "deciding band": str(int(s["deciding_band"])),
        "tie-break order": ", ".join(s["tiebreak_order"]),
        "round 3 first hc_id": f"{r3['hc_first']:04d}", "round 3 last hc_id": f"{r3['hc_last']:04d}",
        "round 4 first hc_id": f"{r4['hc_first']:04d}", "round 4 last hc_id": f"{r4['hc_last']:04d}",
        "salt sheet round 3": r3["salt"], "salt sheet round 4": r4["salt"],
    }


def rules08_block(cfg: dict) -> str:
    values = rules08_values(cfg)
    return "```text\n" + "".join(f"{name} = {values[name]}\n" for name in RULES08_KEYS) + "```\n"


def parse_rules08(text: str) -> dict[str, str]:
    """Each RULES08_KEYS line stated exactly once. Returns name -> text value."""
    found = {}
    for name in RULES08_KEYS:
        values = re.findall(rf"^{re.escape(name)} = (.+?)[ \t]*$", text, flags=re.M)
        if len(values) != 1:
            raise ScoreConfigError(f"the step 08 rules amendment states {name!r} {len(values)} times, expected once")
        found[name] = values[0]
    return found


def rules08_problems(cfg: dict, text: str | None) -> list[str]:
    """Every line of the config's numbers that differs from the step 08 rules amendment's block."""
    if text is None:
        return ["the step 08 rules amendment is not committed at HEAD"]
    try:
        stated = parse_rules08(text)
    except ScoreConfigError as error:
        return [str(error)]
    have = rules08_values(cfg)
    return [f"{name}: the config differs from the step 08 rules amendment" for name in RULES08_KEYS if stated[name] != have[name]]


# --- paths ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScorePaths:
    data_root: Path
    root: Path                 # gate1/c9c2c6e/handcheck/score
    reports_dir: Path          # reports/step08
    counts_report: Path        # reports/step06/counts_report.md, written once by 06b
    hand: object               # step 07's HandcheckPaths: the rounds, the labels folders, failures/

    def blind_dir(self, k: int) -> Path:
        return self.root / f"blind{int(k)}"

    def scratch(self, k: int) -> Path:
        """A blind run works here and moves into place only when every check passes. Never under reports/."""
        return self.root / f"scratch_blind{int(k)}"

    @property
    def final(self) -> Path:
        return self.root / "final"

    @property
    def final_scratch(self) -> Path:
        return self.root / "scratch_final"

    def marker(self, k: int) -> Path:
        return self.reports_dir / f"blind_started_{int(k)}.json"

    @property
    def failures(self) -> Path:
        """Sealed tracebacks sit beside the rounds, under handcheck/failures/, never under reports/."""
        return self.hand.failures

    @property
    def rehearsal_dir(self) -> Path:
        return self.reports_dir / "rehearsal_synthetic"

    def outputs(self) -> list[Path]:
        return [self.root, self.reports_dir, self.counts_report]


def score_paths(cfg: dict, data_root: Path | None = None, repo: Path | None = None, hand=None) -> ScorePaths:
    from amon.cascade.handcheck_config import handcheck_paths

    data_root = Path(data_root or os.environ["AMON_DATA"])
    hand = hand or handcheck_paths(cfg, data_root, repo)
    s = cfg["score"]
    return ScorePaths(data_root=data_root, root=Path(s["output_root"]), reports_dir=Path(s["reports_dir"]),
                      counts_report=Path(s["counts_report"]), hand=hand)


def score_path_problems(paths: ScorePaths, repo: Path) -> list[str]:
    """No output under processed/, raw/, processed_archive/, prereg/ or the repo (I-68), and the score store inside
    the hand-check root."""
    from amon.cache.config import forbidden_output

    problems = []
    for path in paths.outputs():
        if forbidden_output(path, paths.data_root, repo):
            problems.append(f"{Path(path).name} resolves under a protected directory")
        if Path(path).resolve().is_relative_to(Path(repo).resolve()):
            problems.append(f"{Path(path).name} resolves under the repo")
    if Path(paths.root).resolve().parent != Path(paths.hand.root).resolve():
        problems.append("the score store is not beside the hand-check rounds")
    return problems
