"""Step 09 config: configs/gate1_decision.yaml, what memo sections 3, 9, 11, 13 and 14 fix for the decision, the step 09
rules amendment's numbers block, and step 09's paths (design: docs/Step 09 design the Gate 1 decision.md, T1).

No run writes a config. The rehearsal_step09 block is set by a separate commit after STOP CC.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from amon.cache.config import _section

SHIFTS = ("A", "B", "C")
CONFIG = "configs/gate1_decision.yaml"


class DecisionConfigError(RuntimeError):
    """The decision config disagrees with the memo, gate1.yaml or the step 09 rules amendment."""


def load_decision_config(path: Path | None = None) -> dict:
    from amon.config import configs_dir, load_yaml

    return load_yaml(Path(path) if path else configs_dir() / "gate1_decision.yaml")


# --- the memo ------------------------------------------------------------------------------------------------------


def memo_decision_values(memo: str) -> dict:
    """What memo sections 3, 9, 11, 13 and 14 fix for the decision."""
    ties = re.search(r"the one with the largest discounted F\. Ties go to ([ABC]), then ([ABC]), then ([ABC])\.", _section(memo, 3))
    wins = re.search(r"point estimate is lower on at least (two|three) of the four sets", _section(memo, 9))
    b = re.search(r"has F_adj ≥ (\d+) and F_adj / R_adj ≥ ([0-9.]+) at the (\d+)% band", _section(memo, 11))
    confound = re.search(r"item deferral on a shift exceeds ([0-9.]+) times the band's", _section(memo, 13))
    active = re.search(r"only if it changes at least (\d+)% of the deferred set", _section(memo, 14))
    order = [m.lower() for m in re.findall(r"^\d\. \*\*(\(a\) fails|Labels fail|\(b\) fails|Pass)", _section(memo, 12), re.M)]
    if not (ties and wins and b and confound and active and len(order) == 4):
        raise DecisionConfigError("memo sections 3, 9, 11, 12, 13 and 14 do not state the decision rules as expected")
    names = {"(a) fails": "a", "labels fail": "labels", "(b) fails": "b", "pass": "pass"}
    return {"order": [names[m] for m in order], "ties": list(ties.groups()), "min_wins": {"two": 2, "three": 3}[wins.group(1)],
            "min_F_adj": int(b.group(1)), "min_frac": float(b.group(2)), "band": int(b.group(3)),
            "confound_ratio": float(confound.group(1)), "materiality": int(active.group(1)) / 100}


def decision_config_problems(cfg: dict, gate: dict, hand: dict, memo: str) -> list[str]:
    """Every value of gate1_decision.yaml, gate1.yaml or handcheck.yaml the decision uses that differs from the memo."""
    want = memo_decision_values(memo)
    problems = []

    def same(name, have, memo_value):
        if have != memo_value:
            problems.append(f"{name}: {have!r}, the memo has {memo_value!r}")

    bars = (want["min_F_adj"], want["min_frac"])
    same("decision_order", list(cfg["decision_order"]), want["order"])
    same("kept_shift_ties", list(cfg["kept_shift_ties"]), want["ties"])
    same("a_min_wins", int(cfg["a_min_wins"]), want["min_wins"])
    for name, block in (("gate1_decision.yaml", cfg["pass_b"]), ("gate1.yaml", gate["pass_b"]),
                        ("handcheck.yaml", hand["score"]["pass_b"])):
        same(f"{name} pass_b", (int(block["min_F_adj"]), float(block["min_frac"])), bars)
    same("deciding_band", int(cfg["deciding_band"]), want["band"])
    same("handcheck.yaml deciding_band", int(hand["score"]["deciding_band"]), want["band"])
    same("gate1.yaml's first budget", round(float(gate["budgets"][0]) * 100), want["band"])
    same("materiality", float(cfg["materiality"]), want["materiality"])
    same("gate1.yaml materiality_min_swap_frac", float(gate["materiality_min_swap_frac"]), want["materiality"])
    same("confound_ratio", float(cfg["confound_ratio"]), want["confound_ratio"])
    same("gate1.yaml budget_confound_ratio", float(gate["budget_confound_ratio"]), want["confound_ratio"])
    return problems


# --- the rules amendment's numbers block ---------------------------------------------------------------------------

RULES09_KEYS = ("decision order", "kept shift ties", "deciding band", "materiality", "confound ratio", "decision store")


def rules09_values(cfg: dict) -> dict[str, str]:
    return {"decision order": ", ".join(cfg["decision_order"]), "kept shift ties": ", ".join(cfg["kept_shift_ties"]),
            "deciding band": str(int(cfg["deciding_band"])), "materiality": f"{float(cfg['materiality']):.2f}",
            "confound ratio": f"{float(cfg['confound_ratio']):g}", "decision store": str(cfg["decision_store"])}


def rules09_block(cfg: dict) -> str:
    values = rules09_values(cfg)
    return "```text\n" + "".join(f"{name} = {values[name]}\n" for name in RULES09_KEYS) + "```\n"


def rules09_problems(cfg: dict, text: str | None) -> list[str]:
    """Every line of the numbers block that is missing, repeated or different from the config."""
    if text is None:
        return ["the step 09 rules amendment is not committed at HEAD"]
    have, problems = rules09_values(cfg), []
    for name in RULES09_KEYS:
        stated = re.findall(rf"^{re.escape(name)} = (.+?)[ \t]*$", text, flags=re.M)
        if len(stated) != 1:
            problems.append(f"the step 09 rules amendment states {name!r} {len(stated)} times, expected once")
        elif stated[0] != have[name]:
            problems.append(f"{name}: the config has {have[name]!r}, the step 09 rules amendment {stated[0]!r}")
    return problems


# --- paths ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionPaths:
    data_root: Path
    store: Path                # gate1/c9c2c6e/decision, written once
    reports_dir: Path          # reports/step09
    hand: object               # step 07's HandcheckPaths: the rounds and the counts store

    @property
    def final(self) -> Path:
        """Step 08's final store, read through load_results."""
        return Path(self.hand.root) / "score" / "final"

    @property
    def scratch(self) -> Path:
        """The store is built here and moved into place only when every verify check passes."""
        return self.store.parent / f"scratch_{self.store.name}"

    @property
    def report(self) -> Path:
        return self.reports_dir / f"{self.store.name.replace('decision', 'decision_report', 1)}.md"

    @property
    def failures(self) -> Path:
        return self.reports_dir / "failures"

    @property
    def rehearsal_dir(self) -> Path:
        return self.reports_dir / "rehearsal_synthetic"

    def outputs(self) -> list[Path]:
        return [self.store, self.scratch, self.reports_dir, self.failures, self.rehearsal_dir, self.report]


def store_name(cfg: dict, run: int | None = None) -> str:
    """The store's path under $AMON_DATA: the amendment's name for run 1, <name>_run<n> for a later run."""
    n = int(cfg["run"] if run is None else run)
    return str(cfg["decision_store"]) + ("" if n == 1 else f"_run{n}")


def decision_paths(cfg: dict, data_root: Path | None = None, repo: Path | None = None, hand=None) -> DecisionPaths:
    from amon.cascade.handcheck_config import handcheck_paths, load_handcheck_config

    data_root = Path(data_root or os.environ["AMON_DATA"])
    hand = hand or handcheck_paths(load_handcheck_config(), data_root, repo)
    return DecisionPaths(data_root=data_root, store=data_root / store_name(cfg), reports_dir=data_root / cfg["reports_dir"],
                         hand=hand)


def decision_path_problems(paths: DecisionPaths, repo: Path) -> list[str]:
    """No output under processed/, raw/, processed_archive/, prereg/ or the repo (I-68), or inside another store."""
    from amon.cache.config import forbidden_output

    problems = []
    others = [Path(paths.hand.root).resolve(), Path(paths.hand.counts_store).resolve()]
    for path in paths.outputs():
        resolved = Path(path).resolve()
        if forbidden_output(path, paths.data_root, repo):
            problems.append(f"{Path(path).name} resolves under a protected directory")
        if resolved.is_relative_to(Path(repo).resolve()):
            problems.append(f"{Path(path).name} resolves under the repo")
        if any(resolved.is_relative_to(other) for other in others):
            problems.append(f"{Path(path).name} resolves inside the counts or hand-check store")
    return problems


def step09_code(repo: Path) -> list[Path]:
    root = Path(repo)
    return sorted([*(root / "scripts").glob("09*.py"), *(root / "src" / "amon" / "cascade").glob("decision_*.py"),
                   *(root / "src" / "amon").glob("decide.py")])
