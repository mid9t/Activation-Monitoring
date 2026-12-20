"""Step 07 config: configs/handcheck.yaml, what memo section 10 and the step 07 rules amendment fix for the hand
check, and step 07's paths. Design: docs/Step 07 design blind hand check.md, T1.

No run writes a config. The rehearsal block is set by a separate commit after STOP U.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from amon.cache.config import _section, memo_hashes
from amon.config import _expand, configs_dir, load_yaml

ROOTS = ("output_root", "reports_dir")
AMENDMENT_DATE = r"\d{4}-\d{2}-\d{2}"


class HandcheckConfigError(RuntimeError):
    """The config disagrees with the memo or the rules amendment, or a path is not allowed."""


def load_handcheck_config(path: Path | None = None) -> dict:
    """handcheck.yaml with ${VAR} expanded in the output roots."""
    data = load_yaml(Path(path) if path else configs_dir() / "handcheck.yaml")
    for key in ROOTS:
        data[key] = _expand(data[key])
    if isinstance(data.get("score"), dict):                     # step 08's roots (score_config.SCORE_ROOTS)
        data["score"] = dict(data["score"])
        for key in ("output_root", "reports_dir", "counts_report"):
            data["score"][key] = _expand(data["score"][key])
    return data


def amendment_re(name: str) -> re.Pattern:
    """prereg/amendments/<date>-<name>.md, and nothing else."""
    return re.compile(rf"^prereg/amendments/{AMENDMENT_DATE}-{re.escape(name)}\.md$")


# --- memo section 10 ---------------------------------------------------------------------------------------------


def memo_handcheck_values(memo: str) -> dict:
    """What memo sections 10, 11 and 17 fix for the hand check."""
    s10 = _section(memo, 10)
    draw = re.search(r"Draw (\d+) items with the data seed: (\d+) F, (\d+) U and (\d+) correctly classified decoys", s10)
    floor = re.search(r"with at least (\d+) per shift that has items", s10)
    kill = re.search(r"If more than (\d+) of the (\d+) errors are mislabeled", s10)
    more = re.search(r"label (\d+) more items from that shift", _section(memo, 11))
    seed = re.search(r"Data seed and hand-check sampling seed: `(\d+)`", _section(memo, 17))
    if not (draw and floor and kill and more and seed):
        raise HandcheckConfigError("memo sections 10, 11 and 17 do not state the hand-check draw as expected")
    return {
        "total": int(draw.group(1)), "n_F": int(draw.group(2)), "n_U": int(draw.group(3)), "n_decoys": int(draw.group(4)),
        "min_per_shift": int(floor.group(1)), "kill_over": int(kill.group(1)), "errors": int(kill.group(2)),
        "round2_errors": int(more.group(1)), "seed": int(seed.group(1)), "build_commit": memo_hashes(memo)["build_commit"],
    }


def handcheck_config_problems(cfg: dict, gate: dict, memo: str) -> list[str]:
    """Every value of handcheck.yaml (and gate1.yaml's handcheck block) that differs from the memo."""
    want = memo_handcheck_values(memo)
    problems = []

    def same(name, have, memo_value):
        if have != memo_value:
            problems.append(f"{name}: the config differs from the memo")

    m = cfg["memo"]
    same("memo.n_F", int(m["n_F"]), want["n_F"])
    same("memo.n_U", int(m["n_U"]), want["n_U"])
    same("memo.n_decoys", int(m["n_decoys"]), want["n_decoys"])
    same("memo total", int(m["n_F"]) + int(m["n_U"]) + int(m["n_decoys"]), want["total"])
    same("memo.min_per_shift", int(m["min_per_shift"]), want["min_per_shift"])
    same("seed", int(cfg["seed"]), want["seed"])
    same("build_commit", cfg["build_commit"], want["build_commit"])
    same("round2 errors", int(cfg["round2"]["n_F"]) + int(cfg["round2"]["n_U"]), want["round2_errors"])
    same("round2 F and U split", (int(cfg["round2"]["n_F"]), int(cfg["round2"]["n_U"]), int(cfg["round2"]["n_decoys"])),
         (want["n_F"], want["n_U"], want["n_decoys"]))
    r2 = cfg["round2"]
    same("round2 hc_id range", int(r2["hc_last"]) - int(r2["hc_first"]) + 1, int(r2["n_F"]) + int(r2["n_U"]) + int(r2["n_decoys"]))
    s = cfg["supplement"]
    same("sheet_rows", int(cfg["sheet_rows"]), want["total"] + int(s["n_F"]) + int(s["n_U"]))
    hand = gate["handcheck"]
    same("gate1.yaml handcheck", {k: int(hand[k]) for k in ("n_F", "n_U", "n_decoys", "min_per_shift", "kill_if_mislabeled_over")},
         {"n_F": want["n_F"], "n_U": want["n_U"], "n_decoys": want["n_decoys"], "min_per_shift": want["min_per_shift"],
          "kill_if_mislabeled_over": want["kill_over"]})
    same("shifts", list(cfg["shifts"]), ["A", "B", "C"])
    same("dataset labels", {k: int(v) for k, v in cfg["dataset_label"].items()}, {"A": 1, "B": 0, "C": 0})
    same("allowlist row_count", int(cfg["allowlist"]["row_count"]), int(cfg["sheet_rows"]))
    return problems


# --- the rules amendment's block -----------------------------------------------------------------------------------

RULES_KEYS = (
    ("memo F", ("memo", "n_F")), ("memo U", ("memo", "n_U")), ("memo decoys", ("memo", "n_decoys")),
    ("minimum per shift", ("memo", "min_per_shift")), ("supplement shift", ("supplement", "shift")),
    ("supplement F", ("supplement", "n_F")), ("supplement U", ("supplement", "n_U")), ("sheet rows", ("sheet_rows",)),
    ("round 2 F", ("round2", "n_F")), ("round 2 U", ("round2", "n_U")), ("round 2 decoys", ("round2", "n_decoys")),
    ("round 2 first hc_id", ("round2", "hc_first")), ("round 2 last hc_id", ("round2", "hc_last")),
    ("salt F", ("salts", "F")), ("salt U", ("salts", "U")), ("salt decoy", ("salts", "decoy")),
    ("salt sheet", ("salts", "sheet")), ("salt sheet round 2", ("salts", "sheet_round2")), ("seed", ("seed",)),
)


def _get(cfg: dict, path: tuple):
    value = cfg
    for key in path:
        value = value[key]
    return value


def rules_block(cfg: dict) -> str:
    """The rules amendment's fenced block: every size, salt and the seed, one per line, as code reads them back."""
    lines = []
    for name, path in RULES_KEYS:
        value = _get(cfg, path)
        if name.endswith("hc_id"):
            value = f"{int(value):04d}"
        lines.append(f"{name} = {value}")
    return "```text\n" + "\n".join(lines) + "\n```\n"


def parse_rules(text: str) -> dict:
    """Each RULES_KEYS line stated exactly once in the amendment. Returns name -> text value."""
    found = {}
    for name, _ in RULES_KEYS:
        values = re.findall(rf"^{re.escape(name)} = (\S+)\s*$", text, flags=re.M)
        if len(values) != 1:
            raise HandcheckConfigError(f"the rules amendment states {name!r} {len(values)} times, expected once")
        found[name] = values[0]
    return found


def rules_problems(cfg: dict, text: str | None) -> list[str]:
    """Every size, salt or seed in the config that differs from the rules amendment's block."""
    if text is None:
        return ["the step 07 rules amendment is not committed at HEAD"]
    try:
        stated = parse_rules(text)
    except HandcheckConfigError as error:
        return [str(error)]
    problems = []
    for name, path in RULES_KEYS:
        have = _get(cfg, path)
        have = f"{int(have):04d}" if name.endswith("hc_id") else str(have)
        if stated[name] != have:
            problems.append(f"{name}: the config differs from the rules amendment")
    return problems


# --- paths ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HandcheckPaths:
    data_root: Path
    root: Path                 # gate1/c9c2c6e/handcheck
    reports_dir: Path          # reports/step07
    counts_store: Path         # gate1/c9c2c6e/counts, read only through load_counts

    @property
    def processed(self) -> Path:
        return self.data_root / "processed"

    def round_dir(self, n: int = 1) -> Path:
        return self.root / f"round{int(n)}"

    def labels_dir(self, n: int = 1) -> Path:
        """Ryu's working folder, beside the store and outside its hash list."""
        return self.root / f"round{int(n)}_labels"

    def scratch(self, n: int = 1) -> Path:
        """The draw works here, beside the store, and moves the round into place only when every check passes. It
        holds item text, so it never sits under reports/."""
        return self.root / f"scratch_round{int(n)}"

    @property
    def failures(self) -> Path:
        """Sealed tracebacks: they may hold values, so they sit beside the store, never under reports/."""
        return self.root / "failures"

    @property
    def marker(self) -> Path:
        return self.reports_dir / "draw_started.json"

    def marker_for(self, n: int = 1) -> Path:
        """Round 1's marker is draw_started.json; a tie-break round has its own."""
        return self.marker if int(n) == 1 else self.reports_dir / f"draw_started_round{int(n)}.json"

    @property
    def rehearsal_dir(self) -> Path:
        return self.reports_dir / "rehearsal_synthetic"

    def outputs(self) -> list[Path]:
        return [self.root, self.reports_dir]


def handcheck_paths(cfg: dict, data_root: Path | None = None, repo: Path | None = None) -> HandcheckPaths:
    from amon.cascade.counts_config import counts_store_under

    data_root = Path(data_root or os.environ["AMON_DATA"])
    return HandcheckPaths(data_root=data_root, root=Path(cfg["output_root"]), reports_dir=Path(cfg["reports_dir"]),
                          counts_store=counts_store_under(data_root, repo))


def path_problems(paths: HandcheckPaths, repo: Path) -> list[str]:
    """No output under processed/, raw/, processed_archive/, prereg/ or the repo (I-68)."""
    from amon.cache.config import forbidden_output

    problems = []
    for path in paths.outputs():
        hit = forbidden_output(path, paths.data_root, repo)
        if hit:
            problems.append(f"{Path(path).name} resolves under a protected directory")
        if Path(path).resolve().is_relative_to(Path(repo).resolve()):
            problems.append(f"{Path(path).name} resolves under the repo")
    return problems
