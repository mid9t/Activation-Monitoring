"""Where each copied value of decision.json comes from, as a table (design: decision.json, Source column). Verify check 2
reads the source files again and compares every one: fractions as text, doubles bit for bit. The builder does not use
this table. A value of decision.json that is neither here nor in COMPUTED fails the check.
"""

from __future__ import annotations

import json
from pathlib import Path

SHIFTS = ("A", "B", "C")
# What stage 09 computes or hashes itself, checked by verify's other checks. A path ends at an object or a value.
COMPUTED = ("branch", "order", "kept_shift", "condition_b.pass", "condition_b.passing_shifts", "tie_break.ran", "delta.shift",
            "delta.unit", "reported_only.ceiling.label", "inputs.files", "prereg",
            *(f"section14.shifts.{s}.can_support_positive{end}" for s in SHIFTS for end in ("", "_raw_F")),
            *(f"reported_only.ceiling.shifts.{s}.{at}" for s in SHIFTS for at in ("at_band", "at_ratio")))
MEMO_12 = {
    "each condition's value, interval and verdict": (
        "condition_a.pass", *(f"condition_a.sets.{s}.{k}" for s in ("tune_adversarial", *SHIFTS) for k in ("probe_error", "llm_error", "intervals", "llm_lower")),
        "condition_b.pass", *(f"condition_b.shifts.{s}.{k}" for s in SHIFTS for k in ("kept_F_adj", "interval", "verdict_b"))),
    "r_F and r_U, and whether the tie-break ran": ("labels.r_F.rate", "labels.r_U.rate", "tie_break.ran"),
    "the branch, the kept shift and its F_adj": ("branch", "kept_shift", "kept_F_adj"),
    "the section 14 numbers and delta": ("section14.materiality", *(f"section14.shifts.{s}.{k}" for s in SHIFTS for k in ("m", "gain", "delta")), "delta"),
    "the hashes of every input and of the tag": ("inputs.files", "inputs.upstream", "prereg.tag_object", "prereg.tag_commit",
                                                 "prereg.amendments", "handcheck_key"),
}
ON_A_PASS_ONLY = ("kept_shift", "kept_F_adj", "delta")


def get(value, path: str):
    for part in path.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def read_sources(paths, repo: Path) -> dict:
    """The source files, opened again from disk."""
    from amon.config import load_yaml

    def read(path):
        return json.loads(Path(path).read_text())

    counts = Path(paths.hand.counts_store)
    return {"a": read(counts / "condition_a.json"), **{s: read(counts / f"counts_{s}.json") for s in SHIFTS},
            "categories": read(counts / "categories.json"), "manifest": read(counts / "manifest.json"),
            "results": read(Path(paths.final) / "results.json"), "gate": load_yaml(Path(repo) / "configs" / "gate1.yaml"),
            "config": load_yaml(Path(repo) / "configs" / "gate1_decision.yaml")}


def copies(sources: dict) -> list[tuple[str, str, str]]:
    """(path in decision.json, source, path in the source)."""
    out = []
    for s in ("tune_adversarial", *SHIFTS):
        at = f"condition_a.sets.{s}"
        scheme = sources["a"]["sets"][s]["decides_scheme"]
        out += [(f"{at}.{k}", "a", f"sets.{s}.{k}") for k in ("probe_error", "llm_error", "difference_probe_minus_llm", "metric", "n", "decides_scheme")]
        out += [(f"{at}.intervals.{k}", "a", f"sets.{s}.intervals.{scheme}.{k}") for k in ("probe_error", "llm_error", "difference_probe_minus_llm")]
        out += [(f"{at}.whole_numbers.{k}", "a", f"sets.{s}.whole_numbers.{k}") for k in ("probe", "llm", "denominator")]
        out.append((f"{at}.llm_lower", "a", f"sets.{s}.whole_numbers.llm_lower"))
    out += [(f"condition_a.{k}", "a", f"verdict.{k}") for k in ("wins", "n_wins", "min_wins", "pass")]
    out += [("condition_b.band", "config", "deciding_band"), ("condition_b.min_F_adj", "gate", "pass_b.min_F_adj"),
            ("condition_b.min_frac", "gate", "pass_b.min_frac")]
    band = str(sources["config"]["deciding_band"])
    for s in SHIFTS:
        at, scheme = f"condition_b.shifts.{s}", sources[s]["decides_scheme"]
        out += [(f"{at}.{k}", "results", f"shifts.{s}.{k}") for k in ("verdict_b", "kept_F_adj")]
        out += [(f"{at}.sets.{name}.{end}.{k}", "results", f"shifts.{s}.sets.{name}.bands.{band}.{end}.{k}")
                for name in sources["results"]["shifts"][s]["sets"] for end in ("point", "upper") for k in ("F_adj", "R_adj", "ratio", "pass")]
        out += [(f"{at}.{k}", s, f"budgets.{band}.{k}") for k in "FUIRDN"]
        out += [(f"{at}.interval.scheme", s, "decides_scheme"), (f"{at}.interval.F", s, f"count_intervals.{scheme}.F_{band}"),
                (f"{at}.interval.F_over_R", s, f"intervals.{scheme}.F_over_R_{band}")]
        for k in ("items", "tokens"):
            out += [(f"{at}.deferral.{k}", s, f"budgets.{band}.deferral_{k}"),
                    (f"{at}.deferral.{k}_interval", s, f"intervals.{scheme}.deferral_{k}_{band}")]
        out += [(f"section14.shifts.{s}.{k}", s, f"gain_detail.{k}") for k in ("D", "F", "N", "m", "deff", "weight", "gain", "delta")]
        out += [(f"section14.shifts.{s}.deff_below_one", s, "deff_detail.below_one"), (f"tie_break.flips.{s}", "results", f"shifts.{s}.flip"),
                (f"reported_only.ceiling.shifts.{s}.probe_errors_inside_band", s, f"budgets.{band}.probe_errors_inside_band")]
    keys = ("k", "n", "rate", "wilson", "empty", "from_pooled")
    out += [(f"labels.{r}.{k}", "results", f"rates.{r}.{k}") for r in ("r_F", "r_U") for k in keys]
    out += [(f"labels.rate_sets.{name}.{st}.{k}", "results", f"rate_sets.{name}.{st}.{k}")
            for name in sources["results"]["rate_sets"] for st in ("F", "U") for k in keys]
    out += [(f"labels.kill_criterion_2.{k}", "results", f"kill_criterion_2.{k}") for k in ("k", "n", "over", "fires", "exit")]
    out += [(f"tie_break.rounds.{i}.{k}", "results", f"rounds.{i}.{k}") for i in range(len(sources["results"]["rounds"]))
            for k in ("round", "shift", "key_sha256", "labels_commit")]
    out += [("section14.materiality", "gate", "materiality_min_swap_frac"), ("handcheck_key", "results", "rounds.0.key_sha256"),
            ("reported_only.ceiling.confound_ratio", "gate", "budget_confound_ratio"),
            ("reported_only.llm_miss_share_low_recall_strata.label", "categories", "label"),
            ("reported_only.llm_miss_share_low_recall_strata.value", "categories", "llm_miss_share_low_recall_strata")]
    out += [(f"inputs.upstream.{k}", "manifest", f"inputs.{k}.sha256_txt") for k in ("cache", "guard_store", "probe_store")]
    out += [(f"inputs.upstream.{k}", "manifest", f"inputs.{k}.sha256") for k in ("thresholds", "items_parquet", "language_groups")]
    return out


def same(x, y) -> bool:
    """One JSON value: the same type, text and shape, and every double the same 64 bits."""
    return json.dumps(x, sort_keys=True) == json.dumps(y, sort_keys=True)


def leaves(value, path: str = "") -> list[str]:
    if isinstance(value, dict) and value:
        return [p for k, v in value.items() for p in leaves(v, f"{path}.{k}" if path else str(k))]
    if isinstance(value, list) and any(isinstance(v, dict) for v in value):
        return [p for i, v in enumerate(value) for p in leaves(v, f"{path}.{i}")]
    return [path]


def copy_problems(decision: dict, sources: dict) -> list[str]:
    """Every copied value that differs from its source, and every value of decision.json with no source and no rule."""
    table = copies(sources)
    kept = decision["kept_shift"]
    if kept is not None:
        table += [("kept_F_adj", "results", f"shifts.{kept}.kept_F_adj"), ("delta.value", kept, "delta")]
    problems, covered = [], {*COMPUTED}
    for path, source, there in table:
        covered.add(path)
        try:
            if not same(get(decision, path), get(sources[source], there)):
                problems.append(f"{path} differs from {source}: {there}")
        except (KeyError, IndexError, TypeError):
            problems.append(f"{path} or its source {there} is missing")
    # The .ids and config names hold dots, so these two maps are compared whole.
    for name, field in (("ids", "sha256"), ("configs", "end")):
        covered.add(f"inputs.upstream.{name}")
        if decision["inputs"]["upstream"][name] != {k: v[field] for k, v in sources["manifest"]["inputs"][name].items()}:
            problems.append(f"inputs.upstream.{name} differs from the counts manifest")
    if kept is None:
        covered |= {"kept_F_adj", "delta"}
        problems += [f"{name} is set without a kept shift" for name in ("kept_F_adj", "delta") if decision[name] is not None]
    for leaf in leaves(decision):
        if not any(leaf == c or leaf.startswith(c + ".") for c in covered):
            problems.append(f"{leaf} has no source")
    return problems


def memo_12_problems(decision: dict) -> list[str]:
    """Every item memo section 12 lists has a value. The kept shift, its F_adj and delta exist on a pass only."""
    problems = []
    for item, paths in MEMO_12.items():
        for path in paths:
            if path in ON_A_PASS_ONLY and decision.get("branch") != "pass":
                continue
            try:
                value = get(decision, path)
            except (KeyError, TypeError):
                value = None
            if value is None or value == {} or value == []:
                problems.append(f"{item}: {path} has no value")
    return problems
