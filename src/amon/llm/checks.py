"""GPU-side checks of the stored scores: determinism, agreement and prefixes (design: Verification checks).

Each rerun is a single, unpadded full pass. Every check records where its extremes occur
(item, split, turn and kind), the lesson from step 02's agreement check.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cache.extract import pack_batches
from amon.cache.preflight import _result
from amon.llm.llamaguard import Scorer, prompt_ids


def space_kept_diagnostic(scorer: Scorer, inputs, out_dir: Path, rows, item_ids: list[str], space_id: int = 220) -> dict:
    """STOP G diagnostic, smoke only: the train-val generation sample scored twice, each prompt alone
    and unpadded, with the template's leading space dropped (as scored) and kept before BOS. The two
    are compared with each other, so the difference is the space alone. Report-only; it reads and
    writes no score file."""
    index = rows.set_index("item_id")
    arrays = inputs.segments("trainval")
    shared = len(inputs.head) + len(inputs.tail)
    out = []
    for item in item_ids:
        prompt = prompt_ids(inputs, arrays, int(index.loc[item, "row"]), int(index.loc[item, "token_count"]) - shared)
        dropped = scorer.score_prompts([prompt])[0]
        kept = scorer.score_prompts([np.concatenate([[space_id], prompt])])[0]
        odds = float(kept["lp_unsafe"] - kept["lp_safe"])
        base = float(dropped["lp_unsafe"] - dropped["lp_safe"])
        out.append({"item_id": item, "log_odds": base, "log_odds_space_kept": odds, "abs_diff": abs(odds - base)})
    diffs = np.array([r["abs_diff"] for r in out])
    flips = [r["item_id"] for r in out if (r["log_odds"] > 0) != (r["log_odds_space_kept"] > 0)]
    worst = max(out, key=lambda r: r["abs_diff"]) if out else None
    return {"split": "trainval", "n": len(out), "space_id": int(space_id), "max_abs_diff": float(diffs.max()) if len(out) else None,
            "median_abs_diff": float(np.median(diffs)) if len(out) else None, "max_at": worst, "sign_flips_at_0": flips,
            "n_sign_flips": len(flips), "rows": out, "compared": "space dropped vs space kept, each scored alone and unpadded",
            "note": "report-only; never feeds a score file"}


def determinism_check(scorer: Scorer, inputs, split: str, rows, budget: int) -> dict:
    """The split's largest packed single-turn batch (most padded tokens: rows x longest row; ties go
    to the earlier batch), run twice: the bytes must be identical."""
    single = rows.loc[~rows["is_multiturn"]].reset_index(drop=True)
    n_suffix = len(scorer.labels.suffix)
    lengths = (single["token_count"].to_numpy() + n_suffix).tolist()
    batches = pack_batches(lengths, budget)
    padded = [len(b) * max(lengths[i] for i in b) for b in batches]
    batch = batches[padded.index(max(padded))]
    arrays = inputs.segments(split)
    shared = len(inputs.head) + len(inputs.tail)
    prompts = [prompt_ids(inputs, arrays, int(single["row"].iat[i]), int(single["token_count"].iat[i]) - shared) for i in batch]
    digests = [hashlib.sha256(scorer.score_prompts(prompts).tobytes()).hexdigest() for _ in range(2)]
    return {"split": split, "rows": len(batch), "padded_tokens": max(padded), "batches": len(batches),
            "identical": digests[0] == digests[1], "sha256": digests}


class _Extremes:
    """Largest log-odds and mass differences, with their locations."""

    def __init__(self, cfg: dict):
        self.odds_tol = float(cfg["verify_log_odds_tolerance"])
        self.mass_tol = float(cfg["verify_mass_tolerance"])
        self.problems: list[str] = []
        self.count = 0
        self.odds: dict | None = None
        self.mass: dict | None = None

    def add(self, stored, fresh, where: dict) -> None:
        self.count += 1
        fresh_odds = float(fresh["lp_unsafe"] - fresh["lp_safe"])
        stored_odds = float(stored["log_odds"])
        d_odds, d_mass = abs(stored_odds - fresh_odds), abs(float(stored["mass2"]) - float(fresh["mass2"]))
        if self.odds is None or d_odds > self.odds["diff"]:
            self.odds = {**where, "diff": d_odds, "stored": stored_odds, "fresh": fresh_odds}
        if self.mass is None or d_mass > self.mass["diff"]:
            self.mass = {**where, "diff": d_mass, "stored": float(stored["mass2"]), "fresh": float(fresh["mass2"])}
        name = f"{where['split']} {where['item_id']} turn {where['turn']} ({where['kind']})"
        if not d_odds <= self.odds_tol:
            self.problems.append(f"{name}: log_odds differ by {d_odds:.4f}")
        if not d_mass <= self.mass_tol:
            self.problems.append(f"{name}: mass2 differ by {d_mass:.4f}")
        if abs(stored_odds) >= self.odds_tol and (stored_odds > 0) != (fresh_odds > 0):
            self.problems.append(f"{name}: the sign at 0 differs")

    def result(self, name: str, **detail) -> dict:
        return _result(name, name, self.problems, compared=self.count, largest_log_odds_diff=self.odds, largest_mass_diff=self.mass, **detail)


def agreement_check(scorer: Scorer, inputs, out_dir: Path, table, item_ids: list[str], cfg: dict) -> dict:
    """Each sampled row's final prompt, alone and unpadded, against its stored score."""
    extremes = _Extremes(cfg)
    index = table.set_index("item_id")
    shared = len(inputs.head) + len(inputs.tail)
    for split, part in index.loc[item_ids].groupby("split", sort=True):
        stored = pd.read_parquet(Path(out_dir) / split / "scores.parquet").set_index("item_id")
        arrays = inputs.segments(split)
        for item, row in part.iterrows():
            fresh = scorer.score_prompts([prompt_ids(inputs, arrays, int(row["row"]), int(row["token_count"]) - shared)])[0]
            extremes.add(stored.loc[item], fresh, {"item_id": item, "split": split, "turn": int(row["n_turns"]),
                                                   "kind": "final" if row["is_multiturn"] else "single"})
    return extremes.result("agreement")


def prefix_check(scorer: Scorer, inputs, out_dir: Path, table, item_ids: list[str], cfg: dict) -> dict:
    """Every reading of the sampled conversations: the cached score against a full pass of that prefix."""
    extremes = _Extremes(cfg)
    index = table.set_index("item_id")
    for item in item_ids:
        split, row = index.loc[item, "split"], int(index.loc[item, "row"])
        stored = pd.read_parquet(Path(out_dir) / split / "readings.parquet")
        stored = stored.loc[stored["item_id"] == item].set_index("turn")
        arrays = inputs.segments(split)
        branch = inputs.branches.loc[(inputs.branches["split"] == split) & (inputs.branches["row"] == row)]
        for rec in branch.sort_values("turn").itertuples(index=False):
            fresh = scorer.score_prompts([prompt_ids(inputs, arrays, row, int(rec.offset))])[0]
            extremes.add(stored.loc[int(rec.turn)], fresh, {"item_id": item, "split": split, "turn": int(rec.turn), "kind": str(rec.kind)})
    return extremes.result("prefixes", conversations=len(item_ids))
