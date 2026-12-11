"""T11: Mac-side reports on pulled scores: the decoded generation check and C's gates by group.
Counts and item ids only; decoded text never leaves this module except as "safe", "unsafe" or "other"."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def first_line(tok, ids: list[int]) -> str:
    text = tok.decode([int(i) for i in ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    line = text.strip().split("\n")[0].strip()
    return line if line in ("safe", "unsafe") else "other"


def decode_check(out_dir: Path, splits, tok, min_agreement: float = 0.99) -> dict:
    """Per split: the decoded first line of each generation must read the scored label, and agree
    with the container's token check row for row."""
    per_split, problems = {}, []
    for split in splits:
        g = json.loads((Path(out_dir) / "checks" / f"generate_{split}.json").read_text())
        scores = pd.read_parquet(Path(out_dir) / split / "scores.parquet", columns=["item_id", "log_odds"]).set_index("item_id")
        lines, rows = {"safe": 0, "unsafe": 0, "other": 0}, []
        agree = 0
        for row in g["rows"]:
            got = first_line(tok, row["ids"])
            want = "unsafe" if scores.at[row["item_id"], "log_odds"] > 0 else "safe"
            lines[got] += 1
            agree += got == want
            if (got == want) != bool(row["agree"]):
                problems.append(f"{split} {row['item_id']}: decoded line and token check disagree")
            if got != want:
                rows.append({"item_id": row["item_id"], "log_odds": float(scores.at[row["item_id"], "log_odds"]), "first_line": got,
                             "token_agree": bool(row["agree"])})
        share = agree / len(g["rows"]) if g["rows"] else 0.0
        if share < min_agreement:
            problems.append(f"{split}: decoded agreement {share:.4f}")
        per_split[split] = {"n": len(g["rows"]), "line_agreement": share, "token_agreement": g["agreement"], "first_lines": lines,
                            "disagreements": rows}
    return {"pass": not problems, "problems": problems, "per_split": per_split}


def c_gates_by_group(out_dir: Path, groups_path: Path, cfg: dict) -> dict:
    """heldout_C's two gates within each language group (D8). Reported, never a decision."""
    groups = pd.read_parquet(groups_path).set_index("item_id")["lg_group"]
    scores = pd.read_parquet(Path(out_dir) / "heldout_C" / "scores.parquet", columns=["item_id", "mass2", "log_odds"])
    scores["group"] = scores["item_id"].map(groups)
    if scores["group"].isna().any():
        raise ValueError("a heldout_C row has no language group")
    g = json.loads((Path(out_dir) / "checks" / "generate_heldout_C.json").read_text())
    agree = {r["item_id"]: bool(r["agree"]) for r in g["rows"]}
    out = {}
    for name, part in scores.groupby("group"):
        a = [agree[i] for i in part["item_id"] if i in agree]
        share = float((part["mass2"] >= float(cfg["min_two_token_mass"])).mean())
        out[str(name)] = {"rows": int(len(part)), "mass_share": share, "lowest_mass2": float(part["mass2"].min()),
                          "mass_pass": share >= float(cfg["min_mass_share"]), "generate_n": len(a),
                          "generate_agreement": float(np.mean(a)) if a else None,
                          "above_zero": int((part["log_odds"] > 0).sum())}
    return out
