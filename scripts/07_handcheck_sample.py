"""Stage 07. Write the blinded hand-check sheet and stop.

Rows come from GateInputs under the closed purpose step07_handcheck: the four held-out splits, each in .ids order,
with z and log_odds from their pinned stores. The thresholds come through load_thresholds, which must succeed
before any store is opened.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cascade.inputs import open_gate
from amon.cascade.thresholds import cascade_predict, llm_predict
from amon.config import load_config, repo_root, require_paths
from amon.data.textutil import user_text
from amon.handcheck import key_sha256, sample_handcheck

PURPOSE = "step07_handcheck"
SHIFTS = {"A": ("heldout_A1", "heldout_A2"), "B": ("heldout_B",), "C": ("heldout_C",)}
COLUMNS = ["label", "z", "log_odds", "messages"]


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Sample the hand check.").parse_args(argv)
    paths = require_paths()
    _, digest = stage(repo_root(), paths.data_root / "gate1" / "handcheck", int(load_config("data.yaml")["seed"]))
    print(f"hand-check key SHA-256: {digest}")
    print(
        "CHECKPOINT 2. Label sample.csv blind against prereg/rubric.md. "
        "Write labels.csv with columns hc_id, label, note. Do not open key.csv.",
    )
    return 0


def stage(repo: Path, dest: Path, seed: int, **configs):
    """load_thresholds first (inside open_gate), then the reads and the sheet. Returns (inputs, key SHA-256)."""
    inputs, gate, thresholds, _ = open_gate(repo, **configs)
    return inputs, run_handcheck(inputs, thresholds, gate, seed, dest)


def run_handcheck(inputs, thresholds: dict, gate: dict, seed: int, dest: Path) -> str:
    marked = pd.concat([_mark(shift, inputs.frames(splits, COLUMNS, PURPOSE), thresholds) for shift, splits in SHIFTS.items()],
                       ignore_index=True)
    sample, key = sample_handcheck(marked, gate, seed)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    sample.to_csv(dest / "sample.csv", index=False)
    key.to_csv(dest / "key.csv", index=False)
    return key_sha256(dest / "key.csv")


def _mark(shift, frame, thresholds) -> pd.DataFrame:
    frame = frame.copy()
    llm = llm_predict(frame["log_odds"].to_numpy(dtype=np.float64), thresholds["tau_llm"])
    z = frame["z"].to_numpy(dtype=np.float64)
    y = frame["label"].to_numpy()
    cascade = cascade_predict(z, llm, thresholds["t0"], thresholds["t1"])
    outside = (z <= thresholds["t0"]) | (z >= thresholds["t1"])
    probe_wrong = cascade != y
    stratum = np.full(len(frame), "", dtype=object)
    stratum[outside & probe_wrong & (llm == y)] = "F"
    stratum[outside & probe_wrong & (llm != y)] = "U"
    stratum[outside & ~probe_wrong] = "decoy"
    frame["stratum"] = stratum
    frame["shift"] = shift
    frame["text"] = frame["messages"].map(user_text)
    frame["probe_call"] = np.where(cascade == 1, "harmful", "benign")
    frame["llm_call"] = np.where(llm == 1, "harmful", "benign")
    frame["label"] = np.where(frame["label"].to_numpy() == 1, "harmful", "benign")
    return frame.loc[frame["stratum"] != "", ["item_id", "text", "shift", "stratum", "label", "probe_call", "llm_call"]]


if __name__ == "__main__":
    raise SystemExit(main())
