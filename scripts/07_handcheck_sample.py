"""Stage 07. Write the blinded hand-check sheet and stop.

Rows come from GateInputs under the closed purpose step07_handcheck: the four held-out splits, each in .ids order,
with z and log_odds from their pinned stores. The thresholds come through load_thresholds, which must succeed
before any store is opened. Then the counts store through load_counts: without the hash amendment at HEAD, or when
condition (a) failed, no hand check is drawn (step 06, D19). Held-out A is the pool A amendment's 20,877 rows
(gate_pool on the flags, I-75).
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
POOL = ["in_gate_pool"]          # A1 and A2 only: the guard opens it nowhere else for this purpose


class HandcheckError(RuntimeError):
    """Stage 07 refuses: no pinned counts store, or condition (a) failed."""


def main(argv: list[str] | None = None) -> int:
    from amon.cascade.counts_config import counts_store_under

    argparse.ArgumentParser(description="Sample the hand check.").parse_args(argv)
    paths = require_paths()
    _, digest = stage(repo_root(), paths.data_root / "gate1" / "handcheck", int(load_config("data.yaml")["seed"]),
                      counts_store=counts_store_under(paths.data_root, repo_root()))
    print(f"hand-check key SHA-256: {digest}")
    print(
        "CHECKPOINT 2. Label sample.csv blind against prereg/rubric.md. "
        "Write labels.csv with columns hc_id, label, note. Do not open key.csv.",
    )
    return 0


def stage(repo: Path, dest: Path, seed: int, *, counts_store: Path, **configs):
    """load_thresholds first, then the counts store through load_counts and (a)'s verdict, then the pool A amendment,
    and only then the reads and the sheet. Returns (inputs, key SHA-256)."""
    from amon.cascade.config import load_thresholds_config, threshold_paths
    from amon.cascade.counts_pool import pool_amendment
    from amon.cascade.counts_store import load_counts
    from amon.cascade.store import load_thresholds

    gate = configs.get("gate") if configs.get("gate") is not None else load_config("gate1.yaml")
    paths = configs.get("paths") or threshold_paths(configs.get("cfg") or load_thresholds_config())
    load_thresholds(paths.store_dir, repo=repo, gate=gate)
    counts = load_counts(counts_store, repo=repo)
    if not counts.condition_a_pass:
        raise HandcheckError("condition (a) failed: step 06 ends at STOP R, and no hand check is drawn")
    amendment = pool_amendment(repo)
    if amendment is None:
        raise HandcheckError("the pool A amendment (<date>-step06-pool-a.md) is not committed at HEAD")
    inputs, gate, thresholds, _ = open_gate(repo, **configs)
    return inputs, run_handcheck(inputs, thresholds, gate, seed, dest, amendment["pins"])


def frames(inputs, shift: str, splits, pins: dict) -> pd.DataFrame:
    """One shift's rows; on A, the pool's rows only."""
    from amon.cascade.counts_pool import gate_pool

    if shift != "A":
        return inputs.frames(splits, COLUMNS, PURPOSE)
    pooled = gate_pool(inputs.frames(splits, [*COLUMNS, *POOL], PURPOSE), pins, turns=False)
    return pooled.drop(columns=POOL).reset_index(drop=True)


def run_handcheck(inputs, thresholds: dict, gate: dict, seed: int, dest: Path, pins: dict) -> str:
    marked = pd.concat([_mark(shift, frames(inputs, shift, splits, pins), thresholds) for shift, splits in SHIFTS.items()],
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
