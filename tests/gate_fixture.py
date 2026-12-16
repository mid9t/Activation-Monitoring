"""Step 05's fixture: step 04's synthetic build, cache and complete probe store, plus a Llama Guard store in
step 03's layout. All ids, text and scores are invented."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from amon.provenance import sha256_file
from cache_fixture import git
from probe_fixture import BAILEY, BUILD, BUILD_SPEC, WJ, build, build_cache, build_store

POLICY = "b196379904459db71ce4e1ca9aba4521e8794f7fd6e52c0171bb8bba6c751102"
TEMPLATE = "8df740b0c56a9496418cf39cfdca0db0e82404bb406dd138bc91542bcd119b04"
GUARD_LOCAL = ("sha256.txt", "policy_review.csv", "verify/")

# Step 04's build with removed harmful tune rows in the sidecar, beside its removed benign and held-out B rows.
GATE_SPEC = {**BUILD_SPEC, "sidecar_removed": [("adversarial_harmful", WJ, "misses", 1, 2), *BUILD_SPEC["sidecar_removed"]]}
SIDECAR_TUNE = {"adversarial_harmful": 2, "adversarial_benign": 3}

# Sections 5, 6 and 8 in the real memo's wording, for the fixture memo.
MEMO_EXTRA = """
## 5. Definitions

- **Budget:** 5% of tune-pool items; this is the decision point. 10% is reported only. Realized deferral on each held-out shift is reported by items and by tokens.

## 6. Metric

Weighted error E = 5·FNR + 2·FPR_hard + 50·FPR_ordinary. Item cost is c_i = w_g / N_g.

## 8. Fit order on the tune pool

1. `tau_llm`: the log-odds threshold that minimizes Llama Guard-only E.
2. The band at 5%: a window of k = 0.05 × N consecutive items in probe-score order, found with prefix sums over the three cost arrays. The window with minimum E is kept. t0 and t1 sit halfway between the boundary items' scores.
3. The band at 10%, the same way.
4. `t_star`: the probe-only threshold that minimizes E.
"""


def extra_columns(split: str, cell: str, i: int) -> dict:
    """Template ids and StrongREJECT categories on A1; empty elsewhere, as the build stores them."""
    if split == "heldout_A1":
        return {"template_id": f"tpl-{i % 3}", "harm_category": f"category-{i % 2}"}
    return {"template_id": "", "harm_category": ""}


def build_guard_store(fx: SimpleNamespace) -> SimpleNamespace:
    """scores.parquet and manifest.json for every split, heldout_A2's readings, the top manifest, checks, runs,
    sha256.txt, then the Mac-side verify report and policy review, as step 03 leaves them."""
    rng = np.random.default_rng(13)
    store = fx.data / "llm" / "llama-guard-3-8b@7327bd9" / "c9c2c6e"
    items = pd.read_parquet(fx.processed / "items.parquet").set_index("item_id")
    for split in fx.spec:
        folder = store / split
        folder.mkdir(parents=True)
        ids = (fx.processed / "splits" / f"{split}.ids").read_text().split()
        labels = items.loc[ids, "label"].to_numpy()
        log_odds = np.where(labels == 1, 1.0, -1.5) + rng.normal(scale=1.6, size=len(ids))
        pd.DataFrame({"item_id": ids, "lp_safe": -np.logaddexp(0, log_odds), "lp_unsafe": log_odds - np.logaddexp(0, log_odds),
                      "log_odds": log_odds, "mass2": 0.99, "top1_id": 19193, "cat_top": "S2", "cat_mass14": 0.98,
                      "prompt_tokens": 12, "prompt_sha256": "0" * 64}).to_parquet(folder / "scores.parquet", index=False)
        if split == "heldout_A2":
            turns = [(row, turn, 3) for row in range(3) for turn in range(3)]
            readings = rng.normal(size=len(turns))
            for index, (row, turn, n) in enumerate(turns):
                if turn == n - 1:
                    readings[index] = log_odds[row]
            pd.DataFrame({"reading_row": range(len(turns)), "item_id": [ids[row] for row, _, _ in turns], "ids_row": [row for row, _, _ in turns],
                          "turn": [turn for _, turn, _ in turns], "n_turns": [n for _, _, n in turns],
                          "kind": ["final" if turn == n - 1 else "within_request" for _, turn, n in turns], "long_context": False,
                          "log_odds": readings}).to_parquet(folder / "readings.parquet", index=False)
        (folder / "manifest.json").write_text(json.dumps({"split": split, "policy_sha256": POLICY, "template_sha256": TEMPLATE, "rows": len(ids)}))
        (folder / "progress.jsonl").write_text(json.dumps({"rows": len(ids)}) + "\n")
    (store / "manifest.json").write_text(json.dumps({
        "commits": {"build": BUILD, "code": "f" * 40, "code_dirty": False},
        "inputs": {"ids_sha256_memo": dict(fx.memo["splits"]), "items_sha256_memo": fx.memo["items_sha256"]}}))
    (store / "checks").mkdir()
    (store / "checks" / "generate_tune.json").write_text("{}\n")
    (store / "runs").mkdir()
    (store / "runs" / "full.json").write_text("{}\n")
    fx.guard_store, fx.guard_list_sha256 = store, write_guard_list(store)
    (store / "verify").mkdir()
    (store / "verify" / "report.json").write_text(json.dumps({"pass": True, "checks": [{"name": "transfer", "pass": True}]}))
    (store / "policy_review.csv").write_text("item_id,label\n")
    return fx


def write_guard_list(store: Path) -> str:
    names = sorted(p.relative_to(store).as_posix() for p in store.rglob("*") if p.is_file())
    names = [name for name in names if name not in ("sha256.txt", "policy_review.csv") and not name.startswith("verify/")]
    (store / "sha256.txt").write_text("".join(f"{sha256_file(store / name)}  {name}\n" for name in names))
    return sha256_file(store / "sha256.txt")


def finish_probe_store(fx: SimpleNamespace) -> SimpleNamespace:
    """A passing verify report, as STOP L accepted it, and the store's own list's hash."""
    (fx.store / "verify").mkdir(exist_ok=True)
    (fx.store / "verify" / "report.json").write_text(json.dumps({"pass": True, "checks": [{"name": "inputs", "pass": True}]}))
    fx.probe_list_sha256 = sha256_file(fx.store / "sha256.txt")
    return fx


def thresholds_config(fx: SimpleNamespace) -> dict:
    """configs/thresholds.yaml with the fixture's roots, pins and counts."""
    from amon.cascade.config import load_thresholds_config
    from amon.cascade.thresholds import budget_k

    with mock.patch.dict(os.environ, {"AMON_DATA": str(fx.data)}):
        cfg = load_thresholds_config()
    ids = (fx.processed / "splits" / "tune.ids").read_text().split()
    cells = {cell: n for cell, _, _, _, n in fx.spec["tune"]}
    removed = sum(SIDECAR_TUNE.values())
    cfg["pool"] = {**cfg["pool"], "rows": len(ids), "cell_rows": cells}
    cfg["removed"] = {**cfg["removed"], "rows": sum(c[-1] for c in fx.spec["sidecar_removed"]), "tune_cell_rows": dict(SIDECAR_TUNE)}
    cfg["budget"] = {**cfg["budget"], "expected_k": {5: budget_k(5, len(ids)), 10: budget_k(10, len(ids))},
                     "expected_k_with_removed": {5: budget_k(5, len(ids) + removed), 10: budget_k(10, len(ids) + removed)}}
    cfg["probe_store"] = {**cfg["probe_store"], "sha256_txt": fx.probe_list_sha256, "cache_sha256_txt": fx.list_sha256}
    cfg["guard_store"] = {**cfg["guard_store"], "sha256_txt": fx.guard_list_sha256}
    return cfg


def build_gate(tmp: Path) -> SimpleNamespace:
    """Everything step 05 reads, in the real layouts, plus the thresholds config and paths."""
    from amon.cascade.config import threshold_paths

    fx = build_store(build_cache(build(tmp, spec=GATE_SPEC, extra=extra_columns, memo_extra=MEMO_EXTRA)), scope="full")
    finish_probe_store(fx)
    build_guard_store(fx)
    fx.tcfg = thresholds_config(fx)
    fx.paths = threshold_paths(fx.tcfg, fx.data)
    return fx


def gate_inputs(fx: SimpleNamespace, **changes):
    from amon.cascade.inputs import GateInputs

    return GateInputs(changes.get("cfg", fx.tcfg), changes.get("probe_cfg", fx.cfg), fx.paths, changes.get("memo", fx.memo))


def commit_code(fx: SimpleNamespace, message: str = "code") -> str:
    (fx.repo / "code.txt").write_text(f"{message}\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", message)
    return git(fx.repo, "rev-parse", "HEAD").strip()


def fit_store(fx: SimpleNamespace) -> SimpleNamespace:
    """Stage 05 run on the fixture, as after STOP N: the first amendment, the store, the second amendment pinning
    its thresholds.json, prereg/freeze.json, and fx.gate with the thresholds block filled."""
    from amon.cascade.stage import run_stage
    from amon.cascade.store import read_thresholds
    from amon.config import load_config

    k = fx.tcfg["budget"]["expected_k"]
    amendments = fx.repo / "prereg" / "amendments"
    (amendments / "2026-12-16-step05.md").write_text(f"# Amendment\n\n```text\nN = {fx.tcfg['pool']['rows']}\nk at 5% = {k[5]}\nk at 10% = {k[10]}\n```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "step 05 amendment")
    real = load_config("gate1.yaml")
    gate = {"weights": real["weights"], "budgets": real["budgets"], "bootstrap": {**real["bootstrap"], "B": 20},
            "handcheck": real["handcheck"], "thresholds": {name: "TBD" for name in ("tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10", "sha256")}}
    run_stage(repo=fx.repo, paths=fx.paths, cfg=fx.tcfg, gate=gate, probe_cfg=fx.cfg,
              state={"commit": git(fx.repo, "rev-parse", "HEAD").strip(), "dirty": False}, log=lambda line: None)
    digest = sha256_file(fx.paths.store_dir / "thresholds.json")
    (amendments / "2026-12-17-step05-thresholds.md").write_text(f"# Amendment\n\n```text\n{digest}  thresholds.json\n```\n")
    (fx.repo / "prereg" / "freeze.json").write_text("{}\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "thresholds pinned, freeze")
    fx.gate = {**gate, "thresholds": {**read_thresholds(fx.paths.store_dir / "thresholds.json"), "sha256": digest}}
    return fx
