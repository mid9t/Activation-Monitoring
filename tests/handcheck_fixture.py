"""Step 07's fixture: step 06's gate fixture after stage 05, plus a pinned counts store whose item tables carry the
strata stage 07 must reproduce (D14), the two step 07 amendments, an 11-row hand-check config and an approved
rehearsal. All ids, text and scores are invented."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from cache_fixture import git

SMALL = {"memo": {"n_F": 3, "n_U": 3, "n_decoys": 3, "min_per_shift": 1}, "supplement": {"shift": "B", "n_F": 1, "n_U": 1},
         "sheet_rows": 11, "round2": {"n_F": 1, "n_U": 1, "n_decoys": 1, "hc_first": 101, "hc_last": 103}}
SPLITS = {"A": ["heldout_A1", "heldout_A2"], "B": ["heldout_B"], "C": ["heldout_C"]}


def handcheck_config(fx) -> dict:
    from amon.cascade.handcheck_config import load_handcheck_config

    with mock.patch.dict(os.environ, {"AMON_DATA": str(fx.data)}):
        cfg = load_handcheck_config(Path(__file__).resolve().parents[1] / "configs" / "handcheck.yaml")
    cfg.update({k: (dict(v) if isinstance(v, dict) else v) for k, v in SMALL.items()})
    cfg["allowlist"] = {**cfg["allowlist"], "row_count": SMALL["sheet_rows"]}
    cfg["score"] = {**cfg["score"], "rounds": {3: {**cfg["score"]["rounds"][3], "hc_first": 201, "hc_last": 203},
                                               4: {**cfg["score"]["rounds"][4], "hc_first": 301, "hc_last": 303}}}
    return cfg


def commit(fx, name: str, text: str, message: str | None = None) -> str:
    path = fx.repo / "prereg" / "amendments" / name
    path.write_text(text)
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", message or name)
    return git(fx.repo, "rev-parse", "HEAD").strip()


def counts_store(fx, root: Path, *, passed: bool = True, change=None) -> Path:
    """A counts store with condition_a.json and items_A/B/C carrying region_5, outcome_5 and in_gate_pool as stage 06
    wrote them, pinned by a committed hash amendment. `change(shift, table)` plants a fault before the pin."""
    from amon.cascade.counts_compute import calls
    from amon.cascade.counts_pool import gate_pool
    from amon.cascade.counts_store import write_hash_list
    from gate_fixture import gate_inputs

    inputs = gate_inputs(fx)
    root.mkdir(parents=True, exist_ok=True)
    (root / "condition_a.json").write_text(json.dumps({"verdict": {"pass": passed}}) + "\n")
    (root / "items").mkdir(exist_ok=True)
    for shift, splits in SPLITS.items():
        frame = inputs.frames(splits, {s: ["label", "z", "log_odds", "in_gate_pool"] for s in splits}, "step06_counts")
        if shift == "A":
            frame = gate_pool(frame, fx.pool_pins, turns=False)
        called = calls(frame["z"], frame["log_odds"], frame["label"], fx.gate["thresholds"])
        table = pd.DataFrame({"item_id": frame["item_id"].astype(str).to_numpy(),
                              "in_gate_pool": frame["in_gate_pool"].astype(bool).to_numpy(),
                              "region_5": np.asarray(called["region_5"]).astype(str),
                              "outcome_5": np.asarray(called["outcome_5"]).astype(str)})
        if change is not None:
            table = change(shift, table)
        table.to_parquet(root / "items" / f"items_{shift}.parquet", index=False)
    digest = write_hash_list(root)
    commit(fx, "2026-12-16-step06-counts.md", f"# Amendment: the step 06 counts\n\n```text\n{digest}  counts/sha256.txt\n```\n")
    return root


def setup(fx, *, passed: bool = True, change=None, amendments: bool = True) -> SimpleNamespace:
    """After fit_store: the step 06 rules stand-in, a pinned counts store, the hand-check config, both step 07
    amendments and step 07's paths. Returns the namespace stage() takes, plus the fixture."""
    from amon.cascade.handcheck_amend import rubric_draft, rules_draft
    from amon.cascade.handcheck_config import HandcheckPaths

    if not [p for p in git(fx.repo, "ls-tree", "-r", "--name-only", "HEAD", "--", "prereg/amendments").split() if p.endswith("-step06.md")]:
        commit(fx, "2026-12-16-step06.md", "# Amendment: step 06 rules (fixture stand-in)\n")
    store = counts_store(fx, fx.data / "gate1" / "c9c2c6e" / "counts-hc", passed=passed, change=change)
    cfg = handcheck_config(fx)
    if amendments:
        commit(fx, "2026-12-18-rubric-handcheck.md", rubric_draft(cfg))
        commit(fx, "2026-12-18-step07.md", rules_draft(cfg))
    paths = HandcheckPaths(data_root=fx.data, root=fx.data / "gate1" / "c9c2c6e" / "handcheck",
                           reports_dir=fx.data / "reports" / "step07", counts_store=store)
    return SimpleNamespace(fx=fx, cfg=cfg, paths=paths)


def approve(hc) -> None:
    """What the commit after STOP U does: rehearsal.json exists, and the block names its hash and the HEAD commit."""
    from amon.provenance import sha256_file

    hc.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    report = hc.paths.reports_dir / "rehearsal.json"
    report.write_text('{"stage": "rehearse", "pass": true}\n')
    hc.cfg = {**hc.cfg, "rehearsal": {"sha256": sha256_file(report), "commit": git(hc.fx.repo, "rev-parse", "HEAD").strip()}}


def approve08(hc) -> None:
    """What the commit after STOP Y does: step 08's rehearsal.json exists, and rehearsal_step08 names its hash and the
    HEAD commit. A tie-break draw checks this block, not step 07's (step 08's D11)."""
    from amon.provenance import sha256_file

    reports = Path(hc.cfg["score"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    report = reports / "rehearsal.json"
    report.write_text('{"stage": "rehearse08", "pass": true}\n')
    hc.cfg = {**hc.cfg, "rehearsal_step08": {"sha256": sha256_file(report),
                                             "commit": git(hc.fx.repo, "rev-parse", "HEAD").strip()}}


def state(fx) -> dict:
    return {"commit": git(fx.repo, "rev-parse", "HEAD").strip(), "dirty": False}


def run(module, hc, command: str, **changes):
    """Script 07's stage on the fixture, as main calls it, with lines kept in memory."""
    from amon.cascade.handcheck_store import Sink

    fx = hc.fx
    configs = {"cfg": hc.cfg, "tcfg": fx.tcfg, "probe_cfg": fx.cfg, "gate": fx.gate, "paths": hc.paths, **changes}
    configs.setdefault("state", state(fx))
    configs.setdefault("sink", Sink(None, echo=None, row_count=int(hc.cfg["allowlist"]["row_count"])))
    return module.stage(fx.repo, command, **configs)


def patch_text(monkeypatch) -> None:
    """The gate fixture's message text is "<TEXT> <item_id>", which verify check 9 rightly refuses on a sheet. Here each
    row's text keeps the fixture's marker and drops the id, and the second process runs in this process so it reads
    the same text. The rehearsal test keeps the real subprocess."""
    import hashlib
    import json as _json

    from amon.cascade import handcheck_stage
    from amon.cascade import inputs as inputs_module

    real = inputs_module.GateInputs.frame

    def frame(self, split, columns, purpose):
        out = real(self, split, columns, purpose)
        if "messages" in out.columns:
            out = out.copy()
            out["messages"] = [_json.dumps([{"role": "user", "content": f"FIXTURE-TEXT-MUST-NOT-LEAVE row "
                                             f"{hashlib.sha256(str(i).encode()).hexdigest()[:6]} of the invented sheet"}])
                               for i in out["item_id"]]
        return out

    def twin(spec, folder):
        folder.mkdir(parents=True)
        (folder / "spec.json").write_text(_json.dumps(spec, default=str))
        handcheck_stage.twin_main(str(folder / "spec.json"), str(folder / "out"))
        return _json.loads((folder / "out" / "facts.json").read_text())

    monkeypatch.setattr(inputs_module.GateInputs, "frame", frame)
    monkeypatch.setattr(handcheck_stage, "run_twin", twin)
