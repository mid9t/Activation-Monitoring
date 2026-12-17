"""Step 06 T10: verify, one planted fault for each of the sixteen checks, on a store built from the fixture."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from amon.cascade import counts_verify as verify
from amon.provenance import sha256_file
from cache_fixture import git
from gate_fixture import build_gate, counts_config, counts_paths_for, fit_store, marked_values


def write_store(ctx, root: Path) -> list[str]:
    """The computed files, then determinism.json and manifest.json as the stage writes them."""
    from amon.cascade import counts_build as cb
    from amon.cascade.counts_store import StoreWriter

    writer = StoreWriter(root, ctx.cfg["store"])
    written = cb.write(ctx.outputs, writer)
    writer.json("checks/determinism.json", {"pids": [1, 2], "equal": True, "files": written})
    writer.json("manifest.json", {
        "commits": {"code": ctx.head, "code_dirty": False, "build": "c9c2c6e", "gate1_prereg_tag": "t", "pool_amendment": "p",
                    "thresholds_amendment": "h", "rules_amendment": "r"},
        "inputs": {key: {} for key in ("ids", "items_parquet", "thresholds", "probe_store", "guard_store", "language_groups", "configs", "files")},
        "method": {"rehearsal_sha256": ctx.cfg["rehearsal"]["sha256"]}})
    return written


@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    import amon.guard
    from amon.cascade import counts_build as cb
    from amon.cascade.counts_pool import pool_problems
    from amon.cascade.inputs import open_gate
    from amon.probe.store import THREAD_VARIABLES

    patch = pytest.MonkeyPatch()
    for name in THREAD_VARIABLES:
        patch.setenv(name, "4")
    tmp = tmp_path_factory.mktemp("counts_verify")
    fx = fit_store(build_gate(tmp))
    cfg = counts_config(fx)
    patch.setattr(amon.guard, "repo_root", lambda: fx.repo)
    (fx.repo / "prereg" / "amendments" / "2026-12-18-step06.md").write_text(f"# Rules\n\n`{cfg['language_groups']['sha256']}`\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "rules amendment")
    head = git(fx.repo, "rev-parse", "HEAD").strip()
    paths = counts_paths_for(fx, cfg)
    inputs, gate, thresholds, _ = open_gate(fx.repo, cfg=fx.tcfg, probe_cfg=fx.cfg, gate=fx.gate, paths=fx.paths, language=fx.language)
    frames = {s: inputs.frame(s, cb.COLUMNS[s], cb.PURPOSE).assign(split=s) for s in (*cb.TUNE_SIDE, *cb.HELD_OUT)}
    _, pool = pool_problems(pd.concat([frames[s] for s in cb.HELD_OUT], ignore_index=True), fx.pool_pins)
    tune = cb.tune_side(frames, thresholds, cfg, gate["weights"])
    held = cb.heldout_side(frames, fx.pool_pins, thresholds, cfg, gate["weights"])
    outputs = cb.assemble(tune, held, cfg, thresholds)
    paths.rehearsal_dir.mkdir(parents=True)
    for name in verify.TUNE_FILES:
        from amon.cascade.counts_store import json_bytes

        (paths.rehearsal_dir / name).write_bytes(json_bytes(outputs["json"][name]))
    (paths.reports_dir / "rehearsal.json").write_text('{"pass": true}\n')
    cfg["rehearsal"] = {"sha256": sha256_file(paths.reports_dir / "rehearsal.json"), "commit": head}
    ctx = SimpleNamespace(fx=fx, cfg=cfg, paths=paths, gate=gate, thresholds=thresholds, head=head, outputs=outputs,
                          reads=list(inputs.reads), marks=marked_values(fx), pool=pool, patch=patch)
    ctx.good = tmp / "good"
    ctx.written = write_store(ctx, ctx.good)
    yield ctx
    patch.undo()


@pytest.fixture
def store(ctx, tmp_path):
    root = tmp_path / "store"
    shutil.copytree(ctx.good, root)
    return root


def run_record(ctx, **changes):
    return {"commit": ctx.head, "preflight_pass": True, "pool": ctx.pool, **changes}


def stop_r(ctx, **changes):
    return {"stage": "run", "commit": ctx.head, "condition_a_pass": False, "deff_below_one": False,
            "condition_a_verdicts": [{"set": "A", "llm_lower": False}], "hashes": {}, **changes}


def verify_all(ctx, root, **changes):
    files = [p for p in root.rglob("*") if p.is_file()]
    return verify.run_verify(root=root, run=changes.get("run", run_record(ctx)), paths=ctx.paths, cfg=changes.get("cfg", ctx.cfg),
                             tcfg=ctx.fx.tcfg, gate=ctx.gate, thresholds=ctx.thresholds, repo=ctx.fx.repo, reads=changes.get("reads", ctx.reads),
                             code_files=changes.get("code_files", []), files=files, marks=ctx.marks, configs={"gate1_counts.yaml": ("a", "a")},
                             stop_r=changes.get("stop_r", stop_r(ctx)), logs=changes.get("logs", ["check 1 tree: pass"]),
                             allowed_log=lambda line: line.startswith("check "))


def edit_json(root, name, change):
    path = root / name
    payload = json.loads(path.read_text())
    change(payload)
    path.write_text(json.dumps(payload))


def edit_items(root, name, change):
    path = root / "items" / f"items_{name}.parquet"
    frame = pd.read_parquet(path)
    frame = change(frame)
    frame.to_parquet(path, index=False)


def failed(result, number):
    assert result["check"] == number and result["name"] == verify.CHECKS[number - 1] and result["pass"] is False
    return result


def test_every_check_passes_on_a_good_store(ctx, store):
    summary = verify_all(ctx, store)
    assert summary["pass"] is True, [c for c in json.loads((store / "verify" / "report.json").read_text())["checks"] if not c["pass"]]
    assert [c["check"] for c in summary["checks"]] == list(range(1, 17))
    assert set(summary["checks"][0]) == {"check", "name", "pass"}              # names and pass or fail only
    assert (store / "checks" / "recount.json").is_file()


def test_check_1_inputs(ctx, store):
    failed(verify.check_inputs(run_record(ctx, preflight_pass=False), ctx.paths, ctx.fx.tcfg, ctx.cfg), 1)
    wrong = {**ctx.cfg, "language_groups": {**ctx.cfg["language_groups"], "sha256": "0" * 64}}
    failed(verify.check_inputs(run_record(ctx), ctx.paths, ctx.fx.tcfg, wrong), 1)


def test_check_2_amendments(ctx, store):
    wrong = json.loads(json.dumps(ctx.cfg))
    wrong["pool"]["a2_out"] += 1
    failed(verify.check_amendments(ctx.fx.repo, run_record(ctx), wrong, ctx.gate), 2)
    first = git(ctx.fx.repo, "rev-list", "--max-parents=0", "HEAD").strip()
    failed(verify.check_amendments(ctx.fx.repo, run_record(ctx, commit=first), ctx.cfg, ctx.gate), 2)


def test_check_3_rehearsal(ctx, store):
    failed(verify.check_rehearsal(store, run_record(ctx), {**ctx.cfg, "rehearsal": {"sha256": "TBD", "commit": "TBD"}}, ctx.paths, ctx.fx.repo), 3)
    edit_json(store, "pipeline.json", lambda p: p.update(label="changed"))
    result = failed(verify.check_rehearsal(store, run_record(ctx), ctx.cfg, ctx.paths, ctx.fx.repo), 3)
    assert result["problems"] == ["pipeline.json differs from the rehearsal's"]


def test_check_4_pool(ctx, store):
    def out_of_pool(frame):
        frame.loc[frame.index[0], "in_gate_pool"] = False
        return frame

    edit_items(store, "A", out_of_pool)
    failed(verify.check_pool(store, run_record(ctx), ctx.cfg), 4)
    failed(verify.check_pool(ctx.good, run_record(ctx, pool={**ctx.pool, "heldout_B_true": 1}), ctx.cfg), 4)


def test_check_5_sets(ctx, store):
    edit_items(store, "B", lambda frame: frame.iloc[1:])
    failed(verify.check_sets(store, ctx.cfg), 5)


def test_check_6_recount(ctx, store):
    edit_json(store, "counts_B.json", lambda p: p["budgets"]["5"].update(D=p["budgets"]["5"]["D"] + 1))
    result, _ = verify.check_recount(store, ctx.thresholds)
    assert failed(result, 6)["problems"] == ["B: the counts at 5% differ"]

    def flip(frame):
        frame.loc[frame.index[0], "outcome_5"] = "F" if frame.loc[frame.index[0], "outcome_5"] != "F" else "right"
        return frame

    edit_items(store, "C", flip)
    assert any("stored outcomes" in p for p in failed(verify.check_recount(store, ctx.thresholds)[0], 6)["problems"])


def test_check_7_a_against_b(ctx, store):
    edit_json(store, "counts_A.json", lambda p: p["budgets"]["10"].update(probe_errors_inside_band=p["budgets"]["10"]["probe_errors_inside_band"] + 1))
    failed(verify.check_a_against_b(store), 7)


def test_check_8_five_against_ten(ctx, store):
    edit_json(store, "counts_C.json", lambda p: p["budgets"]["10"].update(U=p["budgets"]["10"]["U"] + 1))
    failed(verify.check_five_against_ten(store), 8)


def test_check_9_parts_add_up(ctx, store):
    edit_json(store, "counts_A_parts.json", lambda p: p["A1"]["budgets"]["5"].update(R=p["A1"]["budgets"]["5"]["R"] + 1))
    failed(verify.check_parts(store, ctx.thresholds, ctx.cfg), 9)
    shutil.copy(ctx.good / "counts_A_parts.json", store / "counts_A_parts.json")
    table = pd.read_csv(store / "categories" / "weight50_C.csv")
    table.loc[0, "n_errors"] += 1
    table.to_csv(store / "categories" / "weight50_C.csv", index=False)
    assert failed(verify.check_parts(store, ctx.thresholds, ctx.cfg), 9)["problems"] == [
        "weight50_C.csv does not give Llama Guard's false alarms on its rows"]


def test_check_10_intervals(ctx, store):
    boot = store / "boot" / "A_templates.npy"
    np.save(boot, np.load(boot)[:-1])
    failed(verify.check_intervals(store, ctx.cfg), 10)
    shutil.copy(ctx.good / "boot" / "A_templates.npy", boot)
    edit_json(store, "counts_B.json", lambda p: p["condition_a"].update(probe_error=p["condition_a"]["probe_error"] + 1e-9))
    failed(verify.check_intervals(store, ctx.cfg), 10)


def test_check_11_deff_and_gain(ctx, store):
    edit_json(store, "counts_A.json", lambda p: p.update(gain=p["gain"] + 1.0))
    failed(verify.check_deff_and_gain(store, ctx.cfg), 11)
    shutil.copy(ctx.good / "counts_A.json", store / "counts_A.json")
    edit_json(store, "counts_A.json", lambda p: p.update(deff_below_one=not p["deff_below_one"]))
    failed(verify.check_deff_and_gain(store, ctx.cfg), 11)


def test_check_12_side_results(ctx, store):
    edit_json(store, "multiturn_A2.json", lambda p: p.update(label="decides"))
    failed(verify.check_side_results(store), 12)
    shutil.copy(ctx.good / "multiturn_A2.json", store / "multiturn_A2.json")
    edit_json(store, "condition_a.json", lambda p: p["sets"].update(A_all={}))
    failed(verify.check_side_results(store), 12)


def test_check_13_determinism(ctx, store):
    (store / "checks" / "determinism.json").write_text(json.dumps({"pids": [1, 2], "equal": False, "files": ["x"]}))
    failed(verify.check_determinism(store), 13)


def test_check_14_guard(ctx, store, tmp_path):
    failed(verify.check_guard([*ctx.reads, {"split": "heldout_C", "columns": ["item_id", "messages"], "purpose": "step06_counts"}]), 14)
    failed(verify.check_guard([{"split": "heldout_B", "columns": ["item_id", "user_id"], "purpose": "step06_counts"}]), 14)
    failed(verify.check_guard([{"split": "tune", "columns": ["item_id"], "purpose": "step05_fit"}]), 14)
    code = tmp_path / "counts_reader.py"
    code.write_text('LAYERS = "reports/step05/layers"\n')
    failed(verify.check_guard(ctx.reads, [code]), 14)
    assert verify.check_guard(ctx.reads, [Path(verify.__file__)])["pass"] is True


def test_check_15_outputs(ctx, store):
    mark = ctx.marks["user_id"][0]
    edit_items(store, "C", lambda frame: frame.assign(language=[mark] + frame["language"].tolist()[1:]))
    files = [p for p in store.rglob("*") if p.is_file()]
    result = failed(verify.check_outputs(store, ctx.cfg["store"], files, ctx.marks, ctx.paths, ctx.fx.repo, {}), 15)
    assert result["problems"] == ["items_C.parquet holds a user_id (bytes)"] or result["problems"] == ["items_C.parquet holds a user_id (decoded)"]
    assert mark not in json.dumps(result)
    shutil.copy(ctx.good / "items" / "items_C.parquet", store / "items" / "items_C.parquet")
    (store / "notes.json").write_text("{}\n")
    failed(verify.check_outputs(store, ctx.cfg["store"], files, ctx.marks, ctx.paths, ctx.fx.repo, {}), 15)
    (store / "notes.json").unlink()
    failed(verify.check_outputs(store, ctx.cfg["store"], files, ctx.marks, ctx.paths, ctx.fx.repo, {"gate1_counts.yaml": ("a", "b")}), 15)
    failed(verify.check_outputs(store, ctx.cfg["store"], files, {"user_id": [""], "group_id": []}, ctx.paths, ctx.fx.repo, {}), 15)


def test_check_16_seal_and_manifest(ctx, store):
    failed(verify.check_seal_and_manifest(store, stop_r(ctx, F=3), [], lambda line: True), 16)
    failed(verify.check_seal_and_manifest(store, stop_r(ctx), ["F = 3"], lambda line: line.startswith("check ")), 16)
    edit_json(store, "manifest.json", lambda p: p["commits"].update(code_dirty=True))
    failed(verify.check_seal_and_manifest(store, stop_r(ctx), [], lambda line: True), 16)


def test_a_failed_check_names_no_value(ctx, store):
    edit_json(store, "counts_B.json", lambda p: p["budgets"]["5"].update(F=p["budgets"]["5"]["F"] + 7))
    summary = verify_all(ctx, store)
    assert summary["pass"] is False
    failing = [c for c in summary["checks"] if not c["pass"]]
    assert failing and all(set(c) == {"check", "name", "pass"} for c in failing)
