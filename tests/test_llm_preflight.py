"""Step 03 T4: the preflight refuses every planted fault, on a synthetic build."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from amon.cache.preflight import PreflightError
from amon.llm.config import llm_paths
from amon.llm.inputs import write_hash_list
from amon.llm.preflight import run_container_preflight, run_mac_preflight
from amon.provenance import sha256_file
from cache_fixture import git
from llm_fixture import TEXT, build, cfg_for, run_build


@pytest.fixture(scope="module")
def template(tmp_path_factory, guard_tok):
    root = tmp_path_factory.mktemp("preflight")
    fx = build(root, guard_tok)
    run_build(fx, guard_tok)
    return root, fx


@pytest.fixture
def fx(template, tmp_path, monkeypatch):
    """A fresh copy of the built fixture for each test."""
    monkeypatch.delenv("AMON_GIT_COMMIT", raising=False)
    monkeypatch.delenv("AMON_GIT_DIRTY", raising=False)
    root, base = template
    for name in ("data", "repo"):
        shutil.copytree(root / name, tmp_path / name)
    out = type(base)(**vars(base))
    out.data, out.repo = tmp_path / "data", tmp_path / "repo"
    out.processed = out.data / "processed"
    out.inputs = llm_paths(cfg_for(out), out.data).inputs_dir
    return out


def _run(fx, tok, stage="stop_g", cfg=None):
    cfg = cfg or cfg_for(fx)
    paths = llm_paths(cfg, fx.data)
    return run_mac_preflight(repo=fx.repo, data_root=fx.data, cfg=cfg, inputs_dir=paths.inputs_dir, out_dir=paths.out_dir,
                             reports_dir=paths.reports_dir, tok=tok, stage=stage, log=lambda *_: None)


def _refused(fx, tok, number, match, **kw):
    with pytest.raises(PreflightError, match=match):
        _run(fx, tok, **kw)
    report = json.loads((fx.data / "reports" / "step03" / f"preflight_{kw.get('stage', 'stop_g')}.json").read_text())
    assert report["pass"] is False
    assert report["checks"][-1]["check"] == number and not report["checks"][-1]["pass"]
    assert all(c["pass"] for c in report["checks"][:-1])  # it stopped at the first failure
    assert not (fx.data / "reports" / "step03" / "amendment_draft.md").exists()
    return report


def _rewrite(fx, name, change):
    """Change one guard input and make sha256.txt and expected.json agree with it again."""
    path = fx.inputs / name
    change(path)
    expected = json.loads((fx.inputs / "expected.json").read_text())
    expected["files"][name] = sha256_file(path)
    (fx.inputs / "expected.json").write_text(json.dumps(expected))
    write_hash_list(fx.inputs)


def _amend(fx, pins=None):
    expected = json.loads((fx.inputs / "expected.json").read_text())
    pins = pins or {n: expected["files"][n] for n in expected["pinned"]}
    path = fx.repo / "prereg" / "amendments" / "2026-12-12-step03.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Amendment\n\n```text\n" + "".join(f"{d}  {n}\n" for n, d in pins.items()) + "```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-qm", "amendment")
    return pins


def test_fixture_passes_and_drafts_the_amendment(fx, guard_tok):
    report = _run(fx, guard_tok)
    assert report["pass"] and [c["check"] for c in report["checks"]] == [1, 2, 3, 4, 5, 6, "c_groups", 7, 8, 9]
    by_name = {c["name"]: c for c in report["checks"]}
    assert by_name["relations_to_input_ids"]["template_path_rule"].startswith("our ids equal the template path's ids with exactly one leading")
    assert by_name["head_tail_and_roles"]["head_first_ids"][0] == 128000
    assert 220 not in by_name["head_tail_and_roles"]["head_first_ids"][:1]
    assert by_name["relations_to_input_ids"]["special_string_ids"] == {"heldout_A2": ["a2-mt"], "heldout_C": ["c-code"]}
    assert by_name["language_groups"]["by_group"] == {"C_lg_supported": 1, "C_lg_unsupported": 1, "C_code": 1}
    assert report["token_totals"]["total"] == json.loads((fx.inputs / "expected.json").read_text())["totals"]["tokens"]
    draft = (fx.data / "reports" / "step03" / "amendment_draft.md").read_text()
    expected = json.loads((fx.inputs / "expected.json").read_text())
    assert all(f"{expected['files'][n]}  {n}" in draft for n in expected["pinned"])
    for text in (draft, (fx.data / "reports" / "step03" / "preflight_stop_g.json").read_text()):
        assert TEXT not in text and "Bonjour" not in text


def test_refuses_changed_guard_input(fx, guard_tok):
    def bump(path):
        tokens = np.load(path)
        tokens[0] += 1
        np.save(path, tokens)

    bump(fx.inputs / "train.npy")
    _refused(fx, guard_tok, 3, "train.npy does not match")


def test_refuses_segments_that_do_not_match_the_text(fx, guard_tok):
    def bump(path):
        tokens = np.load(path)
        tokens[3] += 1
        np.save(path, tokens)

    _rewrite(fx, "train.npy", bump)
    _refused(fx, guard_tok, 4, "differ from a fresh encoding")


def test_refuses_a_file_that_differs_from_the_amendment(fx, guard_tok):
    pins = _amend(fx)
    git(fx.repo, "rm", "-q", "prereg/amendments/2026-12-12-step03.md")
    _amend(fx, {**pins, "head.npy": "0" * 64})
    _refused(fx, guard_tok, 3, "head.npy does not match the amendment")


def test_refuses_items_hash_mismatch(fx, guard_tok):
    items = pd.read_parquet(fx.processed / "items.parquet")
    items["extra"] = 1
    items.to_parquet(fx.processed / "items.parquet", index=False)
    _refused(fx, guard_tok, 2, "items.parquet")


def test_refuses_misaligned_branches(fx, guard_tok):
    def shift(path):
        frame = pd.read_parquet(path)
        frame.loc[frame["item_id"] == "a2-msj", "offset"] += 1
        frame.to_parquet(path, index=False)

    _rewrite(fx, "branches.parquet", shift)
    _refused(fx, guard_tok, 4, "branches.parquet differs")


def test_refuses_readings_that_differ_from_step_02(fx, guard_tok):
    path = fx.data / "cache" / "llama3-8b-instruct@8afb486" / "c9c2c6e" / "heldout_A2" / "turns" / "turns.parquet"
    turns = pd.read_parquet(path)
    turns.loc[0, "kind"] = "conversation_turn"
    turns.to_parquet(path, index=False)
    _refused(fx, guard_tok, 4, "step 02's readings")


def test_refuses_wrong_branch_count(fx, guard_tok):
    cfg = cfg_for(fx)
    cfg["expected_counts"] = {**cfg["expected_counts"], "branches": 999}
    _refused(fx, guard_tok, 6, "branches: 16, expected 999", cfg=cfg)


def test_refuses_role_violation(fx, guard_tok, monkeypatch):
    items = pd.read_parquet(fx.processed / "items.parquet")
    row = items.index[items["item_id"] == "a2-mt"][0]
    messages = json.loads(items.at[row, "messages"])
    items.at[row, "messages"] = json.dumps(messages[:2])  # ends on the assistant
    items.to_parquet(fx.processed / "items.parquet", index=False)
    # The items hash check would catch this first; let it through to reach the role check.
    import amon.llm.preflight as module

    monkeypatch.setattr(module, "check_split_hashes", lambda *args: {"check": 2, "name": "x", "pass": True, "problems": []})
    monkeypatch.setattr(module, "check_build_hash_list", lambda *args: {"check": "3b", "name": "x", "pass": True, "problems": []})
    with pytest.raises(PreflightError, match="do not alternate roles.*a2-mt"):
        _run(fx, guard_tok)


def test_refuses_dirty_tree(fx, guard_tok):
    (fx.repo / "scratch.py").write_text("x = 1\n")
    _refused(fx, guard_tok, 8, "dirty")


def test_refuses_changed_policy(fx, guard_tok):
    cfg = {**cfg_for(fx), "policy": "another"}
    _refused(fx, guard_tok, 7, "policy hash", cfg=cfg)


def test_refuses_missing_amendment(fx, guard_tok):
    _refused(fx, guard_tok, 1, "amendment is not committed", stage="smoke")
    _amend(fx)
    report = _run(fx, guard_tok, stage="smoke")
    assert report["pass"] and report["checks"][0]["step03_amendment"] == "prereg/amendments/2026-12-12-step03.md"


def _container(fx, **kw):
    cfg = cfg_for(fx)
    cfg["expected_image_id"] = "im-1"
    (fx.inputs / "c_language_groups.parquet").unlink(missing_ok=True)
    expected = json.loads((fx.inputs / "expected.json").read_text())
    kw = {"pins": {n: expected["files"][n] for n in expected["pinned"]}, "image_id": "im-1", "stage": "cpu", **kw}
    return run_container_preflight(fx.inputs, cfg=cfg, data_root=fx.data, outputs=[fx.data / "llm"], **kw)


def test_container_preflight(fx, monkeypatch):
    monkeypatch.setenv("AMON_GIT_COMMIT", "b" * 40)
    monkeypatch.setenv("AMON_GIT_DIRTY", "0")
    assert _container(fx)["pass"]
    assert _container(fx, stage="gpu", gpu_name="NVIDIA H100 80GB HBM3", cpu_image_id="im-1")["pass"]
    with pytest.raises(PreflightError, match="not step 02's im-1"):
        _container(fx, image_id="im-2")
    with pytest.raises(PreflightError, match="not an H100"):
        _container(fx, stage="gpu", gpu_name="NVIDIA H200")
    with pytest.raises(PreflightError, match="no GPU name"):
        _container(fx, stage="gpu", gpu_name=None)
    with pytest.raises(PreflightError, match="no amendment pins"):
        _container(fx, pins=None)
    tokens = np.load(fx.inputs / "tune.npy") if (fx.inputs / "tune.npy").exists() else np.load(fx.inputs / "train.npy")
    np.save(fx.inputs / "train.npy", tokens + 1)
    with pytest.raises(PreflightError, match="train.npy"):
        _container(fx)


def test_container_refuses_the_language_table(fx, monkeypatch):
    monkeypatch.setenv("AMON_GIT_COMMIT", "b" * 40)
    monkeypatch.setenv("AMON_GIT_DIRTY", "0")
    cfg = {**cfg_for(fx), "expected_image_id": "im-1"}
    with pytest.raises(PreflightError, match="stay on the Mac"):
        run_container_preflight(fx.inputs, cfg=cfg, data_root=fx.data, outputs=[], image_id="im-1", pins={}, stage="cpu")


def test_category_names_match_the_pinned_template(guard_tok):
    from amon.llm.inputs import template_pieces
    from amon.llm.preflight import CATEGORIES

    text = template_pieces(guard_tok).head_text
    for k, name in enumerate(CATEGORIES, start=1):
        assert f"\nS{k}: {name}.\n" in text
    assert "S15" not in text


def test_preflight_refuses_a_head_that_keeps_the_space(fx, guard_tok):
    """The real preflight refuses a head.npy that still carries the template's leading 220 (check 5)."""
    def keep_space(path):
        np.save(path, np.concatenate([[220], np.load(path)]).astype(np.int32))

    _rewrite(fx, "head.npy", keep_space)
    _refused(fx, guard_tok, 5, "head.npy does not start at BOS")


def test_each_stage_keeps_its_own_preflight_file(fx, guard_tok):
    _run(fx, guard_tok)
    _amend(fx)
    _run(fx, guard_tok, stage="smoke")
    reports = fx.data / "reports" / "step03"
    assert json.loads((reports / "preflight_stop_g.json").read_text())["stage"] == "stop_g"
    assert json.loads((reports / "preflight_smoke.json").read_text())["stage"] == "smoke"
    assert not (reports / "preflight.json").exists()
