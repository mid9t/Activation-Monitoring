"""Smoke routing and the Volume sync check."""

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from amon.provenance import sha256_file
from amon.splits import ROLES, limit_items, parse_roles, resolve_out_root


def _load(name: str):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", "_under_test"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_roles_and_limit_routing():
    root = Path("/data")
    assert resolve_out_root(root, root, limit=500) == root / "smoke"
    assert resolve_out_root(root, root / "smoke" / "abc", limit=500) == root / "smoke" / "abc"
    assert parse_roles("tune,heldout_B", allowed=ROLES, default=ROLES) == ["tune", "heldout_B"]
    with pytest.raises(SystemExit, match="unknown role"):
        parse_roles("nope", allowed=ROLES, default=ROLES)
    frame = pd.DataFrame({"item_id": list(range(10)), "label": [0, 1] * 5})
    chosen = limit_items(frame, 4, seed=0)
    assert len(chosen) == 4
    assert set(chosen["label"]) == {0, 1}
    assert list(chosen["item_id"]) == sorted(chosen["item_id"])


def test_verify_sync_fails_when_one_byte_changes(tmp_path):
    script = _load("verify_sync.py")
    root = tmp_path / "data"
    relative = "cache/role/last_L08.npy"
    path = root / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"abc")
    manifest_dir = root / "manifests"
    manifest_dir.mkdir()
    payload = {
        "smoke": False,
        "outputs": {relative: {"sha256": sha256_file(path), "bytes": 3}},
    }
    (manifest_dir / "02_cache_train.json").write_text(json.dumps(payload))
    assert script.verify_outputs(manifest_dir, root) == []
    path.write_bytes(b"abd")
    problems = script.verify_outputs(manifest_dir, root)
    assert len(problems) == 1
    assert "hash mismatch" in problems[0]
    payload["smoke"] = True
    path.write_bytes(b"abc")
    payload["outputs"][relative]["sha256"] = sha256_file(path)
    (manifest_dir / "02_cache_train.json").write_text(json.dumps(payload))
    assert any("smoke" in problem for problem in script.verify_outputs(manifest_dir, root))


def test_pass2_requires_the_committed_policy(tmp_path, monkeypatch):
    from amon.llm import Policy, prompt_hash

    script = _load("03_score_llamaguard.py")
    monkeypatch.setenv("AMON_MANIFESTS_DIR", str(tmp_path))
    paths = type("Paths", (), {"data_root": tmp_path, "out_root": tmp_path})()
    with pytest.raises(SystemExit, match="policy_decided"):
        script._require_policy_decision(paths, "sha", {"policy_decided": False}, Policy())
    (tmp_path / "03_llm_trainval.json").write_text(json.dumps({"policy_sha256": "different"}))
    with pytest.raises(SystemExit, match="policy_sha256"):
        script._require_policy_decision(paths, "sha", {"policy_decided": True}, Policy())
    (tmp_path / "03_llm_trainval.json").write_text(
        json.dumps({"policy_sha256": prompt_hash(Policy().identity())})
    )
    script._require_policy_decision(paths, "sha", {"policy_decided": True}, Policy())
