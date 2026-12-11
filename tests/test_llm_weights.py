"""Step 03 T2: the weight helpers take (repo, revision); step 02's list for the monitored model is unchanged."""

import json

import pytest

from amon.cache import modal_app as step02
from amon.cache.preflight import PreflightError
from amon.llm import modal_app as step03
from amon.llm.config import load_llm_config
from amon.provenance import sha256_file

SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _fill(snap):
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "generation_config.json").write_text("{}")
    (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": dict(zip("ab", SHARDS))}))
    for name in SHARDS:
        (snap / name).write_bytes(name.encode() * 10)
    return snap


def test_weight_list_unchanged_for_monitored_model(tmp_path):
    revision = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
    snap = _fill(tmp_path / "models--meta-llama--Meta-Llama-3-8B-Instruct" / "snapshots" / revision)
    assert step02.snapshot_dir(tmp_path) == snap
    written = step02.write_weights_list(tmp_path, "meta-llama/Meta-Llama-3-8B-Instruct", revision)
    listed = tmp_path / "amon" / f"weights_sha256_{revision}.txt"
    assert written["list"] == str(listed)
    # step 02's format: `<sha256>  <name>` lines, sorted by name, newline-terminated
    want = "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted(snap.iterdir()))
    assert listed.read_text() == want
    assert step02.write_weights_list(tmp_path) == written
    assert step02.verify_weights(tmp_path)["revision"] == revision


def test_verify_weights_fails_on_changed_byte(tmp_path):
    repo, revision = step03.GUARD_REPO, step03.GUARD_REVISION
    snap = _fill(step02.snapshot_dir(tmp_path, repo, revision))
    written = step02.write_weights_list(tmp_path, repo, revision)
    assert written["list"].endswith(f"weights_sha256_{revision}.txt")
    assert step02.verify_weights(tmp_path, repo, revision)["list_sha256"] == written["list_sha256"]
    with pytest.raises(PreflightError, match="no snapshot"):  # the two models never answer for each other
        step02.verify_weights(tmp_path)
    data = bytearray((snap / SHARDS[1]).read_bytes())
    data[3] ^= 1
    (snap / SHARDS[1]).write_bytes(bytes(data))
    with pytest.raises(PreflightError, match="hash mismatch"):
        step02.verify_weights(tmp_path, repo, revision)


def test_download_uses_pinned_revision(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    guard = load_llm_config()["guard"]
    assert (step03.GUARD_REPO, step03.GUARD_REVISION) == (guard["repo"], guard["revision"])
    seen = {}

    def fake(repo, **kwargs):
        seen.update(kwargs, repo=repo)
        return str(_fill(step02.snapshot_dir(tmp_path, repo, kwargs["revision"])))

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    listed = step03.download_guard(tmp_path)
    assert seen["repo"] == "meta-llama/Llama-Guard-3-8B"
    assert seen["revision"] == "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
    assert seen["allow_patterns"] == step02.WEIGHT_PATTERNS and seen["cache_dir"] == str(tmp_path)
    assert not any("token" in pattern for pattern in seen["allow_patterns"])
    assert listed["files"] == 5
