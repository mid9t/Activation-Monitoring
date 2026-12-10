"""T1: the cache config agrees with the tagged memo and writes nowhere protected."""

import pytest

from amon.cache.config import (
    cache_paths,
    forbidden_output,
    load_cache_config,
    memo_hashes,
    memo_layers,
    memo_store_dtype,
    tagged_file,
)
from amon.config import repo_root


def test_cache_layers_match_memo(tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    memo = tagged_file("prereg/gate1_memo.md")
    cfg = load_cache_config()
    assert cfg["layers"] == memo_layers(memo) == [8, 12, 16, 20, 24]
    assert cfg["dtype_store"] == memo_store_dtype(memo) == "float16"
    hashes = memo_hashes(memo)
    assert cfg["seed"] == hashes["seed"] == 20261026
    assert cfg["build_commit"] == hashes["build_commit"]
    assert len(hashes["splits"]) == 13


def test_cache_config_fixed_values(tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    cfg = load_cache_config()
    assert cfg["gpu"] == "H100!"
    assert cfg["compute_dtype"] == "bfloat16"
    assert cfg["padding"] == "right"
    assert cfg["token_budget_per_batch"] == 32768
    assert (cfg["max_tokens_single_turn"], cfg["max_tokens_multi_turn"]) == (2048, 8192)
    assert cfg["salts"] == {"verify": "cache_verify", "verify_mt": "cache_verify_mt", "smoke": "cache_smoke"}
    assert cfg["vectors"] == ["last", "mean"] and cfg["turn_readings"] is True


def test_cache_paths_outside_processed(tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    cfg = load_cache_config()
    paths = cache_paths(cfg, tmp_path)
    assert paths.cache_dir == tmp_path / "cache" / "llama3-8b-instruct@8afb486" / "c9c2c6e"
    assert paths.inputs_dir == tmp_path / "cache_inputs" / "c9c2c6e"
    for path in paths.outputs():
        assert forbidden_output(path, tmp_path) is None, path
    for bad in ("processed/cache", "raw/x", "processed_archive/builds/y"):
        assert forbidden_output(tmp_path / bad, tmp_path) is not None
    assert forbidden_output(repo_root() / "prereg" / "x.json", tmp_path) is not None


def test_symlinked_output_into_processed_is_refused(tmp_path):
    (tmp_path / "processed").mkdir()
    link = tmp_path / "cache"
    link.symlink_to(tmp_path / "processed", target_is_directory=True)
    assert forbidden_output(link / "llama", tmp_path) is not None


def test_memo_parsers_reject_missing_sections():
    with pytest.raises(ValueError):
        memo_layers("# memo\n\n## 7. Models\n\nno layers here\n")
