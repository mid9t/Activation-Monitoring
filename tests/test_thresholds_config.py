"""configs/thresholds.yaml and gate1.yaml against the tagged memo, and where step 05 may write."""

import pytest

from amon.cache.config import forbidden_output, tagged_file
from amon.cascade.config import load_thresholds_config, memo_config_problems, memo_thresholds, threshold_paths, whole_percent
from amon.config import load_config
from amon.probe.config import load_probe_config


def test_thresholds_config_matches_memo():
    memo = tagged_file("prereg/gate1_memo.md")
    cfg, gate = load_config("thresholds.yaml"), load_config("gate1.yaml")
    want = memo_thresholds(memo)
    assert want["weights"] == {"misses": 5, "hard_negatives": 2, "ordinary": 50}
    assert want["budget_percent"] == [5, 10] and want["decision_percent"] == 5
    assert want["pool_rows"] == 87114
    assert want["cell_rows"] == {"adversarial_harmful": 38780, "adversarial_benign": 28334, "ordinary": 20000}
    assert want["fit_order"] == ["tau_llm", "band_5", "band_10", "t_star"]
    assert want["seed"] == cfg["seed"] == 20261026 and cfg["salts"] == []
    assert memo_config_problems(cfg, gate, memo) == []
    moved = {**cfg, "pool": {**cfg["pool"], "rows": 87115}}
    assert memo_config_problems(moved, gate, memo) == ["pool.rows: the config has 87115, the memo has 87114"]
    assert memo_config_problems(cfg, {**gate, "weights": {**gate["weights"], "ordinary": 40}}, memo)
    assert sum(cfg["pool"]["cell_rows"].values()) == cfg["pool"]["rows"]
    assert sum(cfg["removed"]["tune_cell_rows"].values()) == 11708


def test_gate1_thresholds_block_matches_the_second_amendment():
    """After STOP N the block holds the six values and thresholds.json's hash. It must equal the committed second
    amendment: its pin, and the hexadecimal form of each value in its table, bit for bit. Reads git only, no data."""
    import re

    from amon.cascade.store import second_amendment
    from amon.config import repo_root

    block = load_config("gate1.yaml")["thresholds"]
    amendment = second_amendment(repo_root())
    assert amendment is not None and block["sha256"] == amendment["sha256"]
    table = dict(re.findall(r"^\| `(\w+)` \| [^|]+ \| `[^`]+` \| `([-+0-9a-fxp.]+)` \|$", amendment["text"], re.M))
    assert set(table) == {"tau_llm", "t0", "t1", "t_star", "t0_10", "t1_10"}
    for name, hexed in table.items():
        assert isinstance(block[name], float) and block[name].hex() == float.fromhex(hexed).hex(), name


def test_length_bin_edges_are_fixed():
    edges = load_config("thresholds.yaml")["length_bins"]["edges"]
    assert edges == [16, 24, 32, 48, 64, 128, 192, 256, 384, 512, 1024]


def test_whole_percent():
    assert (whole_percent(0.05), whole_percent(0.10), whole_percent(5), whole_percent(10)) == (5, 10, 5, 10)
    for bad in (0.055, 0.0, 2.5, 101, -5):
        with pytest.raises(ValueError):
            whole_percent(bad)


def test_threshold_paths_outside_processed(tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    cfg = load_thresholds_config()
    paths = threshold_paths(cfg)
    assert paths.store_dir == tmp_path / "gate1" / "c9c2c6e" / "thresholds"
    assert paths.reports_dir == tmp_path / "reports" / "step05"
    assert paths.probe_store == tmp_path / "probes" / "llama3-8b-instruct@8afb486" / "c9c2c6e"
    assert paths.guard_store == tmp_path / "llm" / "llama-guard-3-8b@7327bd9" / "c9c2c6e"
    for path in paths.outputs():
        assert forbidden_output(path, tmp_path) is None
    for root in ("processed", "raw"):
        moved = threshold_paths({**cfg, "output_root": str(tmp_path / root / "thresholds")})
        assert forbidden_output(moved.store_dir, tmp_path) is not None


def test_cache_pin_matches_probe_config(tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    cfg, probe = load_thresholds_config(), load_probe_config()
    assert cfg["probe_store"]["cache_sha256_txt"] == probe["cache_list_sha256"]
    assert cfg["probe_store"]["root"] == probe["selected"]["store"]
    assert cfg["build_commit"] == probe["build_commit"]
    assert threshold_paths(cfg).cache_dir == tmp_path / "cache" / probe["model_key"] / probe["build_commit"][:7]
