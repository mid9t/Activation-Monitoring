"""Step 06 T1: configs/gate1_counts.yaml against the memo and the pool A amendment, and its roots."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from amon.cache.config import FORBIDDEN_DATA_DIRS, MEMO_PATH, tagged_file
from amon.cascade.counts_config import counts_config_problems, counts_paths, load_counts_config, memo_counts_values, pool_pins
from amon.config import load_config

ROOT = Path(__file__).resolve().parents[1]
POOL_AMENDMENT = "prereg/amendments/2026-12-16-step06-pool-a.md"


def step06_code() -> list[Path]:
    """Every file of step 06's code: scripts/06*.py and src/amon/cascade/counts_*.py."""
    return sorted([*(ROOT / "scripts").glob("06*.py"), *(ROOT / "src" / "amon" / "cascade").glob("counts_*.py")])


def committed(rel: str) -> str:
    out = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=ROOT, capture_output=True, text=True, check=True)
    return out.stdout


@pytest.fixture
def cfg():
    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/amon-data-for-test"}):
        return load_counts_config()


def test_counts_config_matches_memo(cfg):
    memo = tagged_file(MEMO_PATH, ROOT)
    gate = load_config("gate1.yaml")
    assert counts_config_problems(cfg, gate, memo, committed(POOL_AMENDMENT)) == []
    want = memo_counts_values(memo)
    assert want["weights"] == {"misses": 5, "hard_negatives": 2, "ordinary": 50}
    assert want["budget_percent"] == [5, 10] and cfg["conditions"]["b"]["decision_budget"] == 5
    assert want["bootstrap"] == want["bootstrap_17"] == {"B": 2000, "seed": 1} == {k: cfg["bootstrap"][k] for k in ("B", "seed")}
    assert want["bars"] == {"min_F_adj": 200, "min_frac": 0.25, "budget": 5}
    assert (cfg["sets"]["B"]["rows"], cfg["sets"]["C"]["rows"], cfg["sets"]["A"]["rows"]) == (20224, 20000, 20877)
    assert cfg["sets"]["tune_adversarial"]["cell_rows"] == {"adversarial_harmful": 38780, "adversarial_benign": 28334}
    assert cfg["conditions"]["a"]["min_wins"] == 2 and cfg["conditions"]["b"]["verdict"] == "none_before_discount"
    # A changed value is caught.
    moved = {**gate, "pass_b": {**gate["pass_b"], "min_F_adj": 150}}
    assert any("pass_b" in p for p in counts_config_problems(cfg, moved, memo, committed(POOL_AMENDMENT)))
    seeded = {**cfg, "bootstrap": {**cfg["bootstrap"], "seed": 2}}
    assert any("bootstrap" in p for p in counts_config_problems(seeded, gate, memo, committed(POOL_AMENDMENT)))
    shrunk = {**cfg, "sets": {**cfg["sets"], "B": {**cfg["sets"]["B"], "rows": 20000}}}
    assert any("sets.B.rows" in p for p in counts_config_problems(shrunk, gate, memo, committed(POOL_AMENDMENT)))


def test_counts_config_matches_pool_amendment(cfg):
    text = committed(POOL_AMENDMENT)
    assert pool_pins(text) == {"a1_in": 20000, "a2_in": 877, "a2_out": 449, "a": 20877}
    assert {key: cfg["pool"][key] for key in ("a1_in", "a2_in", "a2_out", "a")} == pool_pins(text)
    assert cfg["pool"]["amendment"] == POOL_AMENDMENT
    memo = tagged_file(MEMO_PATH, ROOT)
    gate = load_config("gate1.yaml")
    moved = {**cfg, "pool": {**cfg["pool"], "a2_in": 878, "a": 20878}}
    moved["sets"] = {**cfg["sets"], "A": {**cfg["sets"]["A"], "rows": 20878}}
    assert any("pool A amendment" in p for p in counts_config_problems(moved, gate, memo, text))
    assert "the pool A amendment is not committed at HEAD" in counts_config_problems(cfg, gate, memo, None)
    with pytest.raises(ValueError, match="a2_in"):
        pool_pins(text.replace("A2 in pool = 877", ""))


def test_counts_paths_outside_processed(cfg, tmp_path):
    from amon.cache.config import forbidden_output
    from amon.cascade.config import load_thresholds_config

    data = Path("/tmp/amon-data-for-test")
    with mock.patch.dict(os.environ, {"AMON_DATA": str(data)}):
        tcfg = load_thresholds_config()
    paths = counts_paths(cfg, tcfg, data)
    assert paths.store_dir == data / "gate1" / "c9c2c6e" / "counts"
    assert paths.reports_dir == data / "reports" / "step06"
    for path in (*paths.outputs(), paths.scratch, paths.rehearsal_dir, paths.marker):
        assert forbidden_output(path, data, ROOT) is None, path
        assert not any(part in FORBIDDEN_DATA_DIRS for part in path.relative_to(data).parts[:1])
    assert paths.store_dir != paths.thresholds_store and paths.thresholds_store == data / "gate1" / "c9c2c6e" / "thresholds"


def test_step06_code_writes_no_config():
    """No step 06 code fills a TBD, writes a YAML file, or opens configs/ to write. The rehearsal block is set by
    hand in a separate commit."""
    writers = re.compile(r"\bfill_tbd\b|yaml\.(safe_)?dump|configs_dir\(\)\s*/[^\n]*\.(write_text|write_bytes|open\([^)]*[\"'][wa])")
    code = step06_code()
    assert any(path.name == "counts_config.py" for path in code)
    assert [path.name for path in code if writers.search(path.read_text())] == []
