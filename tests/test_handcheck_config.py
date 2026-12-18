"""Step 07 T1: configs/handcheck.yaml against the memo and the rules amendment, and its roots."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from amon.cache.config import MEMO_PATH, tagged_file
from amon.cascade.handcheck_config import (handcheck_config_problems, handcheck_paths, load_handcheck_config,
                                           memo_handcheck_values, parse_rules, path_problems, rules_block, rules_problems)
from amon.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def step07_code() -> list[Path]:
    """Every file of step 07's code: scripts/07*.py and src/amon/cascade/handcheck_*.py."""
    return sorted([*(ROOT / "scripts").glob("07*.py"), *(ROOT / "src" / "amon" / "cascade").glob("handcheck_*.py")])


@pytest.fixture
def cfg():
    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/amon-data-for-test"}):
        return load_handcheck_config()


def test_handcheck_config_matches_memo(cfg):
    memo = tagged_file(MEMO_PATH, ROOT)
    gate = load_config("gate1.yaml")
    assert handcheck_config_problems(cfg, gate, memo) == []
    want = memo_handcheck_values(memo)
    assert (want["n_F"], want["n_U"], want["n_decoys"], want["min_per_shift"]) == (30, 20, 15, 3)
    assert want["seed"] == cfg["seed"] == 20261026
    assert want["round2_errors"] == 50 and want["kill_over"] == 15
    moved = {**cfg, "memo": {**cfg["memo"], "min_per_shift": 2}}
    assert any("min_per_shift" in p for p in handcheck_config_problems(moved, gate, memo))
    seeded = {**cfg, "seed": 1}
    assert any("seed" in p for p in handcheck_config_problems(seeded, gate, memo))


def test_handcheck_config_matches_rules_amendment(cfg):
    assert (cfg["supplement"]["shift"], cfg["supplement"]["n_F"], cfg["supplement"]["n_U"]) == ("B", 15, 10)
    assert cfg["sheet_rows"] == 90
    assert cfg["salts"] == {"F": "handcheck_F", "U": "handcheck_U", "decoy": "handcheck_decoy", "sheet": "handcheck_sheet",
                            "sheet_round2": "handcheck_sheet_round2"}
    assert (cfg["round2"]["n_F"], cfg["round2"]["n_U"], cfg["round2"]["n_decoys"]) == (30, 20, 15)
    assert (cfg["round2"]["hc_first"], cfg["round2"]["hc_last"]) == (101, 165)
    block = rules_block(cfg)
    assert rules_problems(cfg, block) == []
    assert parse_rules(block)["round 2 first hc_id"] == "0101"
    assert rules_problems(cfg, block.replace("salt F = handcheck_F", "salt F = handcheck_X")) == [
        "salt F: the config differs from the rules amendment"]
    assert rules_problems(cfg, block + "supplement F = 16\n") != []          # stated twice
    assert rules_problems(cfg, None) == ["the step 07 rules amendment is not committed at HEAD"]
    # Once Ryu commits the rules amendment, the config must match it.
    listed = subprocess.run(["git", "ls-tree", "-r", "--name-only", "HEAD", "--", "prereg/amendments"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.split()
    rules = [p for p in listed if p.endswith("-step07.md")]
    if rules:
        text = subprocess.run(["git", "show", f"HEAD:{rules[0]}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        assert rules_problems(cfg, text) == []


def test_handcheck_paths_outside_processed_and_repo(cfg, tmp_path):
    data = Path("/tmp/amon-data-for-test")
    paths = handcheck_paths(cfg, data, ROOT)
    assert path_problems(paths, ROOT) == []
    for path in (*paths.outputs(), paths.round_dir(1), paths.labels_dir(1), paths.marker, paths.scratch(1)):
        assert not path.resolve().is_relative_to((data / "processed").resolve())
        assert not path.resolve().is_relative_to(ROOT.resolve())
    assert paths.round_dir(1) == data / "gate1" / "c9c2c6e" / "handcheck" / "round1"
    assert paths.labels_dir(1).parent == paths.round_dir(1).parent
    assert paths.marker == data / "reports" / "step07" / "draw_started.json"
    assert paths.counts_store == data / "gate1" / "c9c2c6e" / "counts"
    for bad in (data / "processed" / "handcheck", ROOT / "out", data / "raw" / "x"):
        moved = handcheck_paths({**cfg, "output_root": str(bad)}, data, ROOT)
        assert path_problems(moved, ROOT)


def test_step07_code_writes_no_config():
    from amon.cascade.counts_preflight import WRITES_CONFIG

    code = step07_code()
    assert any(p.name == "handcheck_config.py" for p in code)
    assert [p.name for p in code if WRITES_CONFIG.search(p.read_text())] == []
    for path in code:
        text = path.read_text()
        assert "configs/handcheck.yaml\").write" not in text and "fill_tbd" not in text
