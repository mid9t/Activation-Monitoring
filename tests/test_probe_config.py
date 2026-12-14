"""configs/probe.yaml against the tagged memo, and where step 04 may write."""

import re
from pathlib import Path

from amon.cache.config import forbidden_output, memo_hashes, tagged_file
from amon.config import load_config
from amon.probe.config import load_probe_config, memo_config_problems, memo_probe, probe_paths
from amon.provenance import library_versions
from amon.splits import STUDY_SEED


def test_probe_config_matches_memo():
    memo = tagged_file("prereg/gate1_memo.md")
    cfg = load_config("probe.yaml")
    want = memo_probe(memo)
    assert want["Cs"] == [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
    assert (want["layers"], want["cv_folds"], want["class_weight"]) == ([8, 12, 16, 20, 24], 5, "balanced")
    assert memo_config_problems(cfg, memo) == []
    assert memo_config_problems({**cfg, "cv_folds": 4}, memo) == ["cv_folds: configs/probe.yaml has 4, memo section 7 has 5"]
    assert cfg["build_commit"] == memo_hashes(memo)["build_commit"]
    assert cfg["seed"] == memo_hashes(memo)["seed"] == STUDY_SEED
    assert set(cfg["train_cells"].values()) == set(load_config("gate1.yaml")["weights"])


def test_selected_names_the_probe_files(tmp_path, monkeypatch):
    """The probe accepted at STOP K: a layer and C from the grid, this config's own store, and two file hashes."""
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    cfg = load_probe_config()
    selected = cfg["selected"]
    assert set(selected) == {"layer", "C", "store", "weights_sha256", "scaler_sha256"}
    assert selected["layer"] in cfg["layers"] and selected["C"] in cfg["Cs"]
    assert Path(selected["store"]) == probe_paths(cfg).store_dir
    assert all(re.fullmatch("[0-9a-f]{64}", selected[key]) for key in ("weights_sha256", "scaler_sha256"))


def test_probe_paths_outside_processed(tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_DATA", str(tmp_path))
    cfg = load_probe_config()
    paths = probe_paths(cfg)
    assert paths.store_dir == tmp_path / "probes" / "llama3-8b-instruct@8afb486" / "c9c2c6e"
    assert paths.cache_dir == tmp_path / "cache" / "llama3-8b-instruct@8afb486" / "c9c2c6e"
    for path in [*paths.outputs(), paths.folds]:
        assert forbidden_output(path, tmp_path) is None
    moved = probe_paths({**cfg, "output_root": str(tmp_path / "processed" / "probes")})
    assert forbidden_output(moved.store_dir, tmp_path) is not None


def test_tracked_libraries_include_scipy():
    versions = library_versions()
    assert versions["scipy"] and versions["threadpoolctl"]
