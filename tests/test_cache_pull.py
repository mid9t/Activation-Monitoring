"""T9: the pull checks every byte against sha256.txt; two cache copies compare byte for byte;
cache_report.md carries the details STOP F needs."""

import json
import shutil
from pathlib import Path

import pytest

from cache_fixture import cfg_for
from amon.cache.pull import compare_dirs, pull_cache
from test_cache_verify import _script, cached  # noqa: F401  (module fixture)


def _fake_fetch(source: Path):
    def fetch(volume, remote_dir, local_parent):
        shutil.copytree(source, Path(local_parent) / Path(remote_dir).name)
    return fetch


def test_pull_passes_a_faithful_copy(cached, tmp_path):  # noqa: F811
    _fx, cache, _record = cached
    local = tmp_path / "pulled" / cache.name
    result = pull_cache(volume="v", remote_dir=f"/cache/x/{cache.name}", local_dir=local, fetch=_fake_fetch(cache))
    assert result["transfer"]["pass"], result["transfer"]["problems"]
    assert result["files"] > 0


def test_pull_check_fails_on_one_changed_byte(cached, tmp_path):  # noqa: F811
    _fx, cache, _record = cached

    def fetch_and_flip(volume, remote_dir, local_parent):
        target = Path(local_parent) / Path(remote_dir).name
        shutil.copytree(cache, target)
        victim = target / "train" / "last_L08.npy"
        data = bytearray(victim.read_bytes())
        data[-1] ^= 0x01
        victim.write_bytes(bytes(data))

    result = pull_cache(volume="v", remote_dir=f"/cache/x/{cache.name}", local_dir=tmp_path / "p" / cache.name,
                        fetch=fetch_and_flip)
    assert not result["transfer"]["pass"]
    assert result["transfer"]["problems"] == ["train/last_L08.npy does not match sha256.txt"]


def test_pull_refuses_a_non_empty_target_and_a_different_name(cached, tmp_path):  # noqa: F811
    _fx, cache, _record = cached
    local = tmp_path / "busy" / cache.name
    local.mkdir(parents=True)
    (local / "old.txt").write_text("x")
    with pytest.raises(FileExistsError):
        pull_cache(volume="v", remote_dir=f"/cache/x/{cache.name}", local_dir=local, fetch=_fake_fetch(cache))
    with pytest.raises(ValueError):
        pull_cache(volume="v", remote_dir="/cache/x/c9c2c6e_24ed699_interrupted_20261210",
                   local_dir=tmp_path / "other" / cache.name, fetch=_fake_fetch(cache))


def test_compare_dirs_reports_identical_and_different_files(cached, tmp_path):  # noqa: F811
    _fx, cache, _record = cached
    old = tmp_path / "old"
    shutil.copytree(cache, old)
    victim = old / "train" / "mean_L12.npy"
    data = bytearray(victim.read_bytes())
    data[-2] ^= 0x10
    victim.write_bytes(bytes(data))
    (old / "train" / "progress.extra").write_text("x")
    result = compare_dirs(old, cache, ["train", "heldout_B"])
    assert result["splits"]["train"]["different"] == ["mean_L12.npy"]
    assert result["splits"]["train"]["only_old"] == ["progress.extra"]
    assert result["splits"]["heldout_B"]["different"] == [] and result["splits"]["heldout_B"]["identical"] > 0
    assert result["different_files"] == 1


def test_cache_report_carries_stop_f_details(cached, tmp_path):  # noqa: F811
    fx, cache, _record = cached
    local = tmp_path / "c" / cache.name
    shutil.copytree(cache, local)
    compare = tmp_path / "compare.json"
    compare.write_text(json.dumps(compare_dirs(cache, local, ["train"])))
    modal_report = tmp_path / "modal_report.json"
    shutil.copy(cache / "verify" / "report.json", modal_report) if (cache / "verify" / "report.json").is_file() \
        else modal_report.write_text(json.dumps({"pass": True, "checks": []}))
    reports = tmp_path / "reports"
    _script().run_verify(cache_dir=local, inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", cfg=cfg_for(fx.data),
                         reports_dir=reports, hidden=16, expect_modal=False, compare=compare,
                         modal_report=modal_report, backup="Second-disk copy owed.")
    text = (reports / "cache_report.md").read_text()
    assert "(location not recorded)" not in text  # the fixture run records where the minimum is
    for needle in ("## Provenance", "Code commit `" + "d" * 40, "minimum cosine", "largest absolute difference",
                   "## Overflow", "| L08 |", "| L24 |", "## Splits", "| total |", "## Runs", "## Verify on Modal",
                   "## Interrupted copy against the fresh run", "Identical files:", "## Backup", "Second-disk copy owed."):
        assert needle in text, needle
