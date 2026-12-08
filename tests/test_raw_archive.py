"""Build and raw archives share one hash list, and bytecode caches stay out of it."""

from pathlib import Path

import pytest

from amon.data.sources import archive_build, sha256_manifest_lines


def test_sha256_manifest_lists_nested_checksum_files(tmp_path):
    nested = tmp_path / "reports" / "rebuild_run1"
    nested.mkdir(parents=True)
    (tmp_path / "sha256.txt").write_text("old manifest\n")
    (nested / "sha256.txt").write_text("kept\n")
    (tmp_path / "items.parquet").write_bytes(b"data")

    listed = [line.split("  ", 1)[1] for line in sha256_manifest_lines(tmp_path)]

    assert "sha256.txt" not in listed
    assert "reports/rebuild_run1/sha256.txt" in listed
    assert "items.parquet" in listed
    assert len(listed) == 2


def test_sha256_manifest_skips_finder_metadata(tmp_path):
    (tmp_path / ".DS_Store").write_bytes(b"finder")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / ".DS_Store").write_bytes(b"finder")
    (tmp_path / "items.parquet").write_bytes(b"data")

    listed = [line.split("  ", 1)[1] for line in sha256_manifest_lines(tmp_path)]

    assert listed == ["items.parquet"]


def test_archive_build_skips_finder_metadata(tmp_path):
    source = tmp_path / "processed"
    source.mkdir()
    (source / ".DS_Store").write_bytes(b"finder")
    (source / "items.parquet").write_bytes(b"rows")

    dest = tmp_path / "processed_archive" / "builds" / "abc_20261205T000000Z"
    archive_build(source, dest)

    assert not (dest / ".DS_Store").exists()
    names = [line.split("  ", 1)[1] for line in (dest / "sha256.txt").read_text().splitlines()]
    assert names == ["items.parquet"]


def test_sha256_manifest_skips_pycache(tmp_path):
    cache = tmp_path / "audits" / "phase1" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "common.cpython-313.pyc").write_bytes(b"bytecode")
    (tmp_path / "audits" / "phase1" / "common.py").write_text("x = 1\n")

    listed = [line.split("  ", 1)[1] for line in sha256_manifest_lines(tmp_path)]

    assert listed == ["audits/phase1/common.py"]


def test_archive_build_uses_sha256_manifest_lines_and_skips_pycache(tmp_path):
    source = tmp_path / "processed"
    cache = source / "audits" / "phase1" / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "common.cpython-313.pyc").write_bytes(b"bytecode")
    (source / "audits" / "phase1" / "common.py").write_text("x = 1\n")
    (source / "items.parquet").write_bytes(b"rows")
    nested = source / "reports" / "rebuild_run1"
    nested.mkdir(parents=True)
    (nested / "sha256.txt").write_text("kept\n")

    dest = tmp_path / "processed_archive" / "builds" / "abc_20261205T000000Z"
    archive_build(source, dest)

    assert not (dest / "audits" / "phase1" / "__pycache__").exists()
    listed = (dest / "sha256.txt").read_text().splitlines()
    assert listed == sha256_manifest_lines(dest)
    names = [line.split("  ", 1)[1] for line in listed]
    assert "audits/phase1/__pycache__/common.cpython-313.pyc" not in names
    assert "reports/rebuild_run1/sha256.txt" in names
    assert "items.parquet" in names
    with pytest.raises(FileExistsError):
        archive_build(source, dest)


def test_stage_01_archives_with_the_shared_helper():
    source = Path("scripts/01_build_data.py").read_text()
    assert "archive_build(" in source
    helper = Path("src/amon/data/sources.py").read_text()
    start = helper.index("def archive_build")
    body = helper[start:helper.index("\ndef ", start + 1)]
    assert "sha256_manifest_lines(dest)" in body
