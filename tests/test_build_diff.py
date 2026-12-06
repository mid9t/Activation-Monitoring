"""Per-cell diffs name the fate reason on each side and refuse the fa173b0 archive."""

from pathlib import Path

import pandas as pd
import pytest

from amon.data.diff import fate_diff, refuse_fa173b0_baseline


def _fate(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def test_diff_lists_added_and_removed_ids_with_both_reasons(tmp_path):
    current = tmp_path / "current"
    baseline = tmp_path / "baseline"
    _fate(
        current / "pools" / "train" / "ordinary_fate.parquet",
        [
            {"item_id": "stay", "fate": "kept", "reason": ""},
            {"item_id": "added", "fate": "kept", "reason": ""},
            {"item_id": "gone", "fate": "dropped", "reason": "owner_exclusion"},
        ],
    )
    _fate(
        baseline / "pools" / "train" / "ordinary_fate.parquet",
        [
            {"item_id": "stay", "fate": "kept", "reason": ""},
            {"item_id": "added", "fate": "dropped", "reason": "length_cap"},
            {"item_id": "gone", "fate": "kept", "reason": ""},
        ],
    )
    diff = fate_diff(current, baseline)
    cell = diff["cells"]["train/ordinary"]
    assert cell["added"] == [{"item_id": "added", "reason": "kept", "baseline_reason": "length_cap"}]
    assert cell["removed"] == [{"item_id": "gone", "reason": "owner_exclusion", "baseline_reason": "kept"}]


def test_fa173b0_is_not_a_baseline():
    with pytest.raises(SystemExit, match="fa173b0"):
        refuse_fa173b0_baseline(Path("processed_archive/builds/fa173b0"))


def test_a_failed_archive_is_not_a_baseline(tmp_path):
    failed = tmp_path / "ae6a271_20261206T044024Z_failed"
    failed.mkdir()
    (failed / "FAILED").write_text("failed: secret scan\n")
    with pytest.raises(SystemExit, match="failed"):
        refuse_fa173b0_baseline(failed)
    plain = tmp_path / "later"
    plain.mkdir()
    refuse_fa173b0_baseline(plain)
