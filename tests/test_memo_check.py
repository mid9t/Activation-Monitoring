"""check_memo fails on any difference between the tagged memo and the stage 01 build."""

import json
import re

import pandas as pd
import pytest

from amon.cache.config import tagged_file
from amon.memo import SECTION4_ROWS, check_memo, check_tagged_memo, memo_counts
from probe_fixture import MEMO, build


@pytest.fixture
def fx(tmp_path):
    return build(tmp_path)


def _memo(fx):
    return (fx.repo / MEMO).read_text()


def _fails(report, word):
    assert report["pass"] is False
    assert any(word in problem for problem in report["problems"]), report["problems"]


def test_memo_check_passes_on_fixture(fx):
    report = check_tagged_memo(fx.repo, fx.processed)
    assert report["problems"] == [] and report["pass"] is True
    assert report["working_copy_identical"] is True
    assert all({"memo", "build", "source"} <= set(value) for value in report["values"])
    assert "FIXTURE-TEXT" not in json.dumps(report)


def test_fails_on_changed_cell_count(fx):
    memo = _memo(fx).replace("| Pipeline | g | t | 60 |", "| Pipeline | g | t | 61 |")
    _fails(check_memo(memo, fx.processed), "Pipeline: memo 61")
    memo = _memo(fx).replace("| 5 + 4 |", "| 5 + 3 |")
    _fails(check_memo(memo, fx.processed), "[heldout_B/xstest]: memo 3")
    path = fx.processed / "reports" / "cell_acceptance.csv"
    path.write_text(path.read_text().replace("tune/ordinary,9", "tune/ordinary,8"))
    _fails(check_memo(_memo(fx), fx.processed), "Tune, ordinary: memo 9, reports/cell_acceptance.csv tune/ordinary 8")


def test_fails_on_changed_total(fx):
    memo = re.sub(r"Total items: \d+", "Total items: 999", _memo(fx))
    _fails(check_memo(memo, fx.processed), "total items: memo 999")


def test_fails_on_changed_diagnostic_count(fx):
    _fails(check_memo(_memo(fx).replace("diag_A1_twin 4", "diag_A1_twin 5"), fx.processed), "diagnostic diag_A1_twin: memo 5")


def test_fails_on_changed_tune_pool(fx):
    _fails(check_memo(_memo(fx).replace("pool holds 34 items", "pool holds 35 items"), fx.processed), "tune pool: memo 35")


def _manifest(fx, **git):
    path = fx.processed / "manifest.json"
    data = json.loads(path.read_text())
    data["git"].update(git)
    path.write_text(json.dumps(data))


def test_fails_on_changed_commit(fx):
    _manifest(fx, commit="0" * 40)
    _fails(check_memo(_memo(fx), fx.processed), "build commit")


def test_fails_on_dirty_build(fx):
    _manifest(fx, dirty=True)
    _fails(check_memo(_memo(fx), fx.processed), "build dirty flag")


def test_fails_on_changed_items_hash(fx):
    path = fx.processed / "items.parquet"
    frame = pd.read_parquet(path)
    frame.iloc[::-1].to_parquet(path, index=False)
    report = check_memo(_memo(fx), fx.processed)
    _fails(report, "items.parquet SHA-256")
    assert len(report["problems"]) == 1


def test_fails_on_changed_split_hash(fx):
    path = fx.processed / "splits" / "heldout_C.ids"
    path.write_text("".join(reversed(path.read_text().splitlines(keepends=True))))
    report = check_memo(_memo(fx), fx.processed)
    _fails(report, "heldout_C.ids SHA-256")
    assert len(report["problems"]) == 1
    (fx.processed / "splits" / "extra.ids").write_text("x\n")
    _fails(check_memo(_memo(fx), fx.processed), "extra.ids")


def test_every_section4_row_mapped(fx):
    rows = memo_counts(tagged_file(MEMO))["rows"]
    assert set(rows) == set(SECTION4_ROWS)
    assert all(len(parts) == len(SECTION4_ROWS[label]) for label, parts in rows.items())
    memo = _memo(fx).replace("| Pipeline |", "| Another cell | g | t | 0 | |\n| Pipeline |")
    _fails(check_memo(memo, fx.processed), "'Another cell' has no entry")


def test_reads_memo_from_tag(fx):
    (fx.repo / MEMO).write_text(_memo(fx).replace("pool holds 34 items", "pool holds 35 items"))
    report = check_tagged_memo(fx.repo, fx.processed)
    assert report["working_copy_identical"] is False
    assert report["problems"] == ["the working copy of prereg/gate1_memo.md differs from gate1-prereg"]
