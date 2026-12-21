"""Step 09 T4: decision.json, its closed schema, the tables and the report. Synthetic sandbox studies only."""

from __future__ import annotations

import copy
import json
import re

import pytest

from amon.cascade.decision_build import (DecisionBuildError, build_decision, build_files, render_report, report_problems,
                                         schema_problems, write_files)
from amon.cascade.decision_inputs import load_inputs
from amon.cascade.decision_sources import MEMO_12, copies, copy_problems, get, memo_12_problems, read_sources
from amon.cascade.decision_synthetic import FAIL, build_decision_study
from decision_fixture import ROOT


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    return build_decision_study(tmp_path_factory.mktemp("build"), ROOT, wrong=[{"count": 2}])


@pytest.fixture(scope="module")
def inputs(study):
    return load_inputs(repo=study.repo, cfg=study.cfg, gate=study.gate, hand_cfg=study.hand_cfg, paths=study.paths)


@pytest.fixture
def decision(inputs):
    return json.loads(build_files(inputs)["decision.json"])


@pytest.fixture
def written(inputs, tmp_path):
    files = build_files(inputs)
    write_files(tmp_path / "store", files, inputs.cfg["store_files"], inputs.cfg["decision_keys"])
    return tmp_path / "store", files, render_report(files)


def test_decision_holds_every_memo_12_item(decision):
    assert decision["branch"] == "pass" and decision["kept_shift"] == "A"
    assert memo_12_problems(decision) == []
    for paths in MEMO_12.values():
        for path in paths:
            broken = copy.deepcopy(decision)
            parent, _, last = path.rpartition(".")
            (get(broken, parent) if parent else broken)[last] = None
            assert memo_12_problems(broken), path


def test_a_failed_branch_still_holds_the_per_shift_numbers(tmp_path):
    study = build_decision_study(tmp_path, ROOT, counts=dict.fromkeys("ABC", FAIL))
    inputs = load_inputs(repo=study.repo, cfg=study.cfg, gate=study.gate, hand_cfg=study.hand_cfg, paths=study.paths)
    decision = build_decision(inputs)
    assert decision["branch"] == "fail_b" and decision["kept_shift"] is decision["kept_F_adj"] is decision["delta"] is None
    assert memo_12_problems(decision) == [] and copy_problems(decision, read_sources(study.paths, study.repo)) == []
    assert decision["section14"]["shifts"]["A"]["gain"] == inputs.counts["A"]["gain"]


def test_schema_is_closed(inputs, decision, tmp_path):
    keys, listed = inputs.cfg["decision_keys"], inputs.cfg["store_files"]
    assert schema_problems(decision, keys) == []

    def objects(value, path=()):
        if isinstance(value, dict):
            yield path
            for k, v in value.items():
                yield from objects(v, (*path, k))
        elif isinstance(value, list):
            for i, v in enumerate(value):
                yield from objects(v, (*path, i))

    def at(value, path):
        for part in path:
            value = value[part]
        return value

    any_name = {("labels", "rate_sets"), ("inputs", "files"), ("inputs", "upstream", "ids"), ("inputs", "upstream", "configs"),
                *(("condition_b", "shifts", s, "sets") for s in "ABC")}
    for path in list(objects(decision)):
        if path in any_name:
            continue
        extra, short = copy.deepcopy(decision), copy.deepcopy(decision)
        at(extra, path)["a_new_key"] = 1
        assert schema_problems(extra, keys), path
        at(short, path).pop(sorted(at(short, path))[0])
        assert schema_problems(short, keys), path
    decision["branch"] = {"value": "pass"}
    data = {"decision.json": json.dumps(decision).encode()}
    with pytest.raises(DecisionBuildError, match="branch holds an object"):
        write_files(tmp_path / "x", data, listed, keys)
    with pytest.raises(DecisionBuildError, match="not on the store's fixed list"):
        write_files(tmp_path / "x", {"notes.md": b"x"}, listed, keys)


def test_every_value_equals_its_source(study, decision):
    sources = read_sources(study.paths, study.repo)
    assert copy_problems(decision, sources) == []
    for path, *_ in copies(sources):
        value = get(decision, path)
        broken = copy.deepcopy(decision)
        parent, _, last = path.rpartition(".")
        holder = get(broken, parent) if parent else broken
        if isinstance(value, float):
            holder[last] = value + max(abs(value), 1e-300) * 2**-52            # one step of the double
        elif isinstance(value, dict) and "exact" in value:
            holder[last] = {**value, "exact": value["exact"] + "0"}
        else:
            holder[last] = "changed"
        assert copy_problems(broken, sources), path
    decision["section14"]["note"] = "no source"
    assert copy_problems(decision, sources) == ["section14.note has no source"]


def test_no_time_or_machine_in_decision_json(inputs, study):
    text = build_files(inputs)["decision.json"].decode()
    assert build_files(inputs)["decision.json"].decode() == text
    assert not re.search(r"\d{2}:\d{2}:\d{2}", text)
    for word in (str(study.data), "/Users/", "macOS", "platform", "python", "seconds", "started", "invented"):
        assert word not in text.replace("invented; descriptive", ""), word
    run = __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=study.repo, capture_output=True, text=True).stdout.strip()
    amended = {a["commit"] for a in json.loads(text)["prereg"]["amendments"]}
    assert run in amended or run not in text                     # HEAD appears only as an amendment's own commit


def test_every_report_number_cites_its_file(inputs, written):
    root, files, text = written
    decision, listed = json.loads(files["decision.json"]), inputs.cfg["store_files"]
    assert report_problems(text, root, decision, listed) == []
    for name in (n for n in listed if n.startswith("tables/")):
        assert text.count(f"Source: `{name}`, from ") == 1
    row = next(line for line in text.splitlines() if line.startswith("| A | true |"))
    assert report_problems(text.replace(row, row.replace("| A |", "| B |")), root, decision, listed)
    assert report_problems(text + "\nF is 12.\n", root, decision, listed) == ["a number sits outside a cited table"]
    assert report_problems(text + "\n| a |\n| --- |\n| 3 |\n", root, decision, listed)
    decision["kept_shift"] = "B"
    assert "tables/decision.csv does not equal the table made from decision.json" in report_problems(text, root, decision, listed)
    (root / "tables" / "order.csv").write_text("check,pass\na,false\n")
    assert any("order.csv" in p for p in report_problems(text, root, json.loads(files["decision.json"]), listed))


def test_store_is_written_once(inputs, written):
    root, files, _ = written
    with pytest.raises(DecisionBuildError, match="written once"):
        write_files(root, files, inputs.cfg["store_files"], inputs.cfg["decision_keys"])


def test_the_report_labels_the_ceiling(written):
    text = written[2]
    part = text[text.index("## The ceiling"):].split("\n## ")[0]
    assert "Defined after the counts were seen. It changes no verdict, kept shift, gain or delta." in part
