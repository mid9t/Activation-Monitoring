"""Stage 09's script: its commands take no input, shift or branch, and dirty manifests and an edited memo refuse."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest

import amon.config
from amon.cascade import score_synthetic as syn
from amon.cascade.decision_synthetic import build_decision_study
from decision_fixture import ROOT

_SPEC = importlib.util.spec_from_file_location("gate1_decide", ROOT / "scripts" / "09_gate1_decide.py")
gate1_decide = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gate1_decide)


def main_on(study, monkeypatch, *argv) -> int:
    monkeypatch.setattr(amon.config, "repo_root", lambda: study.repo)
    monkeypatch.setattr(amon.config, "require_paths", lambda: SimpleNamespace(data_root=study.data))
    monkeypatch.setattr(gate1_decide, "configs_for", lambda repo, data: {
        "cfg": study.cfg, "gate": study.gate, "hand_cfg": study.hand_cfg, "paths": study.paths})
    return gate1_decide.main(list(argv))


@pytest.mark.parametrize("kind,words", [("counts_dirty", "code_dirty: false"), ("final_dirty", "dirty: false")])
def test_decide_script_refuses_dirty_manifest(tmp_path, monkeypatch, capsys, kind, words):
    study = build_decision_study(tmp_path, ROOT, **{kind: True})
    assert main_on(study, monkeypatch, "decide") == 2
    assert words in capsys.readouterr().out and not study.paths.store.exists()


def test_decide_script_refuses_prereg_that_differs_from_the_tag(tmp_path, monkeypatch, capsys):
    study = build_decision_study(tmp_path, ROOT)
    assert main_on(study, monkeypatch, "preflight") == 0                 # check 6 waits; nothing fails
    memo = (study.repo / "prereg" / "gate1_memo.md").read_text()
    syn.commit_file(study.repo, "prereg/gate1_memo.md", memo + "edited after the tag\n")
    assert main_on(study, monkeypatch, "decide") == 2
    assert "gate1_memo.md differs from gate1-prereg" in capsys.readouterr().out
    assert main_on(study, monkeypatch, "preflight") == 2


@pytest.mark.parametrize("argv", [[], ["decide", "--shift", "A"], ["decide", "--branch", "pass"], ["decide", "--manifest", "x"],
                                  ["decide", "--data-root", "x"], ["decide", "--check-only"], ["swap"]])
def test_no_argument_names_an_input_a_shift_or_a_branch(argv, capsys):
    with pytest.raises(SystemExit) as error:
        gate1_decide.main(argv)
    assert error.value.code == 2
