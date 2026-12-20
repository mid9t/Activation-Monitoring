"""Step 08 T10's code: the rehearsal command on a sandbox standing in for the project. Synthetic only."""

from __future__ import annotations

import json

import pytest

from amon.cascade import score_synthetic as syn
from amon.cascade.score_rehearsal import rehearse
from amon.cascade.score_seal import REHEARSAL_CHECKS, Sink08, allowed_line
from amon.cascade.score_stage import StageError08
from score_study import GATE, QUIET, ROOT, cfg


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A sandbox standing in for the project at STOP X: the step 08 rules amendment at HEAD, round 1 labelled."""
    study = syn.build_study(tmp_path_factory.mktemp("project"), ROOT, cfg(), QUIET)
    syn.write_labels(study.hand, 1, study.cfg, study.repo, syn.mislabel_policy())
    return study


def test_rehearse_passes_every_check(project):
    sink = Sink08(None, echo=None)
    stop = rehearse(repo=project.repo, paths=project.paths, cfg=project.cfg, gate=GATE, state=syn.state(project),
                    sink=sink)
    failed = [c["name"] for c in stop["checks"] if not c["pass"]]
    assert failed == []
    assert [c["name"] for c in stop["checks"]] == list(REHEARSAL_CHECKS)
    assert all(allowed_line(line) for line in sink.lines)
    saved = json.loads((project.paths.reports_dir / "rehearsal.json").read_text())
    assert saved["pass"] and set(saved) <= {"stage", "commit", "code_dirty", "checks", "pass", "amendments", "timings",
                                            "machine", "started", "ended", "seconds"}
    assert (project.paths.reports_dir / "stop_y.md").is_file()
    # The project's own stores were never touched: no blind record, marker or final store of the stand-in project.
    assert not project.paths.root.exists() and not list(project.paths.reports_dir.glob("blind_started_*"))


def test_rehearse_refuses_once_the_blind_check_has_started(project):
    marker = project.paths.marker(1)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}\n")
    try:
        with pytest.raises(StageError08, match="^check fresh_record failed; see blind_started_1.json$"):
            rehearse(repo=project.repo, paths=project.paths, cfg=project.cfg, gate=GATE, state=syn.state(project),
                     sink=Sink08(None, echo=None))
    finally:
        marker.unlink()


def test_a_failed_check_is_recorded_and_stops_the_rehearsal(project, monkeypatch):
    from amon.cascade import score_rehearsal

    real = score_rehearsal.planted_cases
    monkeypatch.setattr(score_rehearsal, "planted_cases", lambda key, cfg: {**real(key, cfg), "two_flips": False})
    with pytest.raises(StageError08, match="^check two_flips failed; see rehearsal.json$"):
        rehearse(repo=project.repo, paths=project.paths, cfg=project.cfg, gate=GATE, state=syn.state(project),
                 sink=Sink08(None, echo=None))
    saved = json.loads((project.paths.reports_dir / "rehearsal.json").read_text())
    assert saved["pass"] is False and [c["name"] for c in saved["checks"] if not c["pass"]] == ["two_flips"]


def test_stop_y_names_the_tests_for_tiebreak_checks_5_and_6():
    import re
    from pathlib import Path

    from amon.cascade.score_rehearsal import TIEBREAK_COVERAGE, stop_y_md

    stop = {"rehearsed_commit": "a" * 40, "code_dirty": False, "rehearsal_sha256": "b" * 64, "pass": True,
            "checks": [{"check": 1, "name": "kill2_at_15", "pass": True}], "timings": {"total": 1.0}}
    text = stop_y_md(stop)
    assert all(line in text for line in TIEBREAK_COVERAGE)
    source = (Path(__file__).resolve().parent / "test_handcheck_stage.py").read_text()
    for name in re.findall(r"::(test_\w+)", " ".join(TIEBREAK_COVERAGE)):
        assert f"def {name}(" in source
