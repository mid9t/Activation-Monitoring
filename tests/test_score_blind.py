"""Step 08 T4: the blind command (D1, D2), on the synthetic study in a sandbox repo. Invented data only."""

from __future__ import annotations

import importlib.util
import json
import pickle
import re
import shutil
from pathlib import Path

import pytest

from amon.cascade import score_stage
from amon.cascade import score_synthetic as syn
from amon.cascade.score_seal import Sink08, allowed_line
from amon.cascade.score_stage import StageError08, run_blind
from amon.config import load_config

ROOT = Path(__file__).resolve().parents[1]
GATE = load_config("gate1.yaml")
PASSING = {"A": (1000, 0, 1000), "B": (1000, 0, 1000), "C": (1000, 0, 1000)}


def cfg():
    import score_fixture

    return score_fixture.cfg()


def twin_inline(spec, folder):
    """The second process, run in this process (the determinism test keeps the real subprocess)."""
    folder.mkdir(parents=True)
    (folder / "spec.pkl").write_bytes(pickle.dumps(spec))
    score_stage.twin_main(str(folder / "spec.pkl"), str(folder / "out"))
    return json.loads((folder / "out" / "facts.json").read_text())


def labelled(tmp_path, counts=PASSING, wrong=2, approve=True):
    study = syn.build_study(tmp_path, ROOT, cfg(), counts)
    ids = syn.first_ids(study.hand, 1, part="memo", stratum="F", shift=None, count=wrong)
    syn.write_labels(study.hand, 1, study.cfg, study.repo, syn.mislabel_policy(wrong=ids))
    if approve:
        syn.approve(study)
    return study


def blind(study, *, state=None, twin=twin_inline, sink=None):
    sink = sink or Sink08(None, echo=None)
    stop = run_blind(repo=study.repo, paths=study.paths, cfg=study.cfg, gate=GATE, state=state or syn.state(study),
                     sink=sink, twin=twin)
    return stop, sink


@pytest.fixture
def study(tmp_path):
    return labelled(tmp_path)


def test_blind_passes_and_writes_the_record(study):
    stop, sink = blind(study)
    from amon.cascade.score_verify import NAMES

    assert stop["pass"] and [c["name"] for c in stop["checks"]] == list(NAMES)
    record = study.paths.blind_dir(1)
    assert sorted(p.relative_to(record).as_posix() for p in record.rglob("*") if p.is_file()) == sorted(study.cfg["score"]["blind_files"])
    assert json.loads((record / "answer.json").read_text()) == {"kill_criterion_2_fires": False, "tiebreak_round_owed": False}
    assert (study.paths.reports_dir / "amendment_blind1_draft.md").is_file()
    assert not study.paths.scratch(1).exists()


# --- one refusal per preflight check ---------------------------------------------------------------------------------


def _dirty(study):
    return {"state": {**syn.state(study), "dirty": True}}


def _not_an_amendment(study):
    syn.commit_file(study.repo, "prereg/notes.md", "not dated\n")
    syn.approve(study)
    return {}


def _no_rules08(study):
    syn.git(study.repo, "rm", "-q", "prereg/amendments/2026-12-20-step08.md")
    syn.git(study.repo, "commit", "-q", "-m", "drop")
    syn.approve(study)
    return {}


def _counts_moved(study):
    path = study.hand.counts_store / "counts_A.json"
    path.write_text(path.read_text().replace('"set"', '"Set"'))
    return {}


def _labels_missing(study):
    syn.git(study.repo, "rm", "-q", "prereg/amendments/2026-12-19-step07-labels.md")
    syn.git(study.repo, "commit", "-q", "-m", "drop")
    syn.approve(study)
    return {}


def _rehearsal_tbd(study):
    study.cfg["rehearsal_step08"] = {"sha256": "TBD", "commit": "TBD"}
    return {}


def _marker_exists(study):
    study.paths.marker(1).parent.mkdir(parents=True, exist_ok=True)
    study.paths.marker(1).write_text("{}\n")
    return {}


@pytest.mark.parametrize("plant, check", [
    (_dirty, "tree_and_outputs"), (_not_an_amendment, "prereg_and_amendments"), (_no_rules08, "rules_and_config"),
    (_counts_moved, "counts_and_condition_a"), (_labels_missing, "labels_committed"),
    (_rehearsal_tbd, "approved_rehearsal"), (_marker_exists, "fresh_record")])
def test_each_preflight_check_refuses(study, monkeypatch, plant, check):
    from amon.cascade import handcheck_labels

    opened = []
    monkeypatch.setattr(handcheck_labels, "committed_key", lambda *a, **k: opened.append(1))
    changes = plant(study)
    with pytest.raises(StageError08) as caught:
        blind(study, **changes)
    assert str(caught.value) == f"check {check} failed"
    assert opened == [] and not study.paths.blind_dir(1).exists()


def test_marker_is_written_before_the_key_is_opened(study, monkeypatch):
    from amon.cascade import handcheck_labels

    real, seen = handcheck_labels.committed_key, []

    def spy(n, **kw):
        seen.append(study.paths.marker(1).is_file())
        return real(n, **kw)

    monkeypatch.setattr(handcheck_labels, "committed_key", spy)
    blind(study)
    assert seen and all(seen)


def test_blind_prints_two_answers_only(study):
    printed = []
    stop, sink = blind(study, sink=Sink08(None, echo=printed.append))
    assert printed == sink.lines and all(allowed_line(line) for line in printed)
    answers = [line for line in printed if line.startswith(("kill_criterion_2_fires", "tiebreak_round_owed"))]
    assert answers == ["kill_criterion_2_fires: false", "tiebreak_round_owed: false"]
    stop_file = json.loads((study.paths.reports_dir / "stop_z1.json").read_text())
    assert stop_file["answer"] == {"kill_criterion_2_fires": False, "tiebreak_round_owed": False}
    joined = "\n".join(printed) + json.dumps(stop_file) + (study.paths.reports_dir / "stop_z1.md").read_text()
    assert not re.search(r"\bshift\b|\b[ABC]\b|r_F|F_adj|mislabel", joined.replace("STOP Z1", ""))
    assert "syn-" not in joined


def test_failed_check_prints_no_value(study):
    def bad_twin(spec, folder):
        facts = twin_inline(spec, folder)
        (folder / "out" / "answer.json").write_text('{"kill_criterion_2_fires": true, "tiebreak_round_owed": true}\n')
        return facts

    printed = []
    with pytest.raises(StageError08) as caught:
        blind(study, twin=bad_twin, sink=Sink08(None, echo=printed.append))
    assert str(caught.value) == "check verify failed; see stop_z1.json"
    assert "check 9 determinism: FAIL" in printed and all(allowed_line(line) for line in printed)
    assert not study.paths.blind_dir(1).exists() and not study.paths.scratch(1).exists()
    assert any(p.name.startswith("scratch_blind1_") for p in study.paths.failures.iterdir())
    stop = json.loads((study.paths.reports_dir / "stop_z1.json").read_text())
    assert stop["failed_checks"] == ["determinism"] and "answer" not in stop
    assert not (study.paths.reports_dir / "amendment_blind1_draft.md").exists()


def test_blind_store_is_written_once(study):
    blind(study)
    with pytest.raises(StageError08, match="check fresh_record failed"):
        blind(study)


def test_no_text_outside_the_sheet(study):
    from amon.cascade.handcheck_store import scan

    blind(study)
    texts = sorted(set(study.marked["text"]))
    ids = sorted(set(study.marked["item_id"]))
    outside = [p for p in (*study.paths.reports_dir.rglob("*"), *study.paths.root.rglob("*"),
                           *(study.paths.failures.rglob("*") if study.paths.failures.exists() else []))
               if p.is_file()]
    assert scan(outside, {"text": texts}) == []
    unsealed = [p for p in outside if "sealed" not in p.relative_to(study.data).parts]
    assert scan(unsealed, {"item_id": ids}) == []


def test_stage08_reads_no_split_and_no_sheet_text(study):
    stop, _ = blind(study)
    manifest = json.loads((study.paths.blind_dir(1) / "sealed" / "manifest.json").read_text())
    assert not [p for p in manifest["opened"] if p.endswith(("sample.csv", "sheet.html", ".ids", ".parquet")) or "processed" in p]
    assert any(p.endswith("labels_template.csv") for p in manifest["opened"])
    assert any(p.endswith("sample.csv") for p in manifest["hashed"])        # labels_committed hashes the sheet to its pin
    for path in [*(ROOT / "src" / "amon" / "cascade").glob("score_*.py"), ROOT / "scripts" / "08_handcheck_score.py"]:
        if path.name in ("score_synthetic.py", "score_reads.py", "score_rehearsal.py", "score_report.py"):
            continue
        text = path.read_text()
        for barred in ("sample.csv", "sheet.html", "messages", "heldout_", ".ids", "rationale", ".items(shift", "items/items_"):
            assert barred not in text, (path.name, barred)


def numbers(text: str) -> set[str]:
    text = re.sub(r"[0-9a-f]{40,64}", "", text)
    return set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", text))


def test_pin_draft_holds_no_count(study):
    blind(study)
    text = (study.paths.reports_dir / "amendment_blind1_draft.md").read_text()
    assert numbers(text) <= {"1", "2", "3", "4", "07", "08", "12", "19", "2026", "256"}, numbers(text)
    assert "syn-" not in text and not re.search(r"shift [ABC]\b|own_[ABC]|\b[BC]\b", text)
    assert re.search(r"^[0-9a-f]{64}  handcheck/score/blind1/sha256\.txt$", text, re.M)
    assert "Kill criterion 2 fires: no" in text and "A tie-break round is owed: no" in text
    assert "No sealed file was opened by hand." in text and "The record was written once." in text


def test_second_process_writes_the_same_bytes(study):
    stop, _ = blind(study, twin=score_stage.run_twin)          # the real subprocess
    assert stop["pass"]
    det = json.loads((study.paths.blind_dir(1) / "sealed" / "checks" / "determinism.json").read_text())
    assert det["same_bytes"] is True and det["pids"][0] != det["pids"][1]


def script():
    spec = importlib.util.spec_from_file_location("script_08", ROOT / "scripts" / "08_handcheck_score.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_script_runs_blind_through_stage(study):
    stop = script().stage(study.repo, "blind", cfg=study.cfg, gate=GATE, paths=study.paths, state=syn.state(study),
                          sink=Sink08(None, echo=None), twin=twin_inline)
    assert stop["pass"] and stop["stage"] == "blind"
