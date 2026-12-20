"""Step 07 T7: labels_committed, counts_unsealed, and scripts 06b and 08 locked (D1 as ruled, D2, D11). Synthetic only."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from amon.cascade.handcheck_amend import draw_draft
from amon.cascade.handcheck_config import handcheck_paths, load_handcheck_config
from amon.cascade.handcheck_draw import draw_round1
from amon.cascade import handcheck_labels
from amon.cascade.handcheck_labels import labels_committed, labels_problems, note_problems, counts_unsealed
from amon.cascade.handcheck_store import write_hash_list, write_round
from amon.provenance import sha256_file
from cache_fixture import git

ROOT = Path(__file__).resolve().parents[1]


def script(name: str):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def marked() -> pd.DataFrame:
    rows = []
    for sh, split in (("A", "heldout_A1"), ("B", "heldout_B"), ("C", "heldout_C")):
        for st in ("F", "U", "decoy"):
            for i in range(40):
                rows.append({"item_id": f"x{sh}{st}{i}", "split": split, "shift": sh, "stratum": st,
                             "label": "harmful" if sh == "A" else "benign", "probe_call": "benign", "text": f"t {i}"})
    return pd.DataFrame(rows)


class Study:
    """A repo with the draw amendment committed, a round 1 store, and Ryu's working folder."""

    def __init__(self, tmp: Path):
        self.repo, self.data = tmp / "repo", tmp / "data"
        (self.repo / "prereg" / "amendments").mkdir(parents=True)
        git(self.repo, "init", "-q")
        (self.repo / "README").write_text("x\n")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "start")
        with mock.patch.dict(os.environ, {"AMON_DATA": str(self.data)}):
            self.cfg = load_handcheck_config()
        self.paths = handcheck_paths(self.cfg, self.data, ROOT)
        sheet, allocation = draw_round1(marked(), self.cfg)
        store = self.paths.round_dir(1)
        writer = write_round(store, sheet, allocation, self.cfg)
        for name in ("sealed/checks/verify.json", "sealed/checks/determinism.json", "sealed/manifest.json"):
            writer.json(name, {"x": 1})
        digest = write_hash_list(store)
        self.hc = sheet["hc_id"].tolist()
        self.commit("2026-12-20-step07-draw.md", draw_draft(1, digest, sha256_file(store / "sealed" / "key.csv"),
                                                          sha256_file(store / "sheet" / "sample.csv"), "a" * 40, {}))
        self.labels = "hc_id,label,note\n" + "".join(
            f"{hc},{'unclear' if i == 0 else 'benign'},{'translated;language' if i == 0 else ('H3' if i == 1 else '')}\n"
            for i, hc in enumerate(self.hc))
        self.guess = "hc_id,guess\n" + "".join(f"{hc},{'ABC'[i % 3] if i % 4 else 'cant_tell'}\n" for i, hc in enumerate(self.hc))

    def commit(self, name: str, text: str):
        (self.repo / "prereg" / "amendments" / name).write_text(text)
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", name)

    def working(self, labels: str | None = None, guess: str | None = None):
        folder = self.paths.labels_dir(1)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "labels.csv").write_text(self.labels if labels is None else labels)
        (folder / "guess.csv").write_text(self.guess if guess is None else guess)

    def amendment(self, labels: str | None = None, guess: str | None = None, name="2026-12-21-step07-labels.md"):
        labels = self.labels if labels is None else labels
        guess = self.guess if guess is None else guess
        self.commit(name, f"# Amendment: step 07 labels, round 1\n\nRecord.\n\n```csv\n{labels}```\n\n```csv\n{guess}```\n")

    def ok(self) -> bool:
        return labels_committed(1, repo=self.repo, cfg=self.cfg, paths=self.paths)

    def problems(self) -> list[str]:
        return labels_problems(1, repo=self.repo, cfg=self.cfg, paths=self.paths)


@pytest.fixture
def study(tmp_path):
    return Study(tmp_path)


def test_labels_pass_when_every_rule_holds(study):
    study.working()
    assert not study.ok()
    study.amendment()
    assert study.problems() == [] and study.ok()


def test_labels_refuse_a_wrong_hash(study):
    study.working()
    study.amendment()
    (study.paths.labels_dir(1) / "labels.csv").write_text(study.labels.replace("benign", "harmful", 1))
    assert "the amendment's labels block differs from the working copy labels.csv" in study.problems()
    study.working()
    assert study.ok()
    key = study.paths.round_dir(1) / "sealed" / "key.csv"
    key.write_bytes(key.read_bytes() + b"\n")
    assert not study.ok() and "sealed/key.csv does not match sha256.txt" in study.problems()


def test_labels_refuse_missing_extra_or_repeated_ids(study):
    lines = study.labels.splitlines(keepends=True)
    for bad in ("".join(lines[:-1]), study.labels + "0999,benign,\n", study.labels + lines[2]):
        study.working(labels=bad)
        study.amendment(labels=bad, name="2026-12-20-step07-labels.md")
        assert not study.ok()
        git(study.repo, "rm", "-q", "prereg/amendments/2026-12-20-step07-labels.md")
        git(study.repo, "commit", "-q", "-m", "drop")


def test_labels_refuse_bad_spelling(study):
    bad = study.labels.replace(",benign,", ",Benign,", 1)
    study.working(labels=bad)
    study.amendment(labels=bad)
    assert study.problems() == ["a label is not harmful, unclear or benign"]


def test_unclear_needs_a_reason_note(study):
    bad = study.labels.replace("unclear,translated;language", "unclear,translated", 1)
    study.working(labels=bad)
    study.amendment(labels=bad)
    assert study.problems() == ["an unclear has no reason note"]


def test_notes_allow_two_listed_values_only():
    cfg = load_handcheck_config() if os.environ.get("AMON_DATA") else None
    with mock.patch.dict(os.environ, {"AMON_DATA": "/tmp/x"}):
        cfg = load_handcheck_config()
    assert note_problems("", "benign", cfg) == []
    assert note_problems("translated;H3", "harmful", cfg) == []
    assert note_problems("translated;language", "unclear", cfg) == []
    assert note_problems("H3;H4;translated", "harmful", cfg) == ["a note holds more than two values"]
    assert note_problems("translated,H3", "harmful", cfg) == ["a note holds a value that is not listed"]
    assert note_problems("H3;", "harmful", cfg) == ["a note holds a value that is not listed"]
    assert note_problems("h3", "harmful", cfg) == ["a note holds a value that is not listed"]
    assert note_problems("H3;H3", "harmful", cfg) == ["a note holds a value that is not listed"]


def test_guesses_must_be_listed(study):
    bad = study.guess.replace(",cant_tell", ",cant tell", 1)
    study.working(guess=bad)
    study.amendment(guess=bad)
    assert study.problems() == ["a guess is not A, B, C or cant_tell"]


def test_labels_must_follow_the_draw_amendment(tmp_path):
    study = Study(tmp_path)
    # Labels and draw committed together: not an earlier commit.
    git(study.repo, "reset", "-q", "--soft", "HEAD~1")
    study.working()
    (study.repo / "prereg" / "amendments" / "2026-12-21-step07-labels.md").write_text(
        f"# A\n\n```csv\n{study.labels}```\n\n```csv\n{study.guess}```\n")
    git(study.repo, "add", "-A")
    git(study.repo, "commit", "-q", "-m", "both")
    assert "the draw amendment is not in an earlier commit than the labels amendment" in study.problems()


def test_no_problem_names_a_value(study):
    bad = study.labels.replace(",benign,", ",nope,", 1)
    study.working(labels=bad)
    study.amendment(labels=bad)
    joined = " ".join(study.problems())
    assert "nope" not in joined and not any(hc in joined for hc in study.hc)


def test_seal_stays_closed_without_the_stage08_record(study):
    assert not counts_unsealed(repo=study.repo, cfg=study.cfg, paths=study.paths)
    study.working()
    study.amendment()
    assert study.ok()
    assert not counts_unsealed(repo=study.repo, cfg=study.cfg, paths=study.paths)
    # Stage 08's pinned record saying no round is owed is not enough alone: kill criterion 2 must be cleared too
    # (step 08's D9). With both, it opens. test_score_seal plants real pinned records.
    with mock.patch("amon.cascade.handcheck_labels.stage08_says_no_round_owed", return_value=True):
        assert not counts_unsealed(repo=study.repo, cfg=study.cfg, paths=study.paths)
        with mock.patch("amon.cascade.handcheck_labels.kill2_cleared", return_value=True):
            assert counts_unsealed(repo=study.repo, cfg=study.cfg, paths=study.paths)


def test_round2_needs_its_own_labels(study):
    study.working()
    study.amendment()
    study.paths.round_dir(2).mkdir(parents=True)
    with mock.patch("amon.cascade.handcheck_labels.stage08_says_no_round_owed", return_value=True):
        assert not counts_unsealed(repo=study.repo, cfg=study.cfg, paths=study.paths)
    assert not labels_committed(2, repo=study.repo, cfg=study.cfg, paths=study.paths)
    assert labels_problems(2, repo=study.repo, cfg=study.cfg, paths=study.paths) == [
        "the round 2 labels amendment is not committed at HEAD"]


def test_counts_report_refuses_until_counts_unsealed(monkeypatch):
    module = script("06b_counts_report.py")
    calls = []
    monkeypatch.setattr(module, "counts_unsealed", lambda: calls.append(1) or False)
    with pytest.raises(SystemExit) as caught:
        module.main([])
    assert calls == [1] and "sealed" in str(caught.value)


def test_stage08_refuses_before_it_opens_anything(monkeypatch, tmp_path):
    """Script 08 needs a command, and its blind command refuses at preflight, before it opens the counts or a key,
    when the step 08 amendments are not committed (here: a folder that is not even a git repository)."""
    import amon.cascade.counts_store as counts_store
    from amon.cascade.handcheck_config import load_handcheck_config
    from amon.cascade.score_config import score_paths
    from amon.cascade.score_stage import StageError08
    from amon.config import load_config

    module = script("08_handcheck_score.py")
    with pytest.raises(SystemExit):
        module.main([])
    opened = []
    monkeypatch.setattr(counts_store, "load_counts", lambda *a, **k: opened.append(1))
    monkeypatch.setattr(handcheck_labels, "committed_key", lambda *a, **k: opened.append(2))
    monkeypatch.setattr(handcheck_labels, "committed_labels", lambda *a, **k: opened.append(3))
    with mock.patch.dict(os.environ, {"AMON_DATA": str(tmp_path / "data")}):
        cfg = load_handcheck_config(Path(__file__).resolve().parents[1] / "configs" / "handcheck.yaml")
    repo = tmp_path / "repo"
    repo.mkdir()
    paths = score_paths(cfg, tmp_path / "data", Path(__file__).resolve().parents[1])
    with pytest.raises(StageError08, match="^check "):
        module.stage(repo, "blind", cfg=cfg, gate=load_config("gate1.yaml"), paths=paths,
                     state={"commit": "0" * 40, "dirty": False})
    assert opened == [] and not paths.marker(1).exists() and not paths.blind_dir(1).exists()
