"""Step 08 T5: the readers stage 07 and the seal consult (D3, D8, D9). Every record here is a real blind record written
by run_blind in a sandbox repo and pinned by a committed amendment drafted from its own draft. Synthetic only."""

from __future__ import annotations

import pytest

from amon.cascade import score_synthetic as syn
from amon.cascade.handcheck_labels import (DOUBT, counts_unsealed, kill2_cleared, latest_pinned, pinned_record,
                                           stage08_says_no_round_owed, stage08_tiebreak_shift, tiebreak_round_number)
from score_study import A_FLIPS, QUIET, blind, pin, study_with


def readers(study) -> dict:
    kw = {"repo": study.repo, "cfg": study.cfg}
    return {"no_round_owed": stage08_says_no_round_owed(study.hand, **kw),
            "shift": stage08_tiebreak_shift(study.hand, **kw),
            "round": tiebreak_round_number(study.hand, **kw),
            "kill2_cleared": kill2_cleared(study.hand, **kw),
            "unsealed": counts_unsealed(paths=study.hand, **kw)}


CLOSED = {"no_round_owed": False, "shift": None, "round": None, "kill2_cleared": False, "unsealed": False}


@pytest.fixture
def quiet(tmp_path):
    return study_with(tmp_path, QUIET, wrong=2)


# --- no record, or no pin ---------------------------------------------------------------------------------------------


def test_without_a_record_every_reader_answers_closed(quiet):
    assert latest_pinned(repo=quiet.repo, cfg=quiet.cfg, paths=quiet.hand) is None
    assert readers(quiet) == CLOSED


def test_an_unpinned_record_is_ignored(quiet):
    blind(quiet, 1)
    assert pinned_record(1, repo=quiet.repo, cfg=quiet.cfg, paths=quiet.hand) is None
    assert readers(quiet) == CLOSED


# --- a pinned record ---------------------------------------------------------------------------------------------------


def test_a_pinned_quiet_record_opens_the_seal(quiet):
    blind(quiet, 1)
    commit = pin(quiet, 1)
    record = pinned_record(1, repo=quiet.repo, cfg=quiet.cfg, paths=quiet.hand)
    assert record["pin_commit"] == commit and record["answer"] == {"kill_criterion_2_fires": False,
                                                                   "tiebreak_round_owed": False}
    assert readers(quiet) == {"no_round_owed": True, "shift": None, "round": None, "kill2_cleared": True,
                              "unsealed": True}


def test_a_record_that_no_longer_hashes_to_its_pin_is_doubt(quiet):
    blind(quiet, 1)
    pin(quiet, 1)
    answer = quiet.hand.root / "score" / "blind1" / "answer.json"
    answer.write_text(answer.read_text().replace("false", "false "))
    assert pinned_record(1, repo=quiet.repo, cfg=quiet.cfg, paths=quiet.hand) is DOUBT
    assert readers(quiet) == CLOSED


def test_two_pins_for_one_record_are_doubt(quiet):
    blind(quiet, 1)
    pin(quiet, 1, "2026-12-21")
    pin(quiet, 1, "2026-12-22")
    assert pinned_record(1, repo=quiet.repo, cfg=quiet.cfg, paths=quiet.hand) is DOUBT
    assert readers(quiet) == CLOSED


def test_a_pin_with_a_wrong_hash_is_doubt(quiet):
    blind(quiet, 1)
    text = (quiet.paths.reports_dir / "amendment_blind1_draft.md").read_text()
    digest = (quiet.hand.root / "score" / "blind1" / "sha256.txt").read_bytes()
    from hashlib import sha256

    assert sha256(digest).hexdigest() in text
    syn.amend(quiet.repo, "2026-12-21-step08-blind1.md", text.replace(sha256(digest).hexdigest(), "0" * 64))
    assert pinned_record(1, repo=quiet.repo, cfg=quiet.cfg, paths=quiet.hand) is DOUBT
    assert readers(quiet) == CLOSED


def test_labels_changed_after_the_record_close_the_seal(quiet):
    blind(quiet, 1)
    pin(quiet, 1)
    name = next(p for p in (quiet.repo / "prereg" / "amendments").iterdir() if p.name.endswith("step07-labels.md"))
    name.write_text(name.read_text() + "\n")
    syn.git(quiet.repo, "add", "-A")
    syn.git(quiet.repo, "commit", "-q", "-m", "labels touched")
    assert readers(quiet) == CLOSED


def test_a_round_drawn_after_the_record_closes_the_seal(quiet):
    blind(quiet, 1)
    pin(quiet, 1)
    syn.draw_round(quiet, 2, "C")
    assert readers(quiet) == CLOSED


def test_garbage_in_the_record_folder_never_raises(quiet):
    blind(quiet, 1)
    pin(quiet, 1)
    (quiet.hand.root / "score" / "blind1" / "sealed" / "score.json").write_text("{not json")
    assert readers(quiet) == CLOSED


# --- a flip: a round is owed --------------------------------------------------------------------------------------------


def test_a_flip_names_the_shift_and_round_2_and_keeps_the_seal(tmp_path):
    study = study_with(tmp_path, A_FLIPS, wrong=3)
    stop = blind(study, 1)
    assert stop["answer"] == {"kill_criterion_2_fires": False, "tiebreak_round_owed": True}
    pin(study, 1)
    assert readers(study) == {"no_round_owed": False, "shift": "A", "round": 2, "kill2_cleared": True,
                              "unsealed": False}
    # Once round 2 is drawn, no further draw is named until its labels and a new record are pinned.
    syn.draw_round(study, 2, "A")
    assert readers(study) == {**CLOSED, "kill2_cleared": False}


def test_the_latest_pinned_record_governs(tmp_path):
    study = study_with(tmp_path, A_FLIPS, wrong=3)
    blind(study, 1)
    pin(study, 1)
    syn.draw_round(study, 2, "A")
    syn.write_labels(study.hand, 2, study.cfg, study.repo, syn.mislabel_policy())
    syn.approve(study)
    stop = blind(study, 2)
    assert stop["answer"]["kill_criterion_2_fires"] is False
    pin(study, 2, "2026-12-23")
    latest = latest_pinned(repo=study.repo, cfg=study.cfg, paths=study.hand)
    assert latest["k"] == 2 and [int(n) for n in latest["inputs"]["rounds_covered"]] == [1, 2]
    owed = stop["answer"]["tiebreak_round_owed"]
    got = readers(study)
    assert got["no_round_owed"] is (not owed) and got["unsealed"] is (not owed)
    assert got["shift"] != "A"                                 # one round per shift at most


# --- kill criterion 2 and its exits (D9) ---------------------------------------------------------------------------------


@pytest.fixture
def killed(tmp_path):
    study = study_with(tmp_path, QUIET, wrong=16)
    stop = blind(study, 1)
    assert stop["answer"] == {"kill_criterion_2_fires": True, "tiebreak_round_owed": False}
    pin(study, 1)
    return study


def test_kill_criterion_2_keeps_the_seal_and_owes_no_round(killed):
    assert readers(killed) == {"no_round_owed": True, "shift": None, "round": None, "kill2_cleared": False,
                               "unsealed": False}


@pytest.mark.parametrize("name", ["relabel-route", "kill2-decision"])
def test_one_exit_committed_after_the_pin_opens_the_seal(killed, name):
    syn.amend(killed.repo, f"2026-12-22-{name}.md", "# Amendment: exit\n")
    assert readers(killed)["kill2_cleared"] and readers(killed)["unsealed"]


def test_two_exits_or_an_exit_in_the_pin_commit_do_not_open_it(killed, tmp_path):
    syn.amend(killed.repo, "2026-12-22-relabel-route.md", "# Amendment: exit\n")
    syn.amend(killed.repo, "2026-12-23-kill2-decision.md", "# Amendment: exit\n")
    assert readers(killed)["kill2_cleared"] is False and readers(killed)["unsealed"] is False

    other = study_with(tmp_path / "second", QUIET, wrong=16)
    blind(other, 1)
    text = (other.paths.reports_dir / "amendment_blind1_draft.md").read_text()
    amendments = other.repo / "prereg" / "amendments"
    (amendments / "2026-12-21-step08-blind1.md").write_text(text)
    (amendments / "2026-12-21-kill2-decision.md").write_text("# Amendment: exit\n")
    syn.git(other.repo, "add", "-A")
    syn.git(other.repo, "commit", "-q", "-m", "pin and exit together")
    assert readers(other)["kill2_cleared"] is False and readers(other)["unsealed"] is False
