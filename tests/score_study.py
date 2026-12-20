"""Step 08 test helper: a sandbox study up to a pinned blind record, through the real stage code. Synthetic only."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

from amon.cascade import score_stage
from amon.cascade import score_synthetic as syn
from amon.cascade.score_seal import Sink08
from amon.cascade.score_stage import run_blind
from amon.config import load_config

ROOT = Path(__file__).resolve().parents[1]
GATE = load_config("gate1.yaml")
PASS, FLIP = (1000, 0, 1000), (240, 10, 500)
QUIET = {"A": PASS, "B": PASS, "C": PASS}
A_FLIPS = {"A": FLIP, "B": PASS, "C": PASS}


def cfg():
    import score_fixture

    return score_fixture.cfg()


def twin_inline(spec, folder):
    """The second process, run in this process."""
    folder.mkdir(parents=True)
    (folder / "spec.pkl").write_bytes(pickle.dumps(spec))
    score_stage.twin_main(str(folder / "spec.pkl"), str(folder / "out"))
    return json.loads((folder / "out" / "facts.json").read_text())


def study_with(tmp_path, counts, wrong: int, *, unclear: int = 0, extra_counts: dict | None = None):
    """Round 1 drawn and labelled, with `wrong` memo F rows whose label differs from the dataset's and `unclear` memo
    U rows labelled unclear, and step 08's rehearsal approved."""
    study = syn.build_study(tmp_path, ROOT, cfg(), counts, extra_counts=extra_counts)
    ids = syn.first_ids(study.hand, 1, part="memo", stratum="F", shift=None, count=wrong)
    unclear_ids = syn.first_ids(study.hand, 1, part="memo", stratum="U", shift=None, count=unclear) if unclear else set()
    syn.write_labels(study.hand, 1, study.cfg, study.repo, syn.mislabel_policy(wrong=ids, unclear=unclear_ids))
    syn.approve(study)
    return study


def blind(study, k: int) -> dict:
    stop = run_blind(repo=study.repo, paths=study.paths, cfg=study.cfg, gate=GATE, state=syn.state(study),
                     sink=Sink08(None, echo=None), twin=twin_inline)
    assert stop["pass"]
    return stop


def pin(study, k: int, date: str = "2026-12-21") -> str:
    """What Ryu does after STOP Z<k>: commit the pin amendment drafted beside the stop file."""
    text = (study.paths.reports_dir / f"amendment_blind{k}_draft.md").read_text()
    return syn.amend(study.repo, f"{date}-step08-blind{k}.md", text)


def unsealed(tmp_path, counts=None, wrong: int = 2, **kw):
    """A quiet study with blind1 pinned: counts_unsealed() holds."""
    study = study_with(tmp_path, counts or QUIET, wrong, **kw)
    blind(study, 1)
    pin(study, 1)
    return study
