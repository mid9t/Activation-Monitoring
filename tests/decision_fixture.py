"""Step 09 test helper: copy a built sandbox study so each test may change its own. Synthetic only."""

from __future__ import annotations

import copy
import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

from amon.cascade.decision_config import decision_paths

ROOT = Path(__file__).resolve().parents[1]


def clone(study, work: Path):
    """The study's repo and data root under `work`, with every path moved there."""
    old, new = study.data.parent, Path(work)
    shutil.copytree(old, new)

    def moved(path):
        return new / Path(path).relative_to(old)

    hand = dataclasses.replace(study.hand, **{f.name: moved(getattr(study.hand, f.name)) for f in dataclasses.fields(study.hand)})
    hand_cfg = json.loads(json.dumps(study.hand_cfg, default=str).replace(str(old), str(new)))
    for key in ("draw", "labels"):                       # json turned the round numbers into text
        hand_cfg["amendments"][key] = {int(k): v for k, v in hand_cfg["amendments"][key].items()}
    hand_cfg["score"]["rounds"] = {int(k): v for k, v in hand_cfg["score"]["rounds"].items()}
    cfg = copy.deepcopy(study.cfg)
    out = SimpleNamespace(repo=moved(study.repo), data=moved(study.data), hand=hand, hand_cfg=hand_cfg, cfg=cfg,
                          gate=copy.deepcopy(study.gate))
    out.paths = decision_paths(cfg, out.data, out.repo, hand)
    return out
