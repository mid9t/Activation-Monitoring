"""Step 08 T9: the old scoring path is gone, and the Makefile runs stage 08's blind check."""

from __future__ import annotations

import re
from pathlib import Path

import amon.handcheck

ROOT = Path(__file__).resolve().parents[1]


def test_old_scoring_path_is_gone():
    assert not hasattr(amon.handcheck, "score_handcheck") and not hasattr(amon.handcheck, "tie_break_flag")
    assert callable(amon.handcheck.key_sha256)
    for path in [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]:
        assert not re.search(r"\b(score_handcheck|tie_break_flag)\b", path.read_text()), path.name


def test_makefile_has_score_target():
    text = (ROOT / "Makefile").read_text()
    assert re.search(r"^\.PHONY:.*\bscore\b", text, re.M)
    assert re.search(r"^score:\n\t\$\(PY\) scripts/08_handcheck_score\.py blind$", text, re.M)
