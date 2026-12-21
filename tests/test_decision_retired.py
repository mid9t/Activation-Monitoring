"""Step 09 T7: the old decision path is gone (I-72, I-79, I-70)."""

from __future__ import annotations

import inspect
import re

from decision_fixture import ROOT


def sources() -> dict[str, str]:
    return {p.relative_to(ROOT).as_posix(): p.read_text() for folder in ("src", "scripts") for p in (ROOT / folder).rglob("*.py")}


def test_old_decision_path_is_gone():
    from amon import decide, provenance
    from amon.cascade import headroom

    for module, names in ((provenance, ("prereg_matches_tag", "PreregError")), (headroom, ("discount", "shift_passes")),
                          (decide, ("condition_a_pass", "shift_passes"))):
        assert [n for n in names if hasattr(module, n)] == []
    assert "min_f" not in inspect.signature(decide.decide).parameters
    old = (r"import .*prereg_matches_tag|prereg_matches_tag\(", r"\bPreregError\b", r"headroom import .*(discount|shift_passes)",
           r'"gate1"\s*/\s*"decision\.json"', r'"gate1"\s*/\s*"handcheck"\s*/\s*"results\.json"')
    assert [(name, p) for name, text in sources().items() for p in old if re.search(p, text)] == []


def test_stage09_writes_no_swap_prompt():
    from amon.cascade.decision_config import step09_code

    assert [p.name for p in step09_code(ROOT) if re.search(r"swap_classifier|swap_prompt|amon\.llm", p.read_text())] == []
    assert [name for name, text in sources().items() if "swap_prompt_template" in text] == []


def test_makefile_has_decide_target():
    text = (ROOT / "Makefile").read_text()
    assert re.search(r"^decide:\n\t\$\(PY\) scripts/09_gate1_decide\.py decide$", text, re.M)
    assert " decide " in re.search(r"^\.PHONY:.*$", text, re.M).group() + " "
