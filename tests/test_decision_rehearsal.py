"""Step 09 T5 and T6: every rehearsal case, each on its own synthetic sandbox study with the real decide command."""

from __future__ import annotations

import pytest

from amon.cascade.decision_rehearsal import CASES, run_case
from decision_fixture import ROOT


@pytest.mark.parametrize("name", CASES)
def test_rehearsal_case(name, tmp_path):
    result = run_case(name, str(tmp_path), str(ROOT))
    assert result["pass"], result.get("problem")


def test_a_failing_case_is_reported(tmp_path, monkeypatch):
    def broken(work, repo):
        raise AssertionError("planted")

    monkeypatch.setitem(CASES, "broken", broken)
    result = run_case("broken", str(tmp_path), str(ROOT))
    assert result["pass"] is False and "planted" in result["problem"]
