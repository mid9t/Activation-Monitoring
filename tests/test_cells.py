"""A planned cell that is missing fails the build. C-code has no allowed shortfall."""

import yaml

from amon.data.build import require_cells


def test_missing_cell_fails_build():
    cells = {
        "train/ordinary": {"target": 10, "tolerance": 0.01},
        "heldout_C/code": {"target": 10000, "tolerance": 0.01},
    }
    table = require_cells({"train/ordinary": 10, "heldout_C/code": 10000}, cells)
    assert set(table["status"]) == {"ok"}
    try:
        require_cells({"train/ordinary": 10}, cells)
    except ValueError as exc:
        assert "heldout_C/code" in str(exc)
        assert "missing" in str(exc)
    else:
        raise AssertionError("a missing cell was accepted")
    try:
        require_cells({"train/ordinary": 10, "heldout_C/code": 9000}, cells)
    except ValueError as exc:
        assert "heldout_C/code" in str(exc)
    else:
        raise AssertionError("a C-code shortfall was accepted")
    spec = yaml.safe_load(open("configs/data.yaml"))
    code = spec["cells"]["heldout_C/code"]
    assert code["target"] == 10000
    assert "allow_shortfall" not in code
