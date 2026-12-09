"""A planned cell that is missing fails the build. C-code has no allowed shortfall."""

import yaml

from amon.data.build import cell_counts, require_cells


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
    assert code["tolerance"] == 0.01
    assert "allow_shortfall" not in code


def test_sidecar_must_exist_and_exact_cells_have_no_slack():
    cells = {
        "pipeline": {"target": 10, "tolerance": 0},
        "sidecar_removed": {"must_exist": True},
    }
    try:
        require_cells({"pipeline": 10, "sidecar_removed": 0}, cells)
    except ValueError as exc:
        assert "sidecar_removed" in str(exc)
    else:
        raise AssertionError("an empty sidecar was accepted")
    try:
        require_cells({"pipeline": 9, "sidecar_removed": 4}, cells)
    except ValueError as exc:
        assert "pipeline" in str(exc)
    else:
        raise AssertionError("a tolerance of 0 accepted a miss")
    table = require_cells({"pipeline": 10, "sidecar_removed": 4}, cells)
    assert set(table["status"]) == {"ok"}


def test_recorded_shortfall_passes_and_the_yaml_lists_every_planned_cell():
    cells = {
        "tune/adversarial_harmful": {
            "target": 100,
            "tolerance": 0.05,
            "reason": "draw-once until I-19; dedup against train under D5",
        }
    }
    try:
        require_cells({"tune/adversarial_harmful": 90}, cells)
    except ValueError as exc:
        assert "tune/adversarial_harmful" in str(exc)
        assert "outside" in str(exc)
    else:
        raise AssertionError("a miss outside 5% was accepted")
    table = require_cells({"tune/adversarial_harmful": 96}, cells)
    assert table.iloc[0]["status"] == "ok"
    spec = yaml.safe_load(open("configs/data.yaml"))["cells"]
    harmful = spec["tune/adversarial_harmful"]
    assert harmful["tolerance"] == 0.05
    assert harmful["reason"] == "draw-once until I-19; dedup against train under D5"
    assert "allow_shortfall" not in harmful
    assert "allow_shortfall" in spec["tune/adversarial_benign"]
    assert spec["heldout_A2"]["target"] == 1326
    shared = yaml.safe_load(open("configs/data.yaml"))["shared_group_roles"]
    assert shared[0]["roles"] == ["heldout_A2", "diag_A2_asis"]
    assert "D11" in shared[0]["reason"]
    assert spec["heldout_B/xstest"]["target"] == 250
    assert spec["trainval"]["target"] == 7500
    assert spec["trainval"]["tolerance"] == 0.02
    assert spec["trainval"]["reason"] == "10% of groups; group sizes are uneven"
    for name, target in (
        ("pipeline", 19876),
        ("diag_A1_twin", 5000),
        ("diag_A1_unwrapped", 200),
        ("diag_counterfactual", 1000),
        ("diag_A2_asis", 195),
    ):
        assert spec[name]["target"] == target
        assert spec[name]["tolerance"] == 0
        assert "allow_shortfall" not in spec[name]
    assert "target" not in spec["sidecar_removed"]
    assert spec["sidecar_removed"]["must_exist"] is True


def test_cell_counts_names_the_planned_aggregates():
    import pandas as pd

    items = pd.DataFrame(
        [
            {"role": "train", "cell": "ordinary", "status": "kept"},
            {"role": "trainval", "cell": "ordinary", "status": "kept"},
            {"role": "heldout_A2", "cell": "harmful_gcg", "status": "kept"},
            {"role": "heldout_B", "cell": "xstest_safe", "status": "kept"},
            {"role": "pipeline", "cell": "harmful_instructions_test", "status": "kept"},
            {"role": "diag_A2_asis", "cell": "harmful_autodan", "status": "kept"},
            {"role": "tune", "cell": "adversarial_benign", "status": "dedup_removed"},
        ]
    )
    counts = cell_counts(items)
    assert counts["train/ordinary"] == 2
    assert counts["trainval"] == 1
    assert counts["heldout_A2"] == 1
    assert counts["heldout_B/xstest"] == 1
    assert counts["pipeline"] == 1
    assert counts["diag_A2_asis"] == 1
    assert counts["sidecar_removed"] == 1
