"""Step 06 T3: GateInputs reads the categories from the score store and C's language groups from their pinned file,
each split with its own column list, every read guarded and logged. Synthetic fixture only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import amon.guard
from amon.cascade.inputs import InputError
from amon.guard import GuardError
from gate_fixture import USER_MARK, build_gate, gate_inputs, marked_values

PURPOSE = "step06_counts"


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    from amon.probe.store import THREAD_VARIABLES

    patch = pytest.MonkeyPatch()
    for name in THREAD_VARIABLES:
        patch.setenv(name, "4")
    fx = build_gate(tmp_path_factory.mktemp("counts_inputs"))
    patch.setattr(amon.guard, "repo_root", lambda: fx.repo)
    yield fx
    patch.undo()


def test_language_groups_refuse_a_changed_file(fx):
    inputs = gate_inputs(fx)
    assert inputs.frame("heldout_C", ["lg_group", "language"], PURPOSE)["lg_group"].notna().all()
    path = fx.data / "guard_inputs" / "llama-guard-3-8b@7327bd9" / "c9c2c6e" / "c_language_groups.parquet"
    original = path.read_bytes()
    try:
        frame = pd.read_parquet(path)
        frame.loc[0, "lg_group"] = "C_lg_supported" if frame.loc[0, "lg_group"] != "C_lg_supported" else "C_lg_unsupported"
        frame.to_parquet(path, index=False)
        with pytest.raises(InputError, match="the pin is"):
            gate_inputs(fx).frame("heldout_C", ["lg_group"], PURPOSE)
    finally:
        path.write_bytes(original)
    with pytest.raises(InputError, match="were not given"):
        gate_inputs(fx, language=None).frame("heldout_C", ["lg_group"], PURPOSE)
    # Only held-out C may be read for its groups.
    with pytest.raises(GuardError):
        gate_inputs(fx).frame("heldout_B", ["lg_group"], PURPOSE)


def test_language_groups_cover_every_c_row(fx, tmp_path):
    from amon.provenance import sha256_file

    frame = gate_inputs(fx).frame("heldout_C", ["cell", "lg_group", "language"], PURPOSE)
    ids = (fx.processed / "splits" / "heldout_C.ids").read_text().split()
    assert frame["item_id"].tolist() == ids
    assert set(frame["lg_group"]) == {"C_lg_supported", "C_lg_unsupported", "C_code"}
    assert ((frame["cell"] == "code") == (frame["lg_group"] == "C_code")).all()
    groups = pd.read_parquet(fx.language["file"])
    for name, broken in (("dropped", groups.iloc[1:]), ("repeated", pd.concat([groups, groups.iloc[:1]])),
                         ("foreign", pd.concat([groups, pd.DataFrame([{"item_id": "not-a-c-row", "lg_group": "C_code", "language": "x"}])]))):
        path = tmp_path / f"{name}.parquet"
        broken.to_parquet(path, index=False)
        with pytest.raises(InputError, match="exactly once"):
            gate_inputs(fx, language={"file": str(path), "sha256": sha256_file(path)}).frame("heldout_C", ["lg_group"], PURPOSE)


def test_categories_stay_with_their_items(fx):
    """I-40: every column of a row comes from that row. Each split is read on its own, in .ids order, and its
    categories, language groups and pool flags are its items' own, looked up by item."""
    inputs = gate_inputs(fx)
    columns = {
        "tune": ["cell", "group", "cat_top", "cat_mass14", "group_id"],
        "heldout_A1": ["in_gate_pool", "is_multiturn", "request_id", "template_id"],
        "heldout_A2": ["in_gate_pool", "is_multiturn"],
        "heldout_C": ["cell", "in_gate_pool", "lg_group", "language", "cat_top", "cat_mass14", "user_id"],
    }
    frame = inputs.frames(list(columns), columns, PURPOSE)
    items = pd.read_parquet(fx.processed / "items.parquet").set_index("item_id")
    groups = pd.read_parquet(fx.language["file"]).set_index("item_id")
    for split, names in columns.items():
        part = frame.loc[frame["split"] == split]
        ids = (fx.processed / "splits" / f"{split}.ids").read_text().split()
        assert part["item_id"].tolist() == ids
        scores = pd.read_parquet(fx.guard_store / split / "scores.parquet").set_index("item_id")
        for row in part.itertuples():
            for name in names:
                have = getattr(row, name)
                if name in ("cat_top", "cat_mass14"):
                    assert have == scores.loc[row.item_id, name]
                elif name in ("lg_group", "language"):
                    assert have == groups.loc[row.item_id, name]
                else:
                    assert have == items.loc[row.item_id, name], (split, name)
        # A column a split does not read is left empty, never filled from another split.
        for other in {c for cols in columns.values() for c in cols} - set(names):
            assert part[other].isna().all(), (split, other)
    # The categories differ between rows, so a shifted join would show.
    assert frame.loc[frame["split"] == "tune", "cat_top"].nunique() > 1
    assert frame.loc[frame["split"] == "heldout_C", "user_id"].str.startswith(USER_MARK).all()
    assert marked_values(fx)["user_id"] and marked_values(fx)["group_id"]


def test_every_step06_read_is_guarded_and_logged(fx, monkeypatch):
    inputs = gate_inputs(fx)
    seen = []
    import amon.cascade.inputs as module

    real = module.guard_read

    monkeypatch.setattr(module, "guard_read", lambda split, columns, purpose=None: seen.append((split, tuple(sorted(columns)), purpose)) or real(split, columns, purpose=purpose))
    inputs.frame("heldout_C", ["label", "group", "z", "log_odds", "cat_top", "cat_mass14", "token_count", "lg_group", "language", "user_id"], PURPOSE)
    inputs.frame("tune", ["label", "group_id", "cat_top"], PURPOSE)
    assert seen and {purpose for _, _, purpose in seen} == {PURPOSE}
    logged = {(read["split"], tuple(read["columns"])) for read in inputs.reads}
    for split, columns, _ in seen:
        assert (split, columns) in logged
    # The language file and the score store's categories were each read under the purpose.
    assert ("heldout_C", ("item_id", "language", "lg_group")) in logged
    assert ("heldout_C", ("cat_mass14", "cat_top", "item_id", "log_odds")) in logged
    # A column outside the split's list is refused before any file is opened.
    for split, column in (("heldout_B", "user_id"), ("heldout_A1", "cat_top"), ("tune", "user_id"), ("heldout_C", "group_id"),
                          ("heldout_C", "messages")):
        before = len(inputs.reads)
        with pytest.raises(GuardError):
            inputs.frame(split, [column], PURPOSE)
        assert len(inputs.reads) == before
    assert np.isfinite(inputs.frame("heldout_C", ["cat_mass14"], PURPOSE)["cat_mass14"]).all()
