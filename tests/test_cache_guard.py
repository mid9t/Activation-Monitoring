"""Step 02's held-out reads go through guard_read with purpose step02_cache, and
read exactly these columns per file for every held-out split."""

import pytest

import amon.cache.reads as reads
from cache_fixture import build, cfg_for, run_mac
from amon.guard import ALLOWED_HELD_OUT, GuardError, guard_read

EXPECTED_HELD_OUT_READS = {
    "items.parquet": ("item_id", "cell", "is_multiturn", "turn_read_positions"),
    "tokens.parquet": ("item_id", "token_count", "last5_ids"),
    "cache_inputs.parquet": (
        "split", "row", "item_id", "offset", "token_count", "last5", "is_multiturn",
        "read_positions", "prefix_lengths", "reading_kinds", "long_context",
    ),
    "meta.parquet": ("item_id", "token_count"),
    "turns.parquet": (
        "reading_row", "item_id", "ids_row", "turn", "n_turns", "position", "prefix_len", "kind", "long_context",
    ),
}
PER_SPLIT = {
    "heldout_A2": set(EXPECTED_HELD_OUT_READS),
    "heldout_B": set(EXPECTED_HELD_OUT_READS) - {"turns.parquet"},
}


def test_step02_purpose_is_a_closed_set():
    guard_read("heldout_A2", ["item_id", "is_multiturn", "turn_read_positions", "token_count", "last5_ids"], purpose="step02_cache")
    for banned in ("label", "messages", "log_odds", "z"):
        with pytest.raises(GuardError):
            guard_read("heldout_A2", ["item_id", banned], purpose="step02_cache")
    with pytest.raises(GuardError):
        guard_read("heldout_A2", ["is_multiturn"])
    with pytest.raises(GuardError, match="unknown read purpose"):
        guard_read("heldout_A2", ["item_id"], purpose="anything")
    assert "is_multiturn" not in ALLOWED_HELD_OUT and "turn_read_positions" not in ALLOWED_HELD_OUT


def test_step02_reads_exact_columns_per_held_out_split(tmp_path, monkeypatch):
    monkeypatch.delenv("AMON_GIT_COMMIT", raising=False)
    monkeypatch.delenv("AMON_GIT_DIRTY", raising=False)
    fx = build(tmp_path)
    seen = []
    real = reads.guard_read

    def record(split, columns, purpose=None):
        seen.append((split, tuple(columns), purpose))
        return real(split, columns, purpose=purpose)

    monkeypatch.setattr(reads, "guard_read", record)
    real_read = reads.pd.read_parquet
    files = []

    def read_parquet(path, columns=None, **kw):
        files.append((str(path).rsplit("/", 1)[-1], tuple(columns) if columns else None))
        return real_read(path, columns=columns, **kw)

    monkeypatch.setattr(reads.pd, "read_parquet", read_parquet)
    run_mac(fx)
    monkeypatch.setenv("AMON_GIT_COMMIT", "c" * 40)
    monkeypatch.setenv("AMON_GIT_DIRTY", "0")
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("s02", Path(__file__).resolve().parents[1] / "scripts" / "02_cache_activations.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    script.run_local(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=fx.data / "cache" / "g",
                     data_root=fx.data, cfg=cfg_for(fx.data))
    held_out = {"heldout_A2", "heldout_B"}
    assert {split for split, _, _ in seen} == held_out
    assert all(purpose == "step02_cache" for _, _, purpose in seen)
    for split in held_out:
        asked = {cols for s, cols, _ in seen if s == split}
        assert asked == {EXPECTED_HELD_OUT_READS[name] for name in PER_SPLIT[split]}, split
    for name, cols in files:
        assert cols == EXPECTED_HELD_OUT_READS[name], name
    assert {name for name, _ in files} == set(EXPECTED_HELD_OUT_READS)
