"""The step 04 reader on a fixture cache in step 02's layout."""

import json

import numpy as np
import pandas as pd
import pytest

from amon.guard import GuardError
from amon.probe.data import FIT, LOGITS, CacheError, LayerSource, float64_blocks
from probe_fixture import HIDDEN, LAYERS, build, build_cache, reader, write_hash_list


@pytest.fixture
def fx(tmp_path):
    return build_cache(build(tmp_path))


def test_reader_reads_the_cache(fx):
    read = reader(fx)
    ids = read.ids("train")
    source = LayerSource(read, "train", LAYERS)
    assert len(source) == 5 and source[2].shape == (len(ids), HIDDEN) and source[2].dtype == np.float16
    table = read.table("train", ["label", "group", "group_id"])
    assert table["item_id"].tolist() == ids and list(table.columns) == ["item_id", "label", "group", "group_id"]
    assert len(read.token_counts("tune")) == len(read.ids("tune"))
    assert {entry["purpose"] for entry in read.reads} == {FIT}
    assert set(read.hashed) == {"train/meta.parquet", "train/last_L16.npy", "tune/meta.parquet"}


def test_reader_refuses_changed_byte(fx):
    path = fx.cache / "train" / "last_L16.npy"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    read = reader(fx)
    read.vectors("train", 12, FIT)
    with pytest.raises(CacheError, match="train/last_L16.npy does not match"):
        read.vectors("train", 16, FIT)
    listing = fx.cache / "sha256.txt"
    listing.write_text(listing.read_text().replace("train/last_L08.npy", "train/last_L09.npy"))
    with pytest.raises(CacheError, match="step 02 recorded"):
        reader(fx)


def test_reader_refuses_meta_order_mismatch(fx):
    path = fx.cache / "trainval" / "meta.parquet"
    pd.read_parquet(path).iloc[::-1].to_parquet(path, index=False)
    read = reader(fx, list_sha256=write_hash_list(fx.cache))
    read.vectors("train", 16, FIT)
    with pytest.raises(CacheError, match="trainval/meta.parquet is not in .ids order"):
        read.vectors("trainval", 16, FIT)


def test_reader_refuses_wrong_shape_or_dtype(fx):
    np.save(fx.cache / "train" / "last_L16.npy", np.zeros((3, HIDDEN), dtype=np.float16))
    np.save(fx.cache / "train" / "last_L20.npy", np.zeros((120, HIDDEN), dtype=np.float32))
    read = reader(fx, list_sha256=write_hash_list(fx.cache))
    for layer in (16, 20):
        with pytest.raises(CacheError, match="expected float16"):
            read.vectors("train", layer, FIT)


def test_reader_refuses_split_hash_mismatch(fx):
    changed = {**fx.memo, "splits": {**fx.memo["splits"], "heldout_B": "0" * 64}}
    with pytest.raises(CacheError, match="heldout_B.ids: the cache manifest's hash differs"):
        reader(fx, memo=changed)
    path = fx.processed / "splits" / "tune.ids"
    path.write_text("".join(reversed(path.read_text().splitlines(keepends=True))))
    with pytest.raises(CacheError, match="tune.ids: processed/splits differs"):
        reader(fx)


def test_reader_refuses_failed_verify(fx):
    path = fx.cache / "verify" / "report.json"
    report = json.loads(path.read_text())
    report["checks"][4]["pass"] = False
    path.write_text(json.dumps(report))
    with pytest.raises(CacheError, match="failed \\['agreement'\\]"):
        reader(fx)
    report["checks"][4]["pass"] = True
    path.write_text(json.dumps({**report, "checks": report["checks"][:11]}))
    with pytest.raises(CacheError, match="11 checks"):
        reader(fx)


def test_turn_reader_aligns_with_turns_parquet(fx):
    read = reader(fx)
    turns, vectors, rows = read.turns(), read.turn_vectors(16), read.vectors("heldout_A2", 16, LOGITS)
    assert len(turns) == len(vectors) == 9
    final = turns["kind"] == "final"
    assert np.array_equal(vectors[final.to_numpy()], rows[turns.loc[final, "ids_row"]])
    path = fx.cache / "heldout_A2" / "turns" / "turns.parquet"
    frame = pd.read_parquet(path)
    frame.loc[0, "ids_row"] = 1
    frame.to_parquet(path, index=False)
    with pytest.raises(CacheError, match="does not match its ids_row"):
        reader(fx, list_sha256=write_hash_list(fx.cache)).turn_vectors(16)


def test_reader_reads_splits_from_ids_files(fx):
    """The sidecar rows carry role tune in items.parquet, and must not reach tune."""
    items = pd.read_parquet(fx.processed / "items.parquet")
    assert (items["role"] == "tune").sum() == fx.size["tune"] + 3
    read = reader(fx)
    table = read.table("tune", ["cell", "status"])
    assert len(table) == fx.size["tune"] == len(read.vectors("tune", 16, FIT))
    assert set(table["status"]) == {"kept"}


def test_reader_goes_through_the_guard(fx):
    read = reader(fx)
    for split in ("heldout_A1", "diag_A1_twin", "sidecar_removed"):
        for call in (lambda: read.table(split, ["label"]), lambda: read.vectors(split, 16, FIT), lambda: read.token_counts(split)):
            with pytest.raises(GuardError):
                call()
        assert len(read.vectors(split, 16, LOGITS)) == fx.size[split]
    assert {entry["purpose"] for entry in read.reads} == {LOGITS}
    with pytest.raises(GuardError):
        read.table("train", ["messages"])


def test_blocks_cast_float16_to_float64_exactly():
    everything = np.arange(2**16, dtype=np.uint16).view(np.float16)
    finite = everything[np.isfinite(everything)]
    matrix = finite[: len(finite) // 8 * 8].reshape(-1, 8)
    blocks = list(float64_blocks(matrix, 1000))
    joined = np.concatenate(blocks)
    assert joined.dtype == np.float64 and {len(b) for b in blocks[:-1]} == {1000}
    assert all(float(a) == b for a, b in zip(matrix.ravel()[::97], joined.ravel()[::97]))
    assert np.array_equal(joined.astype(np.float16).view(np.uint16), matrix.view(np.uint16))
