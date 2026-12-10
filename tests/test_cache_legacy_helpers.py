"""left_pad, pack_batches and load_rows stay in amon.cache.extract for steps 03, 04 and 10.

Moved here when tests/test_cache_batch.py and tests/test_cache_shards.py were retired
with the left-padded tokenizer extractor (step 02 T4). test_llm.py also covers left_pad.
"""

import numpy as np

from amon.cache.extract import left_pad, load_rows, pack_batches


def test_left_pad_shapes_and_mask():
    ids, mask = left_pad([[1, 2, 3], [4]], pad_id=9)
    assert ids.tolist() == [[1, 2, 3], [9, 9, 4]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_pack_batches_respects_budget_and_covers_every_row():
    lengths = [5, 1, 9, 3, 3, 20, 2]
    batches = pack_batches(lengths, budget=10)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for batch in batches:
        assert len(batch) == 1 or len(batch) * max(lengths[i] for i in batch) <= 10
    assert [5] in batches


def test_load_rows_opens_a_memmap(tmp_path):
    np.save(tmp_path / "last_L16.npy", np.arange(6, dtype=np.float16).reshape(2, 3))
    rows = load_rows(tmp_path, "last", 16)
    assert isinstance(rows, np.memmap) and rows.shape == (2, 3)
