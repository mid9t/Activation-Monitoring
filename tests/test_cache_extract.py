"""T4: the extractor on a 3-block random Llama, CPU, float32."""

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from amon.cache.extract import OverflowStop, cache_split, forward_reads, layer_name, truncate

LAYERS = [1, 2]
TAIL = [90, 91, 92, 93, 94]


def _model(blocks=3):
    config = LlamaConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=blocks,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=128,
        attn_implementation="sdpa",
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(config).eval()


def _rows_spec():
    rng = np.random.default_rng(1)

    def seg(n):
        return [int(x) for x in rng.integers(5, 89, size=n)] + TAIL

    single = [[1, *seg(k)] for k in (1, 4, 9, 2, 13, 6)]
    multi = [1, *seg(3), *seg(5), *seg(2)]
    reads = [i for i in range(4, len(multi)) if multi[i - 4 : i + 1] == TAIL]
    return single + [multi], [[] for _ in single] + [reads]


def _table(seqs, reads):
    offsets = np.cumsum([0] + [len(s) for s in seqs]).astype(np.int64)
    tokens = np.array([t for s in seqs for t in s], dtype=np.int32)
    kinds = [["within_request"] * (len(r) - 1) + ["final"] if r else [] for r in reads]
    rows = pd.DataFrame(
        {
            "row": np.arange(len(seqs)),
            "item_id": [f"i{i}" for i in range(len(seqs))],
            "token_count": [len(s) for s in seqs],
            "read_positions": reads,
            "prefix_lengths": [[p + 1 for p in r] for r in reads],
            "reading_kinds": kinds,
            "long_context": [[False] * len(r) for r in reads],
        }
    )
    return tokens, offsets, rows


def _base(blocks=3, keep=2):
    return truncate(_model(blocks), keep)


def test_batched_equals_single():
    base = _base()
    seqs, reads = _rows_spec()
    arrays = [np.array(s) for s in seqs]
    batched = forward_reads(base, arrays, reads, LAYERS)
    turn_at = 0
    for index, (seq, read) in enumerate(zip(arrays, reads)):
        alone = forward_reads(base, [seq], [read], LAYERS)
        for layer in LAYERS:
            for vector in ("last", "mean"):
                torch.testing.assert_close(batched[layer][vector][index], alone[layer][vector][0], rtol=1e-4, atol=1e-5)
            got = batched[layer]["turn"][turn_at : turn_at + len(read)]
            torch.testing.assert_close(got, alone[layer]["turn"], rtol=1e-4, atol=1e-5)
        turn_at += len(read)


def _manual_reads(hidden, seqs, reads):
    out = {"last": [], "mean": [], "turn": []}
    for b, (seq, read) in enumerate(zip(seqs, reads)):
        n = len(seq)
        out["last"].append(hidden[b, n - 1])
        out["mean"].append(hidden[b, 1:n].float().sum(0) / (n - 1))
        out["turn"].extend(hidden[b, p] for p in read)
    return {k: torch.stack(v) for k, v in out.items()}


def test_hooks_equal_hidden_states():
    full = _model(3)
    cut = truncate(copy.deepcopy(full), 2)
    seqs, reads = _rows_spec()
    arrays = [np.array(s) for s in seqs]
    from amon.cache.extract import right_pad

    ids, mask, positions = right_pad(arrays, 0)
    with torch.inference_mode():
        hs = full.model(input_ids=ids, attention_mask=mask, position_ids=positions, output_hidden_states=True).hidden_states
    got = forward_reads(cut, arrays, reads, LAYERS)
    for layer in LAYERS:
        want = _manual_reads(hs[layer], seqs, reads)
        assert torch.equal(got[layer]["last"], want["last"])
        assert torch.equal(got[layer]["turn"], want["turn"])
        torch.testing.assert_close(got[layer]["mean"], want["mean"], rtol=1e-6, atol=1e-6)


def test_truncated_last_entry_is_normed():
    """transformers 5.22.2: on a model cut to 2 blocks, hidden_states[-1] (= [2]) is
    the final norm applied to block 2's output, not block 2's output."""
    cut = truncate(_model(3), 2)
    ids = torch.tensor([[1, 5, 6, 7, 8, 9]])
    captured = {}
    handle = cut.layers[1].register_forward_hook(
        lambda m, i, o: captured.__setitem__("block2", (o[0] if isinstance(o, tuple) else o).clone())
    )
    with torch.inference_mode():
        hs = cut(input_ids=ids, output_hidden_states=True).hidden_states
    handle.remove()
    assert len(hs) == 3
    assert not torch.allclose(hs[-1], captured["block2"])
    torch.testing.assert_close(hs[-1], cut.norm(captured["block2"]))


def test_mean_excludes_bos():
    full = _model(3)
    cut = truncate(copy.deepcopy(full), 2)
    seq = np.array([1, 40, 41, 42, *TAIL])
    with torch.inference_mode():
        hs = full.model(input_ids=torch.as_tensor(seq[None]), output_hidden_states=True).hidden_states
    got = forward_reads(cut, [seq], [[]], LAYERS)
    for layer in LAYERS:
        without = hs[layer][0, 1:].mean(0)
        with_bos = hs[layer][0].mean(0)
        torch.testing.assert_close(got[layer]["mean"][0], without, rtol=1e-5, atol=1e-6)
        assert not torch.allclose(got[layer]["mean"][0], with_bos)


def _run(tmp, name, **kw):
    seqs, reads = _rows_spec()
    tokens, offsets, rows = _table(seqs, reads)
    out = tmp / name
    result = cache_split(_base(), tokens, offsets, rows, out, layers=LAYERS, budget=40, **kw)
    return out, result, rows


def test_final_turn_equals_last_token(tmp_path):
    out, result, rows = _run(tmp_path, "a")
    assert result["complete"] and result["readings"] == 3
    turns = pd.read_parquet(out / "turns" / "turns.parquet")
    assert turns["kind"].tolist() == ["within_request", "within_request", "final"]
    for layer in LAYERS:
        last = np.load(out / f"last_{layer_name(layer)}.npy")
        turn = np.load(out / "turns" / f"turn_{layer_name(layer)}.npy")
        assert turn.dtype == np.float16 and last.dtype == np.float16
        for _, reading in turns.loc[turns["kind"] == "final"].iterrows():
            assert turn[reading["reading_row"]].tobytes() == last[reading["ids_row"]].tobytes()
    meta = pd.read_parquet(out / "meta.parquet")
    assert meta["item_id"].tolist() == rows["item_id"].tolist()


def test_resume_writes_same_bytes(tmp_path):
    whole, result, _ = _run(tmp_path, "whole")
    assert result["batches"] >= 3
    part, partial, _ = _run(tmp_path, "part", stop_after_batches=1)
    assert partial["complete"] is False
    assert len((part / "progress.jsonl").read_text().splitlines()) == 1
    part, finished, _ = _run(tmp_path, "part")
    assert finished["complete"] and finished["plan"] == result["plan"]
    names = sorted(p.relative_to(whole).as_posix() for p in whole.rglob("*.npy"))
    assert names == sorted(p.relative_to(part).as_posix() for p in part.rglob("*.npy"))
    for name in names:
        assert (whole / name).read_bytes() == (part / name).read_bytes(), name
    assert finished["peaks"] == result["peaks"]


def test_overflow_stops_job(tmp_path):
    seqs, reads = _rows_spec()
    tokens, offsets, rows = _table(seqs, reads)
    base = _base()
    with torch.no_grad():
        base.embed_tokens.weight.mul_(1e8)
    out = tmp_path / "boom"
    with pytest.raises(OverflowStop, match="not under 65504"):
        cache_split(base, tokens, offsets, rows, out, layers=LAYERS, budget=40)
    progress = out / "progress.jsonl"
    assert not progress.exists() or progress.read_text() == ""
    assert not (out / "meta.parquet").exists()


BANNED = ("amon.probe", "amon.cascade", "amon.density", "amon.registry", "amon.data", "transformers", "tokenizers")


def test_extract_imports_no_tokenizer_or_scorer():
    source = Path(__file__).resolve().parents[1] / "src" / "amon" / "cache" / "extract.py"
    tree = ast.parse(source.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert names <= {"__future__", "hashlib", "json", "os", "pathlib", "numpy", "torch", "pandas"}, names
    code = "import sys, amon.cache.extract; print(json.dumps(sorted(sys.modules)))".replace("json.dumps", "__import__('json').dumps")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         env={"PYTHONPATH": str(source.parents[2]), "PATH": "/usr/bin:/bin"})
    loaded = json.loads(out.stdout)
    assert not [m for m in loaded if m.startswith(BANNED)]
