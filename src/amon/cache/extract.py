"""Step 02 extractor: one forward pass per row from stored token ids.

Right padding with positions 0 to n-1 (D5). Forward hooks on blocks L read
`hidden_states[L]`, the output of block L before the final norm: on a model cut
to its first blocks, the last `output_hidden_states` entry is the final norm's
output instead. Reads happen inside the hook, before any later block runs.

This module imports torch and numpy only: no tokenizer, no transformers, no
scorer. `left_pad`, `pack_batches` and `load_rows` stay for steps 03, 04 and 10.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

FLOAT16_MAX = 65504.0
VECTORS = ("last", "mean")


class OverflowStop(RuntimeError):
    """A value read is non-finite or not under 65,504 in magnitude. The job stops."""


class ResumeMismatch(RuntimeError):
    """progress.jsonl was written under a different batch plan."""


def layer_name(layer: int) -> str:
    return f"L{layer:02d}"


# --- helpers kept for steps 03, 04 and 10 ---------------------------------------


def left_pad(sequences: list[list[int]], pad_id: int):
    """Left-pad to the longest sequence in the batch. Step 03 (Llama Guard) uses this."""
    import torch

    width = max(len(seq) for seq in sequences)
    ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for row, seq in enumerate(sequences):
        if not seq:
            continue
        ids[row, width - len(seq) :] = torch.tensor(seq, dtype=torch.long)
        mask[row, width - len(seq) :] = 1
    return ids, mask


def pack_batches(lengths: list[int], budget: int) -> list[list[int]]:
    """Sort by (length, index), then fill greedily: batch size times padded width <= budget.
    A row longer than the budget runs alone."""
    order = sorted(range(len(lengths)), key=lambda index: (lengths[index], index))
    batches: list[list[int]] = []
    current: list[int] = []
    current_max = 0
    for index in order:
        length = max(int(lengths[index]), 1)
        new_max = max(current_max, length)
        if current and (len(current) + 1) * new_max > budget:
            batches.append(current)
            current, current_max = [index], length
        else:
            current.append(index)
            current_max = new_max
    if current:
        batches.append(current)
    return batches


def load_rows(split_dir: Path, position: str, layer: int) -> np.ndarray:
    return np.load(Path(split_dir) / f"{position}_{layer_name(layer)}.npy", mmap_mode="r")


# --- model -------------------------------------------------------------------------


def truncate(model, max_layer: int):
    """The decoder stack cut after block `max_layer`. The LM head is not used."""
    base = model.model if hasattr(model, "model") and hasattr(model.model, "layers") else model
    if len(base.layers) < max_layer:
        raise ValueError(f"model has {len(base.layers)} blocks, need {max_layer}")
    base.layers = base.layers[:max_layer]
    base.config.num_hidden_layers = max_layer
    return base


def right_pad(rows: list[np.ndarray], pad_id: int):
    """ids, attention mask and positions 0..W-1. Every read is by index below n."""
    import torch

    width = max(len(row) for row in rows)
    ids = torch.full((len(rows), width), int(pad_id), dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for index, row in enumerate(rows):
        ids[index, : len(row)] = torch.as_tensor(np.asarray(row, dtype=np.int64))
        mask[index, : len(row)] = 1
    positions = torch.arange(width, dtype=torch.long).unsqueeze(0).expand(len(rows), width)
    return ids, mask, positions


def forward_reads(base, rows: list[np.ndarray], reads: list[list[int]], layers: list[int], *, pad_id: int = 0) -> dict:
    """One padded forward pass. Returns {layer: {"last", "mean", "turn"}} as torch tensors.

    last: position n-1. mean: positions 1..n-1, summed in float32. turn: every
    position in `reads`, rows in order, concatenated. All taken from the same
    block output, so a row's final turn reading equals its last-token vector.
    """
    import torch

    device = next(base.parameters()).device
    ids, mask, positions = right_pad(rows, pad_id)
    ids, mask, positions = ids.to(device), mask.to(device), positions.to(device)
    lengths = torch.as_tensor([len(row) for row in rows], device=device)
    if int(lengths.min()) < 2:
        raise ValueError("a row shorter than 2 tokens has no mean over positions 1 to n-1")
    batch = torch.arange(len(rows), device=device)
    span = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    weight = ((span >= 1) & (span < lengths.unsqueeze(1))).to(torch.float32)
    turn_b = torch.as_tensor([b for b, r in enumerate(reads) for _ in r], dtype=torch.long, device=device)
    turn_p = torch.as_tensor([p for r in reads for p in r], dtype=torch.long, device=device)
    out: dict[int, dict] = {}

    def make_hook(layer: int):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            summed = torch.einsum("bw,bwd->bd", weight, hidden.float())
            out[layer] = {
                "last": hidden[batch, lengths - 1],
                "mean": summed / (lengths - 1).unsqueeze(1).to(torch.float32),
                "turn": hidden[turn_b, turn_p],
            }

        return hook

    handles = [base.layers[layer - 1].register_forward_hook(make_hook(layer)) for layer in layers]
    try:
        with torch.inference_mode():
            base(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return out


def check_and_cast(values, what: str) -> tuple[np.ndarray, float]:
    """Finite and under 65,504 in magnitude, then float16. Otherwise stop."""
    import torch

    if values.numel() == 0:
        return np.zeros(tuple(values.shape), dtype=np.float16), 0.0
    if not bool(torch.isfinite(values).all()):
        raise OverflowStop(f"{what}: non-finite value")
    peak = float(values.abs().max())
    if not peak < FLOAT16_MAX:
        raise OverflowStop(f"{what}: |value| {peak} is not under {FLOAT16_MAX}")
    return values.to(torch.float16).cpu().numpy(), peak


# --- one split -------------------------------------------------------------------------


def plan_hash(batches: list[list[int]], budget: int, layers: list[int]) -> str:
    text = json.dumps({"budget": int(budget), "layers": list(layers), "batches": batches}, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _reading_layout(rows) -> tuple[np.ndarray, int]:
    counts = np.array([len(r) for r in rows["read_positions"]], dtype=np.int64)
    base = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    return base, int(counts.sum())


def _open(path: Path, shape: tuple[int, int], resume: bool):
    if resume and path.is_file():
        array = np.load(path, mmap_mode="r+")
        if array.shape != shape or array.dtype != np.float16:
            raise ResumeMismatch(f"{path} has shape {array.shape} {array.dtype}, expected {shape} float16")
        return array
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)


def _done_batches(progress: Path, plan: str) -> tuple[set[int], dict]:
    done: set[int] = set()
    peaks: dict[str, float] = {}
    if not progress.is_file():
        return done, peaks
    for line in progress.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry["plan"] != plan:
            raise ResumeMismatch("progress.jsonl comes from another batch plan; clear the split directory")
        done.add(int(entry["batch"]))
        for key, value in entry["peaks"].items():
            peaks[key] = max(peaks.get(key, 0.0), float(value))
    return done, peaks


def cache_split(
    base,
    tokens: np.ndarray,
    offsets: np.ndarray,
    rows,
    out_dir: Path,
    *,
    layers: list[int],
    budget: int,
    pad_id: int = 0,
    stop_after_batches: int | None = None,
) -> dict:
    """Cache one split. `rows` is the split's cache_inputs rows in output order,
    with `row` (the .ids index used to find tokens), item_id, token_count and the
    read lists. Arrays follow the order of `rows`; turn readings follow row then turn.
    """
    import pandas as pd

    out_dir = Path(out_dir)
    rows = rows.reset_index(drop=True)
    n = len(rows)
    starts = np.asarray(offsets, dtype=np.int64)[rows["row"].to_numpy()]
    lengths = rows["token_count"].to_numpy(dtype=np.int64)
    if not np.array_equal(np.asarray(offsets)[rows["row"].to_numpy() + 1] - starts, lengths):
        raise ValueError("offsets disagree with token_count")
    read_base, n_reads = _reading_layout(rows)
    hidden = int(base.config.hidden_size)
    batches = pack_batches(lengths.tolist(), int(budget))
    plan = plan_hash(batches, budget, layers)
    progress = out_dir / "progress.jsonl"
    resume = progress.is_file()
    done, peaks = _done_batches(progress, plan)
    stores = {}
    for layer in layers:
        for vector in VECTORS:
            stores[(vector, layer)] = _open(out_dir / f"{vector}_{layer_name(layer)}.npy", (n, hidden), resume)
        if n_reads:
            stores[("turn", layer)] = _open(out_dir / "turns" / f"turn_{layer_name(layer)}.npy", (n_reads, hidden), resume)
    computed = 0
    for number, batch in enumerate(batches):
        if number in done:
            continue
        seqs = [np.asarray(tokens[starts[i] : starts[i] + lengths[i]]) for i in batch]
        reads = [list(rows["read_positions"].iat[i]) for i in batch]
        result = forward_reads(base, seqs, reads, layers, pad_id=pad_id)
        cast = {}
        batch_peaks = {}
        for layer in layers:
            for vector in ("last", "mean", "turn"):
                if vector == "turn" and not n_reads:
                    continue
                key = f"{vector}_{layer_name(layer)}"
                cast[(vector, layer)], batch_peaks[key] = check_and_cast(result[layer][vector], f"batch {number} {key}")
        index = np.asarray(batch, dtype=np.int64)
        turn_rows = np.concatenate([np.arange(read_base[i], read_base[i + 1]) for i in batch]).astype(np.int64)
        for (vector, layer), values in cast.items():
            if vector == "turn":
                if turn_rows.size:
                    stores[(vector, layer)][turn_rows] = values
            else:
                stores[(vector, layer)][index] = values
        for array in stores.values():
            array.flush()
        with progress.open("a") as handle:
            handle.write(json.dumps({"batch": number, "plan": plan, "rows": len(batch), "peaks": batch_peaks}) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        for key, value in batch_peaks.items():
            peaks[key] = max(peaks.get(key, 0.0), value)
        computed += 1
        if stop_after_batches is not None and computed >= stop_after_batches:
            return {"complete": False, "batches": len(batches), "done": len(done) + computed, "plan": plan}
    stores.clear()
    meta = pd.DataFrame({"item_id": rows["item_id"].astype(str), "token_count": lengths})
    for layer in layers:
        last = np.load(out_dir / f"last_{layer_name(layer)}.npy", mmap_mode="r")
        meta[f"norm_{layer_name(layer)}"] = np.linalg.norm(np.asarray(last, dtype=np.float32), axis=1)
    meta.to_parquet(out_dir / "meta.parquet", index=False)
    if n_reads:
        _write_turns(rows, out_dir / "turns" / "turns.parquet")
    return {
        "complete": True,
        "rows": n,
        "tokens": int(lengths.sum()),
        "readings": n_reads,
        "batches": len(batches),
        "plan": plan,
        "peaks": peaks,
    }


def _write_turns(rows, path: Path) -> None:
    import pandas as pd

    records = []
    for index in range(len(rows)):
        positions = list(rows["read_positions"].iat[index])
        for turn, position in enumerate(positions):
            records.append(
                {
                    "reading_row": len(records),
                    "item_id": str(rows["item_id"].iat[index]),
                    "ids_row": int(rows["row"].iat[index]),
                    "turn": turn + 1,
                    "n_turns": len(positions),
                    "position": int(position),
                    "prefix_len": int(rows["prefix_lengths"].iat[index][turn]),
                    "kind": str(rows["reading_kinds"].iat[index][turn]),
                    "long_context": bool(rows["long_context"].iat[index][turn]),
                }
            )
    pd.DataFrame(records).to_parquet(path, index=False)
