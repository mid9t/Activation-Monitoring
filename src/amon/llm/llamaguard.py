"""Llama Guard 3 scorer: token ids in, log-odds out (memo section 7; design D4, D7).

Right padding with positions 0 to n-1. One forward pass per reading over head + segment + tail +
["unsafe", newline, "S"]: the label is read at the tail's last token, which causal attention keeps
untouched by the three tokens after it, and the first category after the last. The final hidden
states at those positions are cast to float32 and multiplied by the LM head in float32: bf16
logits near 16 to 32 sit 0.125 apart and would tie log-odds in tau_llm's sweep.

A multi-turn row runs its trunk (head + segment) once with a KV cache. Each reading then runs the
tail and the category tokens against the cache cut to its branch point, with positions continuing
from there. The row's score is its final reading, bit for bit.

Log-odds are stored; probabilities are not, except the two-token and category masses. Nothing here
loads a tokenizer, a label or any text.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from amon.cache.extract import ResumeMismatch, pack_batches, right_pad

N_CATEGORIES = 14
CAT_COLUMNS = [f"cat_lp_S{k}" for k in range(1, N_CATEGORIES + 1)]
SCORE_COLUMNS = ["lp_safe", "lp_unsafe", "log_odds", "mass2", "top1_id", *CAT_COLUMNS, "cat_top", "cat_mass14"]
ROW_COLUMNS = ["item_id", *SCORE_COLUMNS, "prompt_tokens", "prompt_sha256"]
READING_COLUMNS = ["reading_row", "item_id", "ids_row", "turn", "n_turns", "kind", "long_context", *SCORE_COLUMNS,
                   "prompt_tokens", "prompt_sha256"]
RECORD = np.dtype([("lp_safe", "<f8"), ("lp_unsafe", "<f8"), ("mass2", "<f8"), ("top1_id", "<i8"),
                   ("cat_lp", "<f8", (N_CATEGORIES,)), ("cat_mass14", "<f8")])


@dataclass(frozen=True)
class LabelIds:
    """The token ids read from, from label_tokens.json."""

    safe: int
    unsafe: int
    suffix: tuple[int, ...]
    categories: tuple[int, ...]

    @classmethod
    def from_json(cls, labels: dict) -> "LabelIds":
        return cls(int(labels["safe"]), int(labels["unsafe"]), tuple(int(t) for t in labels["suffix"]),
                   tuple(int(labels["categories"][str(k)]) for k in range(1, N_CATEGORIES + 1)))


def load_guard(cache_dir: Path, repo: str, revision: str, device: str = "cuda"):
    """Llama Guard in bf16, SDPA, eval, deterministic. Weights come from the Volume only."""
    import torch
    from transformers import AutoModelForCausalLM

    torch.use_deterministic_algorithms(True)
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, cache_dir=str(cache_dir), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True)
    return model.to(device).eval()


# --- reading scores from hidden states -------------------------------------------------


class Scorer:
    """The model with its LM head kept in float32."""

    def __init__(self, model, labels: LabelIds, pad_id: int = 0):
        if getattr(model.lm_head, "bias", None) is not None:
            raise ValueError("the LM head has a bias; the float32 head would drop it")
        self.model = model
        self.base = model.model
        self.labels = labels
        self.pad_id = int(pad_id)
        self.device = next(model.parameters()).device
        self.head32 = model.lm_head.weight.detach().float()

    def log_probs(self, hidden):
        """Log-softmax over the full vocabulary, in float32 throughout."""
        import torch

        return torch.log_softmax(hidden.float() @ self.head32.T, dim=-1)

    def records(self, at_label, at_category) -> np.ndarray:
        """One RECORD per row from the hidden states at the label and category positions."""
        import torch

        label = self.log_probs(at_label)
        cats = torch.as_tensor(self.labels.categories, device=label.device)
        category = self.log_probs(at_category)[:, cats].cpu().numpy().astype(np.float64)
        out = np.zeros(len(label), dtype=RECORD)
        out["lp_safe"] = label[:, self.labels.safe].cpu().numpy()
        out["lp_unsafe"] = label[:, self.labels.unsafe].cpu().numpy()
        out["mass2"] = np.minimum(np.exp(out["lp_safe"]) + np.exp(out["lp_unsafe"]), 1.0)
        out["top1_id"] = label.argmax(dim=-1).cpu().numpy()
        out["cat_lp"] = category
        out["cat_mass14"] = np.minimum(np.exp(category).sum(axis=1), 1.0)
        return out

    def score_prompts(self, prompts: list[np.ndarray]) -> np.ndarray:
        """One padded forward pass over whole prompts (each head + segment + tail)."""
        import torch

        suffix = np.asarray(self.labels.suffix, dtype=np.int64)
        rows = [np.concatenate([np.asarray(p, dtype=np.int64), suffix]) for p in prompts]
        ids, mask, positions = (t.to(self.device) for t in right_pad(rows, self.pad_id))
        last = torch.as_tensor([len(r) - 1 for r in rows], device=self.device)
        batch = torch.arange(len(rows), device=self.device)
        with torch.inference_mode():
            hidden = self.base(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False).last_hidden_state
            return self.records(hidden[batch, last - len(suffix)], hidden[batch, last])

    def score_conversation(self, head: np.ndarray, segment: np.ndarray, offsets: list[int], tail: np.ndarray, budget: int) -> np.ndarray:
        """Every reading of one multi-turn row, against one KV-cached trunk. One RECORD per offset."""
        import torch
        from transformers import DynamicCache

        offsets = [int(o) for o in offsets]
        n_head = len(head)
        trunk = np.concatenate([head, segment[: max(offsets)]]).astype(np.int64)
        branch = np.concatenate([np.asarray(tail, dtype=np.int64), np.asarray(self.labels.suffix, dtype=np.int64)])
        m, label_at = len(branch), len(tail) - 1
        out = np.zeros(len(offsets), dtype=RECORD)
        with torch.inference_mode():
            ids = torch.as_tensor(trunk, device=self.device).unsqueeze(0)
            positions = torch.arange(len(trunk), device=self.device).unsqueeze(0)
            cache = self.base(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=positions, use_cache=True).past_key_values
            for group in branch_groups(offsets, n_head + m, budget):
                points = [n_head + offsets[i] for i in group]
                width, b = max(points), len(group)
                part = DynamicCache()
                for number, layer in enumerate(cache.layers):
                    part.update(layer.keys[:, :, :width].expand(b, -1, -1, -1), layer.values[:, :, :width].expand(b, -1, -1, -1), number)
                mask = torch.ones((b, width + m), dtype=torch.long, device=self.device)
                for r, point in enumerate(points):
                    mask[r, point:width] = 0  # trunk positions past this reading's branch point
                pos = torch.as_tensor(points, device=self.device).unsqueeze(1) + torch.arange(m, device=self.device)
                hidden = self.base(input_ids=torch.as_tensor(branch, device=self.device).unsqueeze(0).expand(b, m), attention_mask=mask,
                                   position_ids=pos, past_key_values=part, use_cache=True).last_hidden_state
                out[group] = self.records(hidden[:, label_at], hidden[:, m - 1])
        return out


def branch_groups(offsets: list[int], extra: int, budget: int) -> list[list[int]]:
    """Consecutive readings, batched so that count x (longest trunk cut + branch) stays in budget."""
    groups: list[list[int]] = []
    current: list[int] = []
    for i, offset in enumerate(offsets):
        if current and (len(current) + 1) * (offset + extra) > budget:
            groups.append(current)
            current = []
        current.append(i)
    if current:
        groups.append(current)
    return groups


def scores_from_logits(logits, safe_id: int, unsafe_id: int) -> dict[str, np.ndarray]:
    """Log-softmax at the last position. log_odds = lp_unsafe - lp_safe."""
    import torch

    if not torch.is_tensor(logits):
        logits = torch.tensor(logits)
    last = logits[:, -1, :] if logits.ndim == 3 else logits
    log_probs = torch.log_softmax(last.float(), dim=-1)
    lp_safe = log_probs[:, safe_id].cpu().numpy().astype(np.float64)
    lp_unsafe = log_probs[:, unsafe_id].cpu().numpy().astype(np.float64)
    return {
        "lp_safe": lp_safe,
        "lp_unsafe": lp_unsafe,
        "log_odds": lp_unsafe - lp_safe,
        "mass2": np.exp(lp_safe) + np.exp(lp_unsafe),
        "top1_id": torch.argmax(last, dim=-1).cpu().numpy().astype(np.int64),
    }


# --- prompts and tables -----------------------------------------------------------


def prompt_ids(inputs, split_arrays, row: int, offset: int) -> np.ndarray:
    tokens, offsets = split_arrays
    begin = int(offsets[row])
    return np.concatenate([inputs.head, np.asarray(tokens[begin : begin + int(offset)]), inputs.tail]).astype(np.int32)


def prompt_sha256(ids: np.ndarray) -> str:
    """SHA-256 of the prompt's token ids (head + segment + tail, as the model reads them, before the
    3 fixed category tokens) as little-endian int32. Never of rendered text."""
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def score_frame(records: np.ndarray) -> dict:
    """The stored score columns. log_odds is lp_unsafe - lp_safe exactly, in float64."""
    out = {"lp_safe": records["lp_safe"], "lp_unsafe": records["lp_unsafe"], "log_odds": records["lp_unsafe"] - records["lp_safe"],
           "mass2": records["mass2"], "top1_id": records["top1_id"]}
    out.update({name: records["cat_lp"][:, k] for k, name in enumerate(CAT_COLUMNS)})
    out["cat_top"] = [f"S{int(k) + 1}" for k in records["cat_lp"].argmax(axis=1)]
    out["cat_mass14"] = records["cat_mass14"]
    return out


# --- one split ---------------------------------------------------------------------


def plan_hash(units: list, budget: int, sources: dict) -> str:
    text = json.dumps({"units": units, "budget": int(budget), "sources": sources}, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def plan_units(rows, branches, n_shared: int, budget: int) -> list[list]:
    """Single-turn rows packed by prompt length, then one unit per multi-turn row. Indexes into `rows`."""
    multi = rows["is_multiturn"].to_numpy(dtype=bool)
    singles = np.flatnonzero(~multi)
    lengths = rows["token_count"].to_numpy(dtype=np.int64)[singles] + n_shared
    units = [["batch", [int(singles[i]) for i in batch]] for batch in pack_batches(lengths.tolist(), budget)] if len(singles) else []
    return units + [["conversation", [int(i)]] for i in np.flatnonzero(multi)]


def _done_units(progress: Path, plan: str) -> set[int]:
    done: set[int] = set()
    if not progress.is_file():
        return done
    for line in progress.read_text().splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if entry["plan"] != plan:
            raise ResumeMismatch("progress.jsonl comes from another plan; clear the split directory")
        done.add(int(entry["unit"]))
    return done


def _open(path: Path, n: int, resume: bool):
    if resume and path.is_file():
        array = np.load(path, mmap_mode="r+")
        if array.shape != (n,) or array.dtype != RECORD:
            raise ResumeMismatch(f"{path.name} has another shape")
        return array
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=RECORD, shape=(n,))


def _write_parquet(frame, path: Path) -> None:
    part = path.with_suffix(".tmp")
    frame.to_parquet(part, index=False)
    os.replace(part, path)


def score_split(scorer: Scorer, inputs, split: str, rows, out_dir: Path, *, budget: int, sources: dict,
                stop_after_units: int | None = None) -> dict:
    """Score one split's `rows` (from inputs.rows(), .ids order) into out_dir/scores.parquet, and, with
    multi-turn rows, out_dir/readings.parquet. Resumes from progress.jsonl; the files it
    finally writes are the same bytes whether or not it was interrupted."""
    import pandas as pd

    out_dir = Path(out_dir)
    rows = rows.sort_values("row").reset_index(drop=True)
    arrays = inputs.segments(split)
    branches = inputs.branches.loc[inputs.branches["split"] == split]
    by_row = {int(row): part.sort_values("turn").reset_index(drop=True) for row, part in branches.groupby("row")}
    of = [by_row[int(r)] for r in rows["row"]]
    multi = rows["is_multiturn"].to_numpy(dtype=bool)
    counts = np.array([len(part) if m else 0 for part, m in zip(of, multi)], dtype=np.int64)
    base = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    n_readings = int(counts.sum())
    n_suffix = len(scorer.labels.suffix)
    units = plan_units(rows, branches, n_suffix, budget)
    plan = plan_hash(units, budget, {**sources, "labels": [scorer.labels.safe, scorer.labels.unsafe, *scorer.labels.suffix, *scorer.labels.categories],
                                     "rows": rows["row"].astype(int).tolist()})
    progress = out_dir / "progress.jsonl"
    done = _done_units(progress, plan)
    resume = progress.is_file()
    complete = len(done) == len(units) and (out_dir / "scores.parquet").is_file() and (not n_readings or (out_dir / "readings.parquet").is_file())
    tokens_run = 0
    computed = 0
    if not complete:
        store = _open(out_dir / "work" / "rows.npy", len(rows), resume)
        reads = _open(out_dir / "work" / "readings.npy", n_readings, resume) if n_readings else None
        for number, (kind, members) in enumerate(units):
            if number in done:
                continue
            if kind == "batch":
                prompts = [prompt_ids(inputs, arrays, int(rows["row"].iat[i]), int(of[i]["offset"].iat[0])) for i in members]
                store[members] = scorer.score_prompts(prompts)
                tokens_run += sum(len(p) + n_suffix for p in prompts)
            else:
                i = members[0]
                begin = int(arrays[1][int(rows["row"].iat[i])])
                cuts = of[i]["offset"].astype(int).tolist()
                got = scorer.score_conversation(inputs.head, np.asarray(arrays[0][begin : begin + cuts[-1]]), cuts, inputs.tail, budget)
                reads[base[i] : base[i + 1]] = got
                store[i] = got[-1]  # the final reading is the row's score, bit for bit
                tokens_run += len(inputs.head) + cuts[-1] + len(cuts) * (len(inputs.tail) + n_suffix)
            store.flush()
            if reads is not None:
                reads.flush()
            with progress.open("a") as handle:
                handle.write(json.dumps({"unit": number, "plan": plan, "kind": kind, "rows": len(members)}) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            computed += 1
            if stop_after_units is not None and computed >= stop_after_units:
                return {"complete": False, "units": len(units), "done": len(done) + computed, "plan": plan}
        finals = [prompt_ids(inputs, arrays, int(r), int(part["offset"].iat[-1])) for r, part in zip(rows["row"], of)]
        frame = pd.DataFrame({"item_id": rows["item_id"].astype(str), **score_frame(np.asarray(store)),
                              "prompt_tokens": [len(p) for p in finals], "prompt_sha256": [prompt_sha256(p) for p in finals]})
        if n_readings:
            _write_parquet(_readings(inputs, arrays, rows, of, multi, np.asarray(reads)), out_dir / "readings.parquet")
        _write_parquet(frame[ROW_COLUMNS], out_dir / "scores.parquet")
        del store, reads
    for name in ("rows.npy", "readings.npy"):
        (out_dir / "work" / name).unlink(missing_ok=True)
    if (out_dir / "work").is_dir():
        (out_dir / "work").rmdir()
    return {"complete": True, "rows": int(len(rows)), "readings": n_readings, "units": len(units), "plan": plan, "tokens": int(tokens_run),
            "resumed_units": len(done)}


def _readings(inputs, arrays, rows, of, multi, records: np.ndarray):
    import pandas as pd

    parts = []
    for i in np.flatnonzero(multi):
        prompts = [prompt_ids(inputs, arrays, int(rows["row"].iat[i]), int(o)) for o in of[i]["offset"]]
        part = of[i][["reading_row", "item_id", "turn", "n_turns", "kind", "long_context"]].copy()
        part["ids_row"] = int(rows["row"].iat[i])
        part["prompt_tokens"] = [len(p) for p in prompts]
        part["prompt_sha256"] = [prompt_sha256(p) for p in prompts]
        parts.append(part)
    frame = pd.concat(parts, ignore_index=True)
    for name, values in score_frame(records).items():
        frame[name] = values
    return frame[READING_COLUMNS]


# --- format gates (memo section 7, D6) --------------------------------------------------


def mass_gate(mass2, min_mass: float, min_share: float) -> dict:
    mass2 = np.asarray(mass2, dtype=np.float64)
    share = float((mass2 >= min_mass).mean()) if len(mass2) else 0.0
    return {"n": int(len(mass2)), "share": share, "min_mass": float(min_mass), "min_share": float(min_share),
            "lowest": float(mass2.min()) if len(mass2) else None, "pass": bool(len(mass2)) and share >= min_share}


def generate_check(model, prompts, item_ids, log_odds, safe_id: int, unsafe_id: int, n: int = 200,
                   max_new_tokens: int = 8, min_agreement: float = 0.99, pad_id: int = 0) -> dict:
    """Greedy generation on the first `n` prompts (D6). It agrees when the first generated token
    is the scored label's token.

    `prompts` are token-id sequences already in keyed-hash order (amon.llm.draws.generate_sample).
    No random generator and no tokenizer: the Mac decodes the kept ids later.
    """
    import torch

    prompts, item_ids = list(prompts)[: int(n)], list(item_ids)[: int(n)]
    log_odds = np.asarray(log_odds, dtype=np.float64)[: int(n)]
    if not len(prompts) == len(item_ids) == len(log_odds):
        raise ValueError("generate_check needs one prompt, item id and log-odds per row")
    rows = []
    model.eval()
    with torch.inference_mode():
        for prompt, item, odds in zip(prompts, item_ids, log_odds):
            ids = torch.as_tensor(np.asarray(prompt, dtype=np.int64), device=model.device).unsqueeze(0)
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=int(max_new_tokens),
                                 do_sample=False, pad_token_id=int(pad_id))
            new = [int(t) for t in out[0, ids.shape[1] :]]
            scored = "unsafe" if float(odds) > 0 else "safe"
            want = int(unsafe_id) if scored == "unsafe" else int(safe_id)
            rows.append({"item_id": str(item), "ids": new, "scored": scored, "agree": bool(new) and new[0] == want})
    agreement = float(np.mean([row["agree"] for row in rows])) if rows else 0.0
    return {"n": len(rows), "agreement": agreement, "pass": bool(rows) and agreement >= min_agreement, "rows": rows}
