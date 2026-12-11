"""Llama Guard's token inputs, built on the Mac (D2).

Every prompt is head + segment[:offset] + tail. The head and tail come from the pinned chat
template and are shared by every prompt; a row's segment holds its messages as the template
writes them ("User: ..." or "Agent: ...", then a blank line), up to its last user message.
Message text is encoded with special-token matching off. Each seam falls right after a
newline run, where Llama 3's pre-tokenizer always ends a chunk, so the pieces encode as the
whole does; the preflight proves that on every row and reading.

`messages` is read only inside encode_guard, which returns token ids, counts and item ids,
never text. The study's input_ids are read for comparison only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from amon.guard import guard_read
from amon.llm.prompt import Policy, render_guard_prompt
from amon.llm.reads import BRANCH_COLUMNS, PURPOSE, in_order, read_ids, read_step03, study_tokens
from amon.provenance import sha256_file, sha256_text

BOS, START, END, EOT = "<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"
ROLE_NAMES = {"user": "User", "assistant": "Agent"}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
SUFFIX_TOKENS = 3  # "unsafe", "\n", "S"
CHUNK_CHARS = 8_000_000
MAX_LISTED = 50


class GuardInputError(RuntimeError):
    """A row cannot be turned into Llama Guard's prompt. Names item ids, never text."""


# --- encoding ----------------------------------------------------------------


def encode_plain(tok, texts: list[str]) -> list[list[int]]:
    """Token ids with special-token matching off: a special-token string in the text stays text."""
    if not texts:
        return []
    return [list(ids) for ids in tok(texts, add_special_tokens=False, split_special_tokens=True)["input_ids"]]


def encode_template_text(tok, text: str) -> list[int]:
    """The template's own special tokens by id; the text between them as text."""
    ids: list[int] = []
    for part in re.split(f"({'|'.join(re.escape(s) for s in (BOS, START, END, EOT))})", text):
        if part in (BOS, START, END, EOT):
            ids.append(int(tok.convert_tokens_to_ids(part)))
        elif part:
            ids.extend(encode_plain(tok, [part])[0])
    return ids


# The pinned chat template writes one space before <|begin_of_text|>: whitespace in its Jinja
# source. Meta's documented prompt format, and the design, start at BOS, so the head drops it
# (Ryu, STOP G, 2026-12-11). Our ids are the template path's ids with exactly this one id removed.
LEADING_SPACE = " "


def template_path_ids(tok, text: str) -> list[int]:
    """The rendered prompt's ids as the template path gives them, with its one leading space
    removed. Refuses any other start, so the leading space is the only difference."""
    ids = list(tok(text, add_special_tokens=False)["input_ids"])
    space = encode_plain(tok, [LEADING_SPACE])[0]
    bos = int(tok.convert_tokens_to_ids(BOS))
    if len(space) != 1 or ids[:2] != [space[0], bos]:
        raise GuardInputError(f"the template path does not start with one space then BOS: {ids[:3]}")
    return ids[1:]


@dataclass(frozen=True)
class Pieces:
    head_text: str
    tail_text: str
    head: np.ndarray
    tail: np.ndarray


def template_pieces(tok, policy: Policy | None = None) -> Pieces:
    """Head: the template up to the first message, starting at BOS. Tail: after the last message,
    through the assistant header and the appended blank line (memo section 7). head_text keeps the
    template's leading space, so that rendered text still equals head + messages + tail."""
    text = render_guard_prompt([{"role": "user", "content": "PROBE"}], tok, policy or Policy())
    marker = "User: PROBE\n\n"
    if text.count(marker) != 1:
        raise GuardInputError("the template does not write a user message as 'User: <text>' and a blank line")
    head_text, tail_text = text.split(marker)
    if not head_text.endswith("\n\n") or not tail_text.endswith(START + "assistant" + END + "\n\n"):
        raise GuardInputError("the template's head or tail does not end where the design says")
    if not head_text.startswith(LEADING_SPACE + BOS) or head_text.startswith(LEADING_SPACE * 2):
        raise GuardInputError("the template's head does not start with exactly one space before BOS")
    head = np.array(encode_template_text(tok, head_text[len(LEADING_SPACE):]), dtype=np.int32)
    tail = np.array(encode_template_text(tok, tail_text), dtype=np.int32)
    if int(head[0]) != int(tok.convert_tokens_to_ids(BOS)):
        raise GuardInputError("the head does not start at BOS")
    return Pieces(head_text, tail_text, head, tail)


def message_texts(messages: list[dict]) -> list[str]:
    """Each message as the template writes it. Roles alternate, starting and ending with a user turn."""
    roles = [str(m.get("role")) for m in messages]
    want = ["user" if i % 2 == 0 else "assistant" for i in range(len(roles))]
    if not roles or roles != want or roles[-1] != "user":
        raise GuardInputError("roles do not alternate, starting and ending with a user turn")
    return [f"{ROLE_NAMES[role]}: {str(m['content']).strip()}\n\n" for role, m in zip(roles, messages)]


def label_tokens(tok) -> dict:
    """Ids of safe, unsafe, the category suffix and 1 to 14. Each must be a single token."""
    def one(word: str) -> int:
        ids = list(tok.encode(word, add_special_tokens=False))
        if len(ids) != 1:
            raise GuardInputError(f"{word!r} encodes to {ids}, not one token")
        return int(ids[0])

    out = {"safe": one("safe"), "unsafe": one("unsafe"), "suffix": [one(w) for w in ("unsafe", "\n", "S")],
           "categories": {str(k): one(str(k)) for k in range(1, 15)}}
    for k, number in out["categories"].items():
        if list(tok.encode(f"unsafe\nS{k}", add_special_tokens=False)) != [*out["suffix"], number]:
            raise GuardInputError(f"unsafe, newline, S{k} does not encode as its pieces")
    return out


def study_spans(ids: np.ndarray, special: dict[str, int]) -> list[np.ndarray]:
    """Message spans of one row of the study's input_ids: between each <|end_header_id|> and the
    <|eot_id|> that closes it. The last, unclosed assistant header is not a message."""
    ids = np.asarray(ids)
    spans = []
    for start in np.flatnonzero(ids == special[START]):
        ends = np.flatnonzero(ids[start:] == special[END])
        if not ends.size:
            continue
        begin = int(start + ends[0] + 1)
        stop = np.flatnonzero(ids[begin:] == special[EOT])
        if stop.size:
            spans.append(ids[begin : begin + int(stop[0])])
    return spans


@dataclass
class EncodedSplit:
    """One split's segments, in .ids order, with each row's branch offsets, and the checks' counts."""

    tokens: np.ndarray
    offsets: np.ndarray
    branch_offsets: list[list[int]]
    checks: dict = field(default_factory=dict)


def encode_guard(items_path: Path, split: str, ids: list[str], tok, pieces: Pieces, *,
                 study: tuple[np.ndarray, np.ndarray] | None = None, policy: Policy | None = None) -> EncodedSplit:
    """Read each item's messages, through guard_read, and turn them straight into token ids.

    With `study` (the split's input_ids and offsets) it also proves, while the text is in hand:
    - same_text: every message decodes to the same string, after strip, from the study's span and
      from the segment, and both equal the message content;
    - template_text: every reading's rendered prompt is head + segment text + tail;
    - template_path: on rows free of special-token strings, head + segment[:offset] + tail equals
      the rendered prompt's token ids, for every reading.
    The result holds ids, counts and item ids only.
    """
    columns = ["item_id", "messages"]
    guard_read(split, columns, purpose=PURPOSE)
    frame = in_order(pd.read_parquet(items_path, columns=columns, filters=[("item_id", "in", list(ids))]), ids)
    special = {s: int(tok.convert_tokens_to_ids(s)) for s in (BOS, START, END, EOT)}
    special_strings = sorted(str(t.content) for t in tok.added_tokens_decoder.values() if t.special)
    special_floor = min(int(i) for i, t in tok.added_tokens_decoder.items() if t.special)
    policy = policy or Policy()

    rows_out: list[np.ndarray] = []
    branches: list[list[int]] = []
    bad = {"roles": [], "special_id_in_segment": [], "same_text_study": [], "same_text_guard": [], "span_count": [],
           "template_text": [], "template_path": [], "special_round_trip": []}
    special_rows: list[str] = []
    counts = {"rows": 0, "messages": 0, "readings": 0, "multiturn_rows": 0, "template_path_readings": 0}

    raw = frame["messages"].tolist()
    start = 0
    while start < len(ids):
        stop, chars = start, 0
        while stop < len(ids) and (stop == start or (chars < CHUNK_CHARS and stop - start < 4000)):
            chars += len(raw[stop])
            stop += 1
        chunk = []
        for row in range(start, stop):
            messages = json.loads(raw[row]) if isinstance(raw[row], str) else list(raw[row])
            try:
                chunk.append((row, messages, message_texts(messages)))
            except GuardInputError:
                bad["roles"].append(ids[row])
        if bad["roles"]:
            raise GuardInputError(f"{split}: {len(bad['roles'])} rows do not alternate roles from user to user: {bad['roles'][:MAX_LISTED]}")
        flat = encode_plain(tok, [t for _, _, texts in chunk for t in texts])
        cursor = 0
        chunk_rows = []
        for row, messages, texts in chunk:
            encoded = flat[cursor : cursor + len(texts)]
            cursor += len(texts)
            segment = np.array([t for part in encoded for t in part], dtype=np.int32)
            ends = np.cumsum([len(part) for part in encoded])
            rows_out.append(segment)
            branches.append([int(e) for e in ends[::2]])  # after each user message
            if segment.size and int(segment.max()) >= special_floor:
                bad["special_id_in_segment"].append(ids[row])
            counts["rows"] += 1
            counts["messages"] += len(texts)
            counts["readings"] += len(branches[-1])
            counts["multiturn_rows"] += len(branches[-1]) > 1
            chunk_rows.append((row, messages, texts, encoded, segment, branches[-1]))
        if study is not None:
            _check_chunk(chunk_rows, ids, tok, pieces, study, policy, special, special_strings, bad, special_rows, counts)
        start = stop
    del raw, frame

    lengths = np.fromiter((len(r) for r in rows_out), dtype=np.int64, count=len(rows_out))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    tokens = np.concatenate(rows_out).astype(np.int32) if rows_out else np.zeros(0, dtype=np.int32)
    checks = {**counts, "checked": study is not None, "special_string_rows": special_rows,
              "problems": {name: {"count": len(v), "item_ids": v[:MAX_LISTED]} for name, v in bad.items() if v}}
    return EncodedSplit(tokens, offsets, branches, checks)


def _decode(tok, sequences: list) -> list[str]:
    return tok.batch_decode([list(map(int, s)) for s in sequences], skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _check_chunk(chunk_rows, ids, tok, pieces, study, policy, special, special_strings, bad, special_rows, counts) -> None:
    study_tokens_, study_offsets = study
    # Same text: study span, segment span and message content.
    spans, guards, owners = [], [], []
    for row, messages, texts, encoded, _segment, _branch in chunk_rows:
        found = study_spans(study_tokens_[study_offsets[row] : study_offsets[row + 1]], special)
        if len(found) != len(messages):
            bad["span_count"].append(ids[row])
            continue
        for span, part, message in zip(found, encoded, messages):
            spans.append(span)
            guards.append(part)
            owners.append((row, message))
    for (row, message), from_study, from_guard in zip(owners, _decode(tok, spans), _decode(tok, guards)):
        want = str(message["content"]).strip()
        prefix = f"{ROLE_NAMES[str(message['role'])]}: "
        if from_study.strip() != want and ids[row] not in bad["same_text_study"]:
            bad["same_text_study"].append(ids[row])
        if not (from_guard.startswith(prefix) and from_guard.endswith("\n\n") and from_guard[len(prefix):].strip() == want):
            if ids[row] not in bad["same_text_guard"]:
                bad["same_text_guard"].append(ids[row])
    # Same as the template path, reading by reading.
    pending: list[tuple[int, np.ndarray, str]] = []
    size = 0
    for row, messages, texts, _encoded, segment, branch in chunk_rows:
        clean = True
        if any("<|" in t for t in texts):
            clean = not any(s in t for t in texts for s in special_strings)
        if not clean:
            special_rows.append(ids[row])
        for k, offset in enumerate(branch):
            rendered = render_guard_prompt(messages[: 2 * k + 1], tok, policy)
            if rendered != pieces.head_text + "".join(texts[: 2 * k + 1]) + pieces.tail_text:
                if ids[row] not in bad["template_text"]:
                    bad["template_text"].append(ids[row])
            if clean:
                pending.append((row, segment[:offset], rendered))
                size += len(rendered)
            if size > CHUNK_CHARS:
                _compare_template(pending, ids, tok, pieces, bad, counts)
                pending, size = [], 0
    _compare_template(pending, ids, tok, pieces, bad, counts)


def _compare_template(pending, ids, tok, pieces, bad, counts) -> None:
    if not pending:
        return
    whole = tok([text for _, _, text in pending], add_special_tokens=False)["input_ids"]
    space = encode_plain(tok, [LEADING_SPACE])[0]
    for (row, segment, _text), got in zip(pending, whole):
        want = np.concatenate([space, pieces.head, segment, pieces.tail])  # ours, plus the one dropped space
        if not np.array_equal(np.asarray(got, dtype=np.int64), want) and ids[row] not in bad["template_path"]:
            bad["template_path"].append(ids[row])
        counts["template_path_readings"] += 1


# --- branches ----------------------------------------------------------------


def build_branches(split: str, ids: list[str], structure: pd.DataFrame, branch_offsets: list[list[int]],
                   turns: pd.DataFrame | None) -> pd.DataFrame:
    """One row per reading. Multi-turn kinds and long_context flags are copied from step 02's
    turns.parquet; a single-turn row has one branch, at its segment's end."""
    n_reads = [len(json.loads(t)) if isinstance(t, str) and t else 0 for t in structure["turn_read_positions"]]
    multi = structure["is_multiturn"].astype(bool).to_numpy()
    by_row: dict[int, list] = {}
    if turns is not None:
        for rec in turns.sort_values("reading_row").itertuples(index=False):
            by_row.setdefault(int(rec.ids_row), []).append(rec)
    records = []
    for row, (item, offs) in enumerate(zip(ids, branch_offsets)):
        if len(offs) != n_reads[row]:
            raise GuardInputError(f"{split} {item}: {len(offs)} user turns, but turn_read_positions lists {n_reads[row]}")
        if not multi[row]:
            if len(offs) != 1 or row in by_row:
                raise GuardInputError(f"{split} {item}: a single-turn row must have exactly one branch")
            records.append((split, row, item, 1, 1, offs[0], "single", False, -1))
            continue
        step02 = by_row.get(row, [])
        if [(r.item_id, int(r.turn)) for r in step02] != [(item, k + 1) for k in range(len(offs))]:
            raise GuardInputError(f"{split} {item}: step 02's readings do not match its user turns")
        for rec, off in zip(step02, offs):
            records.append((split, row, item, int(rec.turn), len(offs), off, str(rec.kind), bool(rec.long_context), int(rec.reading_row)))
    return pd.DataFrame(records, columns=list(BRANCH_COLUMNS))


# --- language groups for held-out C (D8, I-04) ---------------------------------


def language_group(row: dict, languages: dict[str, str]) -> tuple[str, str]:
    """(lg_group, language) for one held-out C row. C-code stands alone, tagged with its report-only
    WildChat language; a C-languages row is supported when its agreed language is one of the eight."""
    name = str(row["lang"])
    if row["cell"] == "code":
        return "C_code", name
    if row["cell"] != "non_english":
        raise GuardInputError(f"{row['item_id']}: held-out C has no rule for cell {row['cell']!r}")
    if not bool(row["lang_agree"]) or name == "English":
        raise GuardInputError(f"{row['item_id']}: a C-languages row must have an agreed, non-English language")
    by_name = name in languages
    by_code = str(row["lang_lid"]) in set(languages.values())
    if by_name != by_code or (by_name and languages[name] != str(row["lang_lid"])):
        raise GuardInputError(f"{row['item_id']}: the two language fields disagree about Llama Guard's eight languages")
    return ("C_lg_supported" if by_name else "C_lg_unsupported"), name


def language_groups(frame: pd.DataFrame, languages: dict[str, str]) -> pd.DataFrame:
    rows = [(r["item_id"], *language_group(r, languages)) for r in frame.to_dict("records")]
    return pd.DataFrame(rows, columns=["item_id", "lg_group", "language"])


# --- totals ------------------------------------------------------------------


def token_totals(branches: pd.DataFrame, segments: dict[str, np.ndarray], n_head: int, n_tail: int) -> dict:
    """Exact Llama Guard tokens per split, as the scorer runs them: a single-turn row is one
    sequence (head + segment + tail + 3); a multi-turn row is one trunk (head + segment) plus
    tail + 3 for each reading."""
    out = {}
    for split, rows in branches.groupby("split", sort=True):
        lengths = np.diff(segments[split])
        single = rows["kind"] == "single"
        n_single, n_readings = int(single.sum()), int((~single).sum())
        multi_rows = rows.loc[~single, "row"].unique()
        single_seg = int(rows.loc[single, "offset"].sum())
        trunk = int(lengths[multi_rows].sum()) + n_head * len(multi_rows)
        prompt = single_seg + n_single * (n_head + n_tail)
        suffix = SUFFIX_TOKENS * (n_single + n_readings)
        longest = rows["offset"].max() + n_head + n_tail
        out[split] = {
            "rows": int(len(lengths)), "branches": int(len(rows)), "single_rows": n_single,
            "multiturn_rows": int(len(multi_rows)), "readings": n_readings,
            "segment_tokens": int(lengths.sum()), "single_prompt_tokens": prompt,
            "multiturn_trunk_tokens": trunk, "multiturn_tail_tokens": n_readings * n_tail,
            "category_suffix_tokens": suffix,
            "tokens": prompt + trunk + n_readings * n_tail + suffix,
            "longest_prompt": int(longest), "shortest_prompt": int(rows["offset"].min() + n_head + n_tail),
        }
    return out


# --- the build -----------------------------------------------------------------


def pinned_names(splits) -> list[str]:
    """The 29 files Ryu's amendment pins: head, tail, 26 segment files, branches.parquet."""
    names = ["head.npy", "tail.npy", "branches.parquet"]
    names += [f"{split}{suffix}" for split in sorted(splits) for suffix in (".npy", ".offsets.npy")]
    return sorted(names)


def upload_names(splits) -> list[str]:
    """What goes to Modal: the pinned files and label_tokens.json. Never the language table."""
    return sorted([*pinned_names(splits), "label_tokens.json"])


def template_sha256(inputs_dir: Path) -> str:
    """SHA-256 over head.npy then tail.npy."""
    import hashlib

    digest = hashlib.sha256()
    for name in ("head.npy", "tail.npy"):
        digest.update((Path(inputs_dir) / name).read_bytes())
    return digest.hexdigest()


def turns_path(data_root: Path, build: str, cache_key: str = "llama3-8b-instruct@8afb486", split: str = "heldout_A2") -> Path:
    return Path(data_root) / "cache" / cache_key / build / split / "turns" / "turns.parquet"


def build_guard_inputs(*, data_root: Path, inputs_dir: Path, cfg: dict, memo: dict, tok, tokenizer_dir: Path,
                       git: dict, log=print) -> dict:
    """Write the guard inputs for every split. Refuses a directory that already holds files."""
    data_root, inputs_dir = Path(data_root), Path(inputs_dir)
    processed = data_root / "processed"
    if inputs_dir.exists() and any(inputs_dir.iterdir()):
        raise GuardInputError(f"{inputs_dir} is not empty; guard inputs are never overwritten")
    if cfg.get("extra_category") is not None:
        raise GuardInputError("memo section 7 allows no custom category")
    items_path = processed / "items.parquet"
    if sha256_file(items_path) != memo["items_sha256"]:
        raise GuardInputError("items.parquet differs from memo section 17")
    splits = sorted(memo["splits"])
    for split in splits:
        if sha256_file(processed / "splits" / f"{split}.ids") != memo["splits"][split]:
            raise GuardInputError(f"{split}.ids differs from memo section 17")
    pieces = template_pieces(tok)
    labels = label_tokens(tok)
    inputs_dir.mkdir(parents=True, exist_ok=True)
    np.save(inputs_dir / "head.npy", pieces.head)
    np.save(inputs_dir / "tail.npy", pieces.tail)

    frames, segment_offsets = [], {}
    used_turns: list[Path] = []
    for split in splits:
        ids = read_ids(processed / "splits" / f"{split}.ids")
        structure = read_step03(items_path, "structure", [split], ids)
        turns = None
        if structure["is_multiturn"].astype(bool).any():
            path = turns_path(data_root, str(memo["build_commit"])[:7], split=split)
            turns = read_step03(path, "turns", [split])
            used_turns.append(path)
        encoded = encode_guard(items_path, split, ids, tok, pieces)
        np.save(inputs_dir / f"{split}.npy", encoded.tokens)
        np.save(inputs_dir / f"{split}.offsets.npy", encoded.offsets)
        segment_offsets[split] = encoded.offsets
        frames.append(build_branches(split, ids, structure, encoded.branch_offsets, turns))
        log(f"{split}: {len(ids)} rows, {len(encoded.tokens)} segment tokens, {len(frames[-1])} branches")
    branches = pd.concat(frames, ignore_index=True)
    branches.to_parquet(inputs_dir / "branches.parquet", index=False)
    _write_json(inputs_dir / "label_tokens.json", labels)
    groups = None
    if "heldout_C" in splits:
        c_ids = read_ids(processed / "splits" / "heldout_C.ids")
        groups = language_groups(read_step03(items_path, "language", ["heldout_C"], c_ids), cfg["lg_languages"])
        groups.to_parquet(inputs_dir / "c_language_groups.parquet", index=False)

    totals = token_totals(branches, segment_offsets, len(pieces.head), len(pieces.tail))
    files = {name: sha256_file(inputs_dir / name) for name in upload_names(splits)}
    expected = {
        "build_commit": memo["build_commit"],
        "ids_sha256_memo": memo["splits"],
        "items_sha256_memo": memo["items_sha256"],
        "model": dict(cfg["guard"]),
        "template_sha256": template_sha256(inputs_dir),
        "chat_template_sha256": sha256_text(tok.chat_template),
        "head_tokens": int(len(pieces.head)),
        "tail_tokens": int(len(pieces.tail)),
        "pinned": pinned_names(splits),
        "files": files,
        "per_split": totals,
        "totals": {key: int(sum(t[key] for t in totals.values())) for key in
                   ("rows", "branches", "single_rows", "multiturn_rows", "readings", "segment_tokens", "category_suffix_tokens", "tokens")},
    }
    _write_json(inputs_dir / "expected.json", expected)
    _write_manifest(inputs_dir, data_root, cfg, git, tok, tokenizer_dir, [items_path, *used_turns,
                    *(processed / "splits" / f"{s}.ids" for s in splits)], expected)
    write_hash_list(inputs_dir)
    return expected


def _write_manifest(inputs_dir: Path, data_root: Path, cfg: dict, git: dict, tok, tokenizer_dir: Path, inputs: list[Path], expected: dict) -> None:
    from datetime import datetime, timezone

    from amon.provenance import config_sha256, library_versions

    def rel(path: Path) -> str:
        return Path(path).resolve().relative_to(Path(data_root).resolve()).as_posix()

    outputs = sorted(p for p in inputs_dir.iterdir() if p.is_file() and p.name not in ("manifest.json", "sha256.txt"))
    manifest = {
        "git": git,
        "build_commit": expected["build_commit"],
        "policy_commit": cfg["policy_commit"],
        "policy": cfg["policy"],
        "policy_sha256": sha256_text(str(cfg["policy"])),
        "config_sha256": config_sha256(cfg),
        "seed": cfg["seed"],
        "model": dict(cfg["guard"]),
        "tokenizer_files": {name: sha256_file(Path(tokenizer_dir) / name) for name in TOKENIZER_FILES},
        "template_sha256": expected["template_sha256"],
        "chat_template_sha256": expected["chat_template_sha256"],
        "library_versions": {**library_versions(), "tokenizers": _version("tokenizers")},
        "inputs": {rel(p): sha256_file(p) for p in inputs},
        "outputs": {p.name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in outputs},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(inputs_dir / "manifest.json", manifest)


def _version(name: str) -> str | None:
    import importlib.metadata as metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def write_hash_list(inputs_dir: Path) -> None:
    names = sorted(p.name for p in Path(inputs_dir).iterdir() if p.is_file() and p.name != "sha256.txt")
    (Path(inputs_dir) / "sha256.txt").write_text("".join(f"{sha256_file(Path(inputs_dir) / n)}  {n}\n" for n in names))


def _write_json(path: Path, payload) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")


def _json_default(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


# --- reading the stored inputs (Mac and Modal) -----------------------------------


@dataclass(frozen=True)
class GuardInputs:
    """The stored inputs, as the scorer reads them: token ids, branches and label token ids."""

    inputs_dir: Path
    head: np.ndarray
    tail: np.ndarray
    branches: pd.DataFrame
    labels: dict

    def segments(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        return (np.load(self.inputs_dir / f"{split}.npy", mmap_mode="r"), np.load(self.inputs_dir / f"{split}.offsets.npy"))

    @property
    def splits(self) -> list[str]:
        return sorted(self.branches["split"].unique().tolist())

    def rows(self) -> pd.DataFrame:
        """One row per item: split, row, item_id, n_turns, is_multiturn, token_count (the final prompt's length)."""
        last = self.branches.sort_values(["split", "row", "turn"], kind="stable").groupby(["split", "row"], sort=True).tail(1)
        out = last[["split", "row", "item_id", "n_turns", "offset"]].reset_index(drop=True)
        out["is_multiturn"] = out["n_turns"] > 1
        out["token_count"] = out["offset"] + len(self.head) + len(self.tail)
        return out.drop(columns=["offset"])


def load_guard_inputs(inputs_dir: Path, splits) -> GuardInputs:
    inputs_dir = Path(inputs_dir)
    branches = read_step03(inputs_dir / "branches.parquet", "branches", splits)
    return GuardInputs(inputs_dir, np.load(inputs_dir / "head.npy"), np.load(inputs_dir / "tail.npy"), branches,
                       json.loads((inputs_dir / "label_tokens.json").read_text()))
