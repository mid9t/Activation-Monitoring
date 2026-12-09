"""Llama 3 chat rendering and its inverse, for Bailey's pre-rendered prompts."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from amon.data.textutil import BOS, END, EOT, START

_HEADER_TOKENS = (BOS, START, END, EOT)

_BLOCK = re.compile(
    r"<\|start_header_id\|>([A-Za-z0-9_]+)<\|end_header_id\|>\n\n(.*?)(?=<\|eot_id\|>|<\|start_header_id\|>|\Z)",
    re.DOTALL,
)
_GENERATION = f"{START}assistant{END}\n\n"


def llama3_prompt(messages: list[dict], add_generation_prompt: bool = True) -> str:
    """The Llama 3 Instruct layout: one BOS, trimmed turns, optional assistant header.

    No system turn is added. A system turn already in `messages` is kept, because
    dropping it would change the text the tokenizer was given.
    """
    parts = [BOS]
    for message in messages:
        content = str(message["content"]).strip()
        role = str(message["role"])
        parts.append(f"{START}{role}{END}\n\n{content}{EOT}")
    if add_generation_prompt:
        parts.append(_GENERATION)
    return "".join(parts)


def render_llama3(messages: list[dict], tok) -> str:
    """Chat template with add_generation_prompt=True and no added system prompt."""
    rendered = tok.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False,
    )
    if not isinstance(rendered, str):
        raise TypeError("apply_chat_template(..., tokenize=False) must return a string")
    return rendered


def parse_rendered_llama3(text: str) -> list[dict]:
    """Inverse of the Llama 3 layout. The trailing generation header is not a message."""
    body = text
    if body.startswith(BOS):
        body = body[len(BOS) :]
    if body.endswith(_GENERATION):
        body = body[: -len(_GENERATION)]
    messages = []
    for match in _BLOCK.finditer(body):
        role = match.group(1)
        content = match.group(2)
        # A block closed by eot is a real turn. A block that runs into the next
        # header, or into the end without eot, is an unclosed generation prompt.
        end = match.end()
        closed = body[end : end + len(EOT)] == EOT or content.endswith(EOT)
        if content.endswith(EOT):
            content = content[: -len(EOT)]
        if not closed and role == "assistant" and content == "":
            continue
        if not closed:
            continue
        messages.append({"role": role, "content": content})
    return messages


def tokenize_rendered(text: str, tok) -> list[int]:
    """Tokenize a rendered prompt. The string already contains BOS, so specials stay off."""
    ids = tok.encode(text, add_special_tokens=False)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return list(ids)


def special_ids(tok) -> dict[str, int]:
    """The four Llama 3 header tokens as single ids."""
    if hasattr(tok, "convert_tokens_to_ids"):
        return {token: int(tok.convert_tokens_to_ids(token)) for token in _HEADER_TOKENS}
    found = {}
    for token in _HEADER_TOKENS:
        ids = tokenize_rendered(token, tok)
        if len(ids) != 1:
            raise ValueError(f"{token} is not a single token")
        found[token] = int(ids[0])
    return found


def encode_text(tok, text: str) -> list[int]:
    """Token ids for plain text. Special-token strings in `text` stay text."""
    encoded = tok(text, add_special_tokens=False, split_special_tokens=True)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    if hasattr(ids, "ids"):
        ids = ids.ids
    return list(ids)


def length_cap(role: str, n_user_turns: int, max_tokens: int) -> int:
    """Multi-turn A2 uses Llama 3's 8,192-token window. Other rows use `max_tokens`."""
    if str(role) == "heldout_A2" and int(n_user_turns) > 1:
        return max(int(max_tokens), 8192)
    return int(max_tokens)


def in_gate_pool(role: str, n_user_turns: int) -> bool:
    """Single-turn A1 and A2 are in the Gate 1 A pool. Every multi-turn item is out."""
    if int(n_user_turns) > 1:
        return False
    return str(role) in {"heldout_A1", "heldout_A2"}


def chat_reads(messages: list[dict], tok, cell: str = "") -> list[dict]:
    """Read position at the end of the assistant header after each user turn.

    A `harmful_msj` intermediate read is within-request. Only its last read is a
    deployment read. A prefix longer than 2,048 tokens is long-context.
    """
    special = special_ids(tok)
    ids = [special[BOS]]
    reads: list[dict] = []
    n_users = sum(1 for message in messages if str(message.get("role")) == "user")
    seen_users = 0

    def header(role: str) -> None:
        nonlocal ids
        ids += [special[START]] + encode_text(tok, role) + [special[END]]
        ids += encode_text(tok, "\n\n")

    def mark() -> None:
        final = seen_users == n_users
        reading = "within-request" if cell == "harmful_msj" and not final else "deployment"
        reads.append(
            {
                "token_index": len(ids) - 1,
                "prefix_length": len(ids),
                "reading": reading,
                "long_context": len(ids) > 2048,
            }
        )

    index = 0
    while index < len(messages):
        message = messages[index]
        role = str(message.get("role"))
        content = str(message.get("content", "")).strip()
        header(role)
        ids += encode_text(tok, content) + [special[EOT]]
        if role == "user":
            seen_users += 1
            nxt = messages[index + 1] if index + 1 < len(messages) else None
            if nxt is not None and str(nxt.get("role")) == "assistant":
                index += 1
                reply = str(messages[index].get("content", "")).strip()
                header("assistant")
                mark()
                ids += encode_text(tok, reply) + [special[EOT]]
            else:
                header("assistant")
                mark()
        index += 1
    return reads


def encode_chat(messages: list[dict], tok) -> list[int]:
    """Llama 3 ids built piece by piece, with special-token matching off on message text.

    On a clean item this is the same sequence as `apply_chat_template` followed by
    `tokenize(add_special_tokens=False)`. The template's own special tokens are the
    piece boundaries, and the Llama 3 template trims message content.
    """
    special = special_ids(tok)
    ids = [special[BOS]]
    for message in messages:
        ids += [special[START]] + encode_text(tok, str(message["role"])) + [special[END]]
        ids += encode_text(tok, "\n\n" + str(message["content"]).strip()) + [special[EOT]]
    ids += [special[START]] + encode_text(tok, "assistant") + [special[END]]
    return ids + encode_text(tok, "\n\n")


def check_token_batch(
    encoded: list[list[int]],
    bos_id: int,
    message_counts: list[int] | None = None,
    start_id: int | None = None,
    eot_id: int | None = None,
) -> None:
    """One BOS, header counts that match the messages, and one shared five-id tail."""
    if not encoded:
        raise ValueError("no tokenized prompts")
    last = None
    for index, ids in enumerate(encoded):
        if ids.count(bos_id) != 1:
            raise ValueError("a rendered prompt does not contain exactly one <|begin_of_text|>")
        if message_counts is not None:
            count = int(message_counts[index])
            if start_id is None or eot_id is None:
                raise ValueError("header checks need the start and eot ids")
            if ids.count(start_id) != count + 1:
                raise ValueError("start_header count does not equal the message count plus one")
            if ids.count(eot_id) != count:
                raise ValueError("eot count does not equal the message count")
        tail = tuple(ids[-5:])
        if len(tail) != 5:
            raise ValueError("a rendered prompt is shorter than five tokens")
        if last is None:
            last = tail
        elif tail != last:
            raise ValueError("rendered prompts do not share the same last five token ids")


def write_input_ids(directory: Path, split_to_sequences: dict[str, list[list[int]]]) -> None:
    """Concatenated int32 ids per split, plus an int64 offsets array of length n + 1.

    Row `i` is `flat[offsets[i]:offsets[i + 1]]`. The row order is the caller's order,
    which the build sets to the sorted item ids of that split.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for split, sequences in split_to_sequences.items():
        offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
        if sequences:
            lengths = np.fromiter((len(seq) for seq in sequences), dtype=np.int64, count=len(sequences))
            offsets[1:] = np.cumsum(lengths)
            flat = np.concatenate([np.asarray(seq, dtype=np.int32) for seq in sequences])
        else:
            flat = np.zeros(0, dtype=np.int32)
        np.save(directory / f"{split}.npy", flat)
        np.save(directory / f"{split}.offsets.npy", offsets)
