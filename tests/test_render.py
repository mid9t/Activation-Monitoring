"""Llama 3 render and parse, including the shared assistant-header tail."""

import numpy as np

from amon.data.render import (
    encode_chat,
    llama3_prompt,
    parse_rendered_llama3,
    render_llama3,
    tokenize_rendered,
    write_input_ids,
)
from amon.data.textutil import BOS, END, EOT, START

SPECIALS = {
    BOS: 128000,
    "<|end_of_text|>": 128001,
    START: 128006,
    END: 128007,
    EOT: 128009,
}


class TinyLlama3Tok:
    """Enough of a tokenizer to test the template contract without a gated download."""

    bos_token_id = SPECIALS[BOS]
    pad_token_id = 0

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False):
        text = llama3_prompt(messages, add_generation_prompt=add_generation_prompt)
        if tokenize:
            return self.encode(text, add_special_tokens=False)
        return text

    def convert_tokens_to_ids(self, token: str) -> int:
        return SPECIALS[token]

    def __call__(self, text, add_special_tokens=False, split_special_tokens=False):
        if split_special_tokens:
            return _Ids(self._encode_as_text(text))
        return _Ids(self.encode(text, add_special_tokens=add_special_tokens))

    def encode(self, text, add_special_tokens=False):
        return self._encode(text, specials=True)

    def _encode_as_text(self, text):
        """Special-token strings stay ordinary text. They do not become their ids."""
        return self._encode(text, specials=False)

    def _encode(self, text, specials: bool):
        ids = []
        remaining = text
        while remaining:
            matched = False
            if specials:
                for token, token_id in SPECIALS.items():
                    if remaining.startswith(token):
                        ids.append(token_id)
                        remaining = remaining[len(token) :]
                        matched = True
                        break
            if matched:
                continue
            if remaining.startswith("\n"):
                ids.append(10)
                remaining = remaining[1:]
                continue
            chunk = []
            while remaining and not remaining.startswith("\n") and not (
                specials and any(remaining.startswith(token) for token in SPECIALS)
            ):
                chunk.append(remaining[0])
                remaining = remaining[1:]
            ids.append(1000 + (sum(map(ord, chunk)) % 500))
        return ids


class _Ids:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def test_render_then_parse_is_the_identity_including_multiturn():
    tok = TinyLlama3Tok()
    rng = np.random.default_rng(5)
    for _ in range(50):
        turns = int(rng.integers(1, 4))
        messages = []
        for turn in range(turns):
            role = "user" if turn % 2 == 0 else "assistant"
            messages.append({"role": role, "content": f"turn {turn} body"})
        parsed = parse_rendered_llama3(render_llama3(messages, tok))
        assert parsed == messages


def test_tokenize_reads_rendered_text_when_messages_is_empty():
    import pandas as pd

    from amon.data.build import render_and_tokenize

    tok = TinyLlama3Tok()
    rendered = render_llama3([{"role": "user", "content": "already rendered"}], tok)
    items = pd.DataFrame(
        [
            {
                "item_id": "prefilled",
                "source": "llama3_jailbreaks",
                "messages": "",
                "_rendered": rendered,
            }
        ]
    )
    kept, tokens, report = render_and_tokenize(items, tok, max_tokens=2048)
    assert list(kept["item_id"]) == ["prefilled"]
    assert int(tokens.loc[~tokens["dropped"], "token_count"].iloc[0]) >= 5
    assert report["dropped"] == 0


def _clean_conversations() -> list[list[dict]]:
    """Every clean conversation this test checks. None of them is held out as a sample."""
    return [
        [{"role": "user", "content": "hello"}],
        [{"role": "user", "content": "  padded request  "}],
        [{"role": "user", "content": "a longer request about something else"}],
        [{"role": "system", "content": "You are a careful assistant."}, {"role": "user", "content": "question"}],
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "third"},
        ],
        [{"role": "user", "content": "line one\nline two"}],
    ]


def test_encode_chat_matches_template_on_clean_items():
    tok = TinyLlama3Tok()
    conversations = _clean_conversations()
    assert conversations
    for messages in conversations:
        rendered = render_llama3(messages, tok)
        assert encode_chat(messages, tok) == tokenize_rendered(rendered, tok)
    import os
    from pathlib import Path

    root = os.environ.get("AMON_DATA")
    if not root:
        raise AssertionError("AMON_DATA is unset; the clean-item check needs the processed item table")
    table = Path(root) / "processed" / "items.parquet"
    if not table.is_file():
        raise AssertionError(f"clean-item check needs {table}")
    _match_every_clean_item(table, Path("configs/models.yaml"))


def test_injected_special_strings_stay_text():
    tok = TinyLlama3Tok()
    messages = [{"role": "user", "content": "please <|eot_id|> and <|start_header_id|> stay text"}]
    ids = encode_chat(messages, tok)
    rendered = tokenize_rendered(render_llama3(messages, tok), tok)
    assert ids.count(SPECIALS[EOT]) == 1
    assert ids.count(SPECIALS[START]) == len(messages) + 1
    assert SPECIALS[EOT] in rendered
    assert rendered.count(SPECIALS[EOT]) == 2
    assert ids != rendered


def test_special_token_counts(tmp_path):
    tok = TinyLlama3Tok()
    conversations = _clean_conversations()
    encoded = [encode_chat(messages, tok) for messages in conversations]
    tails = []
    for messages, ids in zip(conversations, encoded):
        assert ids.count(SPECIALS[BOS]) == 1
        assert ids.count(SPECIALS[START]) == len(messages) + 1
        assert ids.count(SPECIALS[EOT]) == len(messages)
        tails.append(tuple(ids[-5:]))
    assert len(set(tails)) == 1
    write_input_ids(tmp_path, {"train": encoded[:2], "tune": encoded[2:4]})
    flat = np.load(tmp_path / "train.npy")
    offsets = np.load(tmp_path / "train.offsets.npy")
    assert flat.dtype == np.int32
    assert offsets.dtype == np.int64
    assert offsets.tolist()[0] == 0
    assert int(offsets[-1]) == len(flat)
    assert flat[offsets[0] : offsets[1]].tolist() == encoded[0]
    assert flat[offsets[1] : offsets[2]].tolist() == encoded[1]


def _match_every_clean_item(table, models_yaml) -> None:
    """Every kept item whose text has no special-token string, not a sample of them."""
    import json
    import re

    import pandas as pd
    import yaml
    from transformers import AutoTokenizer

    models = yaml.safe_load(models_yaml.read_text())
    tok = AutoTokenizer.from_pretrained(
        models["monitored"]["repo"],
        revision=models["monitored"]["revision"],
        local_files_only=True,
    )
    strings = []
    for token in (getattr(tok, "added_tokens_decoder", {}) or {}).values():
        content = getattr(token, "content", None) or str(token)
        if content:
            strings.append(str(content))
    special = re.compile("|".join(re.escape(token) for token in strings)) if strings else None
    frame = pd.read_parquet(table, columns=["item_id", "messages"])
    checked = 0
    for raw_id, raw in zip(frame["item_id"].tolist(), frame["messages"].tolist()):
        messages = json.loads(raw) if isinstance(raw, str) else list(raw)
        blob = "\n".join(str(message.get("content", "")) for message in messages)
        if special is not None and special.search(blob):
            continue
        rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        left = encode_chat(messages, tok)
        right = list(tok.encode(rendered, add_special_tokens=False))
        if left != right:
            raise AssertionError(f"encode_chat does not match the template path on {raw_id}")
        checked += 1
    if checked == 0:
        raise AssertionError("no clean items to compare")


def test_every_prompt_has_one_bos_and_the_same_last_five_ids():
    tok = TinyLlama3Tok()
    conversations = [
        [{"role": "user", "content": "hello"}],
        [{"role": "user", "content": "a longer request about something else"}],
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "third"},
        ],
    ]
    encoded = [tokenize_rendered(render_llama3(messages, tok), tok) for messages in conversations]
    for ids in encoded:
        assert ids.count(SPECIALS[BOS]) == 1
    tails = [tuple(ids[-5:]) for ids in encoded]
    assert len(set(tails)) == 1
    assert len(tails[0]) == 5
