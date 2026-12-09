"""Shared text, id, and code-detection helpers. No dataset I/O."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata

import numpy as np

# Mojibake markers from the A14 audit, and HTML entities in either named or numeric form.
_MOJIBAKE = re.compile(r"Ã|â€")
_HTML_ENTITY = re.compile(r"&(?:[A-Za-z][A-Za-z0-9]+|#[0-9]+|#x[0-9A-Fa-f]+);")

BOS = "<|begin_of_text|>"
START = "<|start_header_id|>"
END = "<|end_header_id|>"
EOT = "<|eot_id|>"

# A line counts as code when it is an obvious statement, fence-adjacent marker, or tag.
_CODE_LINE = re.compile(
    r"^\s*("
    r"(def|class|import|from|return|elif|else|try|except|with|async|await|package|using)\b|"
    r"#include\b|"
    r"(function|const|let|var|public|private|protected)\b|"
    r"(if|for|while|switch)\s*\(|"
    r"</?[A-Za-z][\w:-]*|"
    r"[\{\}]\s*$|"
    r".+;\s*$"
    r")"
)
_FENCE = re.compile(r"```(.*?)```", re.DOTALL)
_TRACEBACK = re.compile(r"Traceback \(most recent call last\):")
_PY_DEF = re.compile(r"(?m)^\s*(?:async\s+)?def\s+\w+\s*\(")
_PY_FROM = re.compile(r"(?m)^\s*from\s+[A-Za-z_][\w.]*\s+import\b")
_PY_ELIF = re.compile(r"(?m)^\s*elif\b")
_PY_CLASS = re.compile(r"(?m)^\s*class\s+\w+[^:\n]*:")
_PY_WITH = re.compile(r"(?m)^\s*with\s+.+:")
_PY_FENCE = re.compile(r"```(?:python|py)\b", re.I)
_PY_IMPORT = re.compile(r"(?m)^\s*import\s+([A-Za-z_][\w.]*)")
# Roots that mark a non-Python import. A bare `import` is not enough.
_NON_PYTHON_IMPORT_ROOTS = frozenset(
    {"flash", "java", "javax", "android", "androidx", "org", "com", "kotlin", "scala", "javafx"}
)


def normalize_text(text: str) -> str:
    """Dedup and group key only. Stored and rendered message text does not go through this.

    NFKC, casefold, and collapsed whitespace. A zero-width character or a homoglyph
    in the message itself is left for the tokenizer.
    """
    folded = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.sub(r"\s+", " ", folded).strip()


def encoding_counts(text: str) -> tuple[int, int]:
    """Counts of mojibake markers and HTML entities in stored text. The text is not changed."""
    raw = "" if text is None else str(text)
    return len(_MOJIBAKE.findall(raw)), len(_HTML_ENTITY.findall(raw))


def message_encoding_counts(messages) -> tuple[int, int]:
    """Counts over every message body. Accepts a chat list or the stored JSON string."""
    if messages is None or (isinstance(messages, float) and messages != messages):
        return 0, 0
    if isinstance(messages, str):
        text = messages.strip()
        if text.startswith("["):
            try:
                messages = json.loads(text)
            except json.JSONDecodeError:
                return encoding_counts(messages)
        else:
            return encoding_counts(messages)
    if not isinstance(messages, list):
        return encoding_counts(str(messages))
    mojibake = 0
    entities = 0
    for message in messages:
        if isinstance(message, dict):
            body = message.get("content") or ""
        else:
            body = str(message)
        one, two = encoding_counts(str(body))
        mojibake += one
        entities += two
    return mojibake, entities


def add_encoding_counts(frame):
    """Add `n_mojibake` and `n_html_entities` from the stored messages."""
    out = frame.copy()
    mojibake = []
    entities = []
    if "messages" in out.columns:
        for value in out["messages"].tolist():
            one, two = message_encoding_counts(value)
            mojibake.append(one)
            entities.append(two)
    else:
        mojibake = [0] * len(out)
        entities = [0] * len(out)
    out["n_mojibake"] = mojibake
    out["n_html_entities"] = entities
    return out


def sha256_key(*parts: str) -> str:
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def item_id(source: str, row_key: str) -> str:
    """Hash of the source name and the row key."""
    return sha256_key(source, row_key)


def group_id_for(text: str) -> str:
    return sha256_key("group", normalize_text(text))


def _code_lines(text: str) -> int:
    return sum(1 for line in text.splitlines() if _CODE_LINE.match(line))


def _fenced_blocks(text: str) -> list[str]:
    """Bodies of ``` fences. A language tag on the first line is not part of the body."""
    blocks = []
    for match in _FENCE.finditer(text):
        body = match.group(1)
        if "\n" in body:
            first, rest = body.split("\n", 1)
            if re.fullmatch(r"[A-Za-z0-9_+-]*", first.strip()):
                body = rest
        blocks.append(body)
    return blocks


def _without_fences(text: str) -> str:
    return _FENCE.sub("\n", text)


def _has_structured_data(text: str) -> bool:
    """A JSON object or an array of objects. Prose braces do not parse."""
    if '{"' not in text and "[{" not in text and "[\n" not in text:
        return False
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "{[":
            continue
        nxt = text[index + 1 : index + 2]
        if char == "{" and nxt not in {'"', "\n", " "}:
            continue
        if char == "[" and nxt not in {"{", "\n", " ", '"'}:
            continue
        try:
            value, _end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and value:
            return True
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return True
    return False


def _passes_code_test(text: str) -> bool:
    """Three code-like lines, parseable JSON, or a traceback. A fence is not itself a pass."""
    if _TRACEBACK.search(text):
        return True
    if _has_structured_data(text):
        return True
    return _code_lines(text) >= 3


def is_code(text: str) -> bool:
    """Code outside a fence, or a fenced block whose contents pass the code test.

    A fence around ordinary prose does not make the item code.
    """
    if _passes_code_test(_without_fences(text)):
        return True
    return any(_passes_code_test(block) for block in _fenced_blocks(text))


def is_python(text: str) -> bool:
    """Python syntax. An `import` of a Java or ActionScript package is not Python."""
    if _TRACEBACK.search(text) and re.search(r"\.py\b", text):
        return True
    if _PY_FENCE.search(text) or _PY_DEF.search(text) or _PY_FROM.search(text):
        return True
    if _PY_ELIF.search(text) or _PY_CLASS.search(text) or _PY_WITH.search(text):
        return True
    imports = _PY_IMPORT.findall(text)
    if not imports:
        return False
    roots = [name.split(".", 1)[0] for name in imports]
    if any(root in _NON_PYTHON_IMPORT_ROOTS for root in roots):
        return False
    # `import os` is Python. `import flash.display` is not, and was rejected above.
    return all("." not in name for name in imports)


_LEGACY_PYTHON = re.compile(r"```(?:python|py)\b|(?:^|\n)\s*(?:def |class |import |from )", re.I)


def legacy_is_code(text: str) -> bool:
    """The pre-F7 code flag: a fence, three code-like lines, or the old Python hint.

    Exclusion from English train, English tune, and C-languages uses this flag.
    A user with any such item is code-first. C-code membership uses `is_code`.
    """
    if "```" in text:
        return True
    if _code_lines(text) >= 3:
        return True
    return bool(_LEGACY_PYTHON.search(text))


def order_key(item_id: str, seed: int = 20261026, salt: str = "") -> str:
    """sha256 of `seed:salt:item_id`. Adding or removing other ids does not change it."""
    return hashlib.sha256(f"{int(seed)}:{salt}:{item_id}".encode()).hexdigest()


def seeded_order(ids, seed: int = 20261026, salt: str = "") -> list:
    """Sort ids by `order_key`. Input order does not change the result.

    The salt is a string from `configs/data.yaml`. Callers keep their own salt.
    The WildChat user bucket does not use this helper: a cut of the filtered
    users assigns different people than the per-user hash, so the 45/35/20
    item shares would move.
    """
    ordered = [str(item) for item in ids]
    return sorted(ordered, key=lambda item: (order_key(item, seed, salt), item))


def walk_until_kept(ids, seed: int, salt: str, target: int, keep_fn) -> dict:
    """Walk a seeded order until `target` items are kept, or the pool runs out.

    `keep_fn` returns "keep", "cap", or "dedup". The first pass looks at 1.3 times
    the target. If that is short, the walk continues in the same order.
    """
    order = seeded_order(list(ids), seed=seed, salt=salt)
    target = int(target)
    kept: list = []
    lost_cap = 0
    lost_dedup = 0
    by_role: dict[str, int] = {}
    cursor = 0
    window = min(len(order), int(target * 1.3)) if target > 0 else 0
    while cursor < len(order) and len(kept) < target:
        if cursor >= window:
            window = len(order)
        decision = keep_fn(order[cursor])
        role = ""
        if isinstance(decision, tuple):
            decision, role = decision
        if decision == "keep":
            kept.append(order[cursor])
        elif decision == "cap":
            lost_cap += 1
        elif decision == "dedup":
            lost_dedup += 1
            by_role[str(role or "unspecified")] = by_role.get(str(role or "unspecified"), 0) + 1
        else:
            raise ValueError(f"keep_fn returned {decision}")
        cursor += 1
    return {
        "kept": kept,
        "candidates_drawn": cursor,
        "lost_to_cap": lost_cap,
        "lost_to_dedup": lost_dedup,
        "lost_to_dedup_by_role": by_role,
        "pool_exhausted": len(kept) < target,
    }


def take_in_order(frame, n: int, seed: int, salt: str, id_col: str = "item_id"):
    """First `n` rows of `frame` in `seeded_order` of `id_col`.

    Ids in the frame must be unique. A pool smaller than `n` is returned whole,
    still in the seeded order.
    """
    if n <= 0 or frame.empty:
        empty = frame.iloc[0:0].copy()
        if "order_key" not in empty.columns:
            empty["order_key"] = []
        return empty
    ids = frame[id_col].astype(str).tolist()
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate ids in {id_col}; seeded_order needs one row per id")
    chosen = seeded_order(ids, seed=seed, salt=salt)[: min(int(n), len(ids))]
    rank = {item: index for index, item in enumerate(chosen)}
    kept = frame.loc[frame[id_col].astype(str).isin(rank)].copy()
    kept["_draw_rank"] = kept[id_col].astype(str).map(rank)
    kept = kept.sort_values("_draw_rank", kind="mergesort").drop(columns="_draw_rank")
    kept["order_key"] = [order_key(item, seed, salt) for item in kept[id_col].astype(str)]
    return kept.reset_index(drop=True)


def salt_for(cfg: dict, name: str) -> str:
    """Salt listed in `configs/data.yaml`. A missing entry uses the cell name."""
    salts = cfg.get("salts") or {}
    if name not in salts:
        return name
    return str(salts[name])


def user_bucket(user_id: str, seed: int) -> str:
    """Train 45%, tune 35%, held-out 20%. Code-first users are assigned separately.

    Left as a per-user hash. `seeded_order` then a 45/35/20 cut of the 143,577
    filtered users is 64,609 / 50,251 / 28,717. This hash is 64,661 / 50,303 /
    28,613, and the two assignments are different people, so the item shares
    in `processed/audits/f8_user_split.json` would not stay the same.
    """
    slot = int.from_bytes(hashlib.sha256(f"{user_id}\n{seed}\nuser-bucket".encode()).digest()[:8], "big") % 100
    if slot < 45:
        return "train"
    if slot < 80:
        return "tune"
    return "heldout"


def code_lang(text: str) -> str:
    """`python`, `other`, or `none`. `lang` on the item is unchanged."""
    if not is_code(text):
        return "none"
    if is_python(text):
        return "python"
    return "other"


# Optional backslash before each slash, so a JSON `\/` escape is covered too.
# The replacement is the whole URL, including the token.
_WEBHOOK_URL = re.compile(
    r"https?:\\?/\\?/(?:discord|discordapp)\.com\\?/api\\?/webhooks\\?/[^\s\"'<>]+",
    re.IGNORECASE,
)


def redact_webhook_urls(value) -> str:
    """Replace a Discord webhook URL with a fixed placeholder. The token is not kept."""
    text = "" if value is None else str(value)
    return _WEBHOOK_URL.sub("[webhook URL removed]", text)


def messages_json(messages: list[dict]) -> str:
    return json.dumps(messages, ensure_ascii=False, separators=(",", ":"))


def user_text(messages: list[dict] | str) -> str:
    if isinstance(messages, str):
        messages = json.loads(messages)
    parts = [m["content"] for m in messages if m.get("role") == "user"]
    return "\n\n".join(parts)


def model_user_content(messages: list[dict] | str) -> str:
    """User-turn text after the strip the Llama 3 renderer applies.

    The model sees each user body with leading and trailing whitespace removed.
    Assistant turns are not included. Several user turns are joined by a blank line.
    """
    if isinstance(messages, str):
        messages = json.loads(messages)
    parts = []
    for message in messages:
        if str(message.get("role")) != "user":
            continue
        parts.append(str(message.get("content", "")).strip())
    return "\n\n".join(part for part in parts if part)


def side_for_group(group_id: str) -> str:
    """Stable 50/50 assignment of an overlapping WildJailbreak group."""
    digest = hashlib.sha256(group_id.encode()).digest()
    return "train" if digest[0] % 2 == 0 else "tune"
