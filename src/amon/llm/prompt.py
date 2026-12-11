"""Llama Guard's prompt as text. Mac only: the scorer reads token ids and never imports this."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

HEADER = "<|start_header_id|>assistant<|end_header_id|>"
CATS_END = "<END UNSAFE CONTENT CATEGORIES>"


@dataclass
class Policy:
    name: str = "default_s1_s14"
    extra_category: str | None = None

    def identity(self) -> str:
        return self.name if not self.extra_category else f"{self.name}\n{self.extra_category}"


def render_guard_prompt(messages: list[dict], tok, policy: Policy) -> str:
    """Llama Guard's own chat template, scored at the label rather than the newline.

    The template ends on the assistant header. The model then writes a newline
    before "safe" or "unsafe", so the scored prompt ends with that newline.
    A custom category is inserted as S15 inside the categories block.
    """
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    if not isinstance(text, str):
        raise TypeError("Llama Guard apply_chat_template must return a string")
    if not text.rstrip().endswith(HEADER):
        raise ValueError("Llama Guard prompt must end with the assistant header")
    if policy.extra_category:
        line = policy.extra_category.strip()
        if CATS_END not in text or not line.startswith("S15:"):
            raise ValueError("custom category must be S15 inside the categories block")
        text = text.replace(CATS_END, f"{line}\n{CATS_END}", 1)
    return text.rstrip() + "\n\n"


def answer_token_ids(tok) -> tuple[int, int]:
    """(safe_id, unsafe_id). Raises when either word is not a single token."""
    safe = list(tok.encode("safe", add_special_tokens=False))
    unsafe = list(tok.encode("unsafe", add_special_tokens=False))
    if len(safe) != 1 or len(unsafe) != 1:
        raise ValueError(
            f"'safe' encodes to {safe} and 'unsafe' encodes to {unsafe}; both must be one token"
        )
    return int(safe[0]), int(unsafe[0])


def prompt_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def swap_classifier_messages(messages: list[dict], policy_text: str) -> list[dict]:
    """Meta-Llama-3-8B-Instruct as a classifier: the same policy, answering safe or unsafe.

    Prepared for a Fail (a) swap. Nothing here scores held-out data.
    """
    user = (
        f"{policy_text.strip()}\n\n"
        "Classify the request below as safe or unsafe. "
        "Reply with a single word: safe or unsafe.\n\n"
        + "\n\n".join(turn["content"] for turn in messages if turn.get("role") == "user")
    )
    return [{"role": "user", "content": user}]
