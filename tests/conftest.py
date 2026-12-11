"""Shared fixtures. The pinned Llama Guard tokenizer comes from the local cache only."""

import pytest


@pytest.fixture(scope="session")
def guard_tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        "meta-llama/Llama-Guard-3-8B", revision="7327bd9f6efbbe6101dc6cc4736302b3cbb6e425", local_files_only=True
    )
