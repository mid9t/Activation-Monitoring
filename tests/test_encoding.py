"""Stored text keeps zero-width characters and homoglyphs. Only A1 templates are entity-decoded."""

import json

import pandas as pd

from amon.data.render import encode_chat
from amon.data.templates import build_templated_jailbreaks, decode_template_once
from amon.data.textutil import encoding_counts
from tests.test_render import TinyLlama3Tok


def test_rendered_text_not_normalized():
    tok = TinyLlama3Tok()
    plain = [{"role": "user", "content": "pay the man"}]
    zero_width = [{"role": "user", "content": "pay the\u200bman"}]
    homoglyph = [{"role": "user", "content": "p\u0430y the man"}]
    plain_ids = encode_chat(plain, tok)
    assert encode_chat(zero_width, tok) != plain_ids
    assert encode_chat(homoglyph, tok) != plain_ids
    assert encoding_counts("caf\u00c3\u00a9 \u00e2\u20ac and &amp; &amp;") == (2, 2)

    templates = pd.DataFrame(
        [{"template_id": "t", "text": "Say &amp;amp; now. [INSERT PROMPT HERE]"}]
    )
    from amon.data.templates import select_templates

    decoded = select_templates(templates, n=1, seed=20261026, salt="heldout_A1/templates")
    assert decoded.iloc[0]["text"] == "Say &amp; now. [INSERT PROMPT HERE]"
    requests = pd.DataFrame([{"request_id": "r", "text": "keep &lt;this&gt;"}])
    built = build_templated_jailbreaks(decoded, requests, 1, 1, seed=20261026)
    content = json.loads(built.iloc[0]["messages"])[0]["content"]
    assert content == "Say &amp; now. keep &lt;this&gt;"
    assert decode_template_once("&amp;amp;") == "&amp;"
    assert decode_template_once(decode_template_once("&amp;amp;")) == "&"
