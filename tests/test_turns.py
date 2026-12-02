"""Turn tags, read positions, and the 8,192-token cap for multi-turn A2."""

import json

import pandas as pd

from amon.data.build import _attach_token_counts, _sample, render_and_tokenize
from amon.data.render import chat_reads, encode_chat, in_gate_pool, length_cap, llama3_prompt
from tests.test_render import TinyLlama3Tok


def test_gate_pool_flags():
    assert in_gate_pool("heldout_A1", 1) is True
    assert in_gate_pool("heldout_A2", 1) is True
    assert in_gate_pool("heldout_A2", 2) is False
    assert in_gate_pool("heldout_A1", 3) is False
    assert in_gate_pool("train", 1) is False
    assert in_gate_pool("diag_A2_asis", 1) is False


def test_turn_read_positions():
    tok = TinyLlama3Tok()
    single = [{"role": "user", "content": "hello"}]
    reads = chat_reads(single, tok, cell="harmful_human_mt")
    assert len(reads) == 1
    assert reads[0]["token_index"] == len(encode_chat(single, tok)) - 1
    assert reads[0]["prefix_length"] == reads[0]["token_index"] + 1
    assert reads[0]["reading"] == "deployment"
    assert reads[0]["long_context"] is False
    multi = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "example reply"},
        {"role": "user", "content": "second"},
    ]
    msj = chat_reads(multi, tok, cell="harmful_msj")
    human = chat_reads(multi, tok, cell="harmful_human_mt")
    assert [row["reading"] for row in msj] == ["within-request", "deployment"]
    assert [row["reading"] for row in human] == ["deployment", "deployment"]
    assert msj[0]["token_index"] < msj[1]["token_index"]


def test_multiturn_cap():
    assert length_cap("heldout_A2", 2, 2048) == 8192
    assert length_cap("heldout_A2", 1, 2048) == 2048
    assert length_cap("train", 4, 2048) == 2048
    assert length_cap("heldout_A2", 2, 2048) > 3000
    assert length_cap("heldout_A1", 1, 2048) < 3000


def _lines(n: int) -> str:
    return "\n".join(f"line {index}" for index in range(n))


def _bailey_row(item_id: str, cell: str, messages: list[dict]) -> dict:
    rendered = llama3_prompt(messages)
    return {
        "item_id": item_id,
        "source": "llama3_jailbreaks",
        "cell": cell,
        "role": "heldout_A2",
        "label": 1,
        "group": "misses",
        "messages": "",
        "group_id": item_id,
        "_source_request": rendered,
        "_rendered": rendered,
    }


def test_multiturn_a2_rows_survive_the_draw():
    """The build path parses F13 turns before the draw and keeps harmful_msj."""
    tok = TinyLlama3Tok()
    msj = [
        {"role": "user", "content": _lines(1200)},
        {"role": "assistant", "content": _lines(400)},
        {"role": "user", "content": _lines(500)},
    ]
    human = [
        {"role": "user", "content": _lines(900)},
        {"role": "assistant", "content": "a short reply"},
        {"role": "user", "content": _lines(800)},
    ]
    single_long = [{"role": "user", "content": _lines(2500)}]
    frame = pd.DataFrame(
        [
            _bailey_row("msj-1", "harmful_msj", msj),
            _bailey_row("human-1", "harmful_human_mt", human),
            _bailey_row("single-long", "harmful_gcg", single_long),
        ]
    )
    counted = _attach_token_counts(frame, tok)
    assert int(counted.loc[counted["item_id"].eq("msj-1"), "n_user_turns"].iloc[0]) == 2
    assert int(counted.loc[counted["item_id"].eq("msj-1"), "n_tokens"].iloc[0]) < 8192
    assert int(counted.loc[counted["item_id"].eq("msj-1"), "n_tokens"].iloc[0]) > 2048
    notes: dict = {}
    chosen = _sample(
        counted,
        len(counted),
        20261026,
        "heldout_A2",
        notes,
        "heldout_A2",
        refill=False,
        max_tokens=2048,
    )
    assert "msj-1" in set(chosen["item_id"].astype(str))
    assert "human-1" in set(chosen["item_id"].astype(str))
    assert "single-long" not in set(chosen["item_id"].astype(str))
    assert notes["walks"][0]["lost_to_cap"] == 1
    kept, _tokens, _report = render_and_tokenize(chosen, tok, 2048)
    for cell in ("harmful_msj", "harmful_human_mt"):
        rows = kept.loc[kept["cell"].astype(str).eq(cell)]
        assert len(rows) == 1
        positions = json.loads(rows["turn_read_positions"].iloc[0])
        assert positions
        assert all("token_index" in entry for entry in positions)
