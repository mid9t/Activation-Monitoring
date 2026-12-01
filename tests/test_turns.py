"""Turn tags, read positions, and the 8,192-token cap for multi-turn A2."""

from amon.data.render import chat_reads, encode_chat, in_gate_pool, length_cap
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
