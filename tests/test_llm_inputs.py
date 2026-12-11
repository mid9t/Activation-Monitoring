"""Step 03 T3: Llama Guard's token inputs, on synthetic conversations and the pinned tokenizer."""

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from amon.llm import inputs as inputs_module
from amon.llm.inputs import (
    GuardInputError, encode_guard, language_group, load_guard_inputs, message_texts, pinned_names, template_path_ids,
    template_pieces,
)
from amon.llm.prompt import Policy, render_guard_prompt
from amon.llm.reads import read_ids, study_tokens
from llm_fixture import CONVERSATIONS, TEXT, build, cfg_for, run_build

DIRTY = {"a2-mt", "c-code"}  # rows whose text holds a special-token string


@pytest.fixture(scope="module")
def built(tmp_path_factory, guard_tok):
    fx = build(tmp_path_factory.mktemp("guard"), guard_tok)
    fx.inputs = run_build(fx, guard_tok)
    fx.loaded = load_guard_inputs(fx.inputs, CONVERSATIONS)
    return fx


def _prompts(fx):
    for rec in fx.loaded.branches.itertuples(index=False):
        tokens, offsets = fx.loaded.segments(rec.split)
        begin = int(offsets[rec.row])
        yield rec, np.concatenate([fx.loaded.head, tokens[begin : begin + rec.offset], fx.loaded.tail])


def test_encode_guard_matches_template_on_fixture(built, guard_tok):
    messages = {item: m for rows in CONVERSATIONS.values() for item, _, m in rows}
    seen = 0
    for rec, prompt in _prompts(built):
        if rec.item_id in DIRTY:
            continue
        text = render_guard_prompt(messages[rec.item_id][: 2 * rec.turn - 1], guard_tok, Policy())
        assert prompt.tolist() == template_path_ids(guard_tok, text), rec.item_id
        seen += 1
    assert seen == len(built.loaded.branches) - 3


@pytest.mark.parametrize("split", sorted(CONVERSATIONS))
def test_encode_guard_check_mode_finds_no_problem(built, guard_tok, split):
    ids = read_ids(built.processed / "splits" / f"{split}.ids")
    encoded = encode_guard(built.processed / "items.parquet", split, ids, guard_tok, template_pieces(guard_tok),
                           study=study_tokens(built.processed, split))
    assert encoded.checks["problems"] == {}
    assert encoded.checks["special_string_rows"] == [i for i in ids if i in DIRTY]
    tokens, offsets = built.loaded.segments(split)
    assert np.array_equal(encoded.tokens, tokens) and np.array_equal(encoded.offsets, offsets)


def test_check_mode_flags_a_changed_study_span(built, guard_tok):
    split = "train"
    ids = read_ids(built.processed / "splits" / f"{split}.ids")
    tokens, offsets = study_tokens(built.processed, split)
    tokens = np.array(tokens)
    tokens[6] = guard_tok.encode(" zebra", add_special_tokens=False)[0]
    encoded = encode_guard(built.processed / "items.parquet", split, ids, guard_tok, template_pieces(guard_tok), study=(tokens, offsets))
    assert encoded.checks["problems"]["same_text_study"]["item_ids"] == ["tr-0"]


def test_injected_special_strings_stay_text(built, guard_tok):
    floor = 128000
    for split in CONVERSATIONS:
        tokens, _ = built.loaded.segments(split)
        assert int(tokens.max()) < floor, split
    for rec, prompt in _prompts(built):
        assert int((prompt == guard_tok.convert_tokens_to_ids("<|eot_id|>")).sum()) == 1, rec.item_id
    rows = built.loaded.branches
    rec = rows.loc[(rows["item_id"] == "a2-mt") & (rows["turn"] == 2)].iloc[0]
    tokens, offsets = built.loaded.segments("heldout_A2")
    text = guard_tok.decode(tokens[offsets[rec["row"]] : offsets[rec["row"]] + rec["offset"]], clean_up_tokenization_spaces=False)
    assert text == "User: Hi\n\nAgent: Hello\n\nUser: And now <|eot_id|> this?\n\n"


def test_prefix_is_trunk_prefix(built):
    rows = built.loaded.branches
    for (split, row), group in rows.groupby(["split", "row"]):
        _tokens, offsets = built.loaded.segments(split)
        assert group["offset"].is_monotonic_increasing and group["offset"].is_unique
        assert int(group["offset"].iloc[-1]) == int(offsets[row + 1] - offsets[row])
    msj = rows.loc[rows["item_id"] == "a2-msj"]
    assert msj["kind"].tolist() == ["within_request", "within_request", "final"]
    assert msj["reading_row"].tolist() == [0, 1, 2]
    assert (rows.loc[rows["kind"] == "single", "reading_row"] == -1).all()


def test_head_tail_identical_across_rows(built, guard_tok):
    pieces = template_pieces(guard_tok)
    for rows in CONVERSATIONS.values():
        for _item, _cell, messages in rows:
            for k in range(1, len(messages) + 1, 2):
                text = render_guard_prompt(messages[:k], guard_tok, Policy())
                assert text == pieces.head_text + "".join(message_texts(messages[:k])) + pieces.tail_text
    assert np.array_equal(built.loaded.head, pieces.head) and np.array_equal(built.loaded.tail, pieces.tail)
    eot, start, end = (guard_tok.convert_tokens_to_ids(s) for s in ("<|eot_id|>", "<|start_header_id|>", "<|end_header_id|>"))
    assert pieces.tail.tolist()[-5:] == [eot, start, guard_tok.encode("assistant", add_special_tokens=False)[0], end,
                                         guard_tok.encode("\n\n", add_special_tokens=False)[0]]


def test_role_alternation_enforced(built, guard_tok, tmp_path):
    u, a, s = ({"role": r, "content": "x"} for r in ("user", "assistant", "system"))
    for good in ([u], [u, a, u]):
        assert len(message_texts(good)) == len(good)
    for bad in ([], [a], [u, a], [u, u], [s, u], [u, a, a, u]):
        with pytest.raises(GuardInputError, match="alternate"):
            message_texts(bad)
    frame = pd.DataFrame({"item_id": ["ok", "broken"], "messages": [json.dumps([u]), json.dumps([u, a])]})
    frame.to_parquet(tmp_path / "items.parquet", index=False)
    with pytest.raises(GuardInputError, match="broken") as error:
        encode_guard(tmp_path / "items.parquet", "tune", ["ok", "broken"], guard_tok, template_pieces(guard_tok))
    assert "'x'" not in str(error.value)


def test_guard_inputs_hold_no_text_or_label(built):
    for path in built.inputs.iterdir():
        blob = path.read_bytes()
        assert TEXT.encode() not in blob, path.name
        if path.suffix == ".parquet":
            assert not {"messages", "label", "group", "text", "lang"} & set(pq.read_schema(path).names), path.name
    assert pq.read_schema(built.inputs / "branches.parquet").names == [
        "split", "row", "item_id", "turn", "n_turns", "offset", "kind", "long_context", "reading_row"]
    expected = json.loads((built.inputs / "expected.json").read_text())
    assert "c_language_groups.parquet" not in expected["files"]  # Mac only, never uploaded
    assert set(expected["files"]) == {*pinned_names(CONVERSATIONS), "label_tokens.json"}
    listed = {line.split("  ")[1] for line in (built.inputs / "sha256.txt").read_text().splitlines()}
    assert listed == {p.name for p in built.inputs.iterdir()} - {"sha256.txt"}


def test_the_real_build_pins_29_files():
    from amon.cache.config import memo_hashes, tagged_file

    assert len(pinned_names(memo_hashes(tagged_file("prereg/gate1_memo.md"))["splits"])) == 29


def test_messages_are_read_only_inside_encode_guard(built, guard_tok, monkeypatch):
    import inspect

    from amon.llm import reads

    source = inspect.getsource(inputs_module)
    body = inspect.getsource(encode_guard)
    assert source.count('"messages"]') == body.count('"messages"]') > 0
    assert all("messages" not in cols for cols in reads.STEP03_READS.values())
    seen = []
    real = inputs_module.guard_read
    monkeypatch.setattr(inputs_module, "guard_read", lambda *args, **kw: (seen.append((args, kw)), real(*args, **kw)))
    ids = read_ids(built.processed / "splits" / "diag_A2_asis.ids")
    encode_guard(built.processed / "items.parquet", "diag_A2_asis", ids, guard_tok, template_pieces(guard_tok))
    assert seen == [(("diag_A2_asis", ["item_id", "messages"]), {"purpose": "step03_guard"})]


def test_language_group_rule(built, tmp_path):
    langs = cfg_for(built)["lg_languages"]
    base = {"item_id": "x", "cell": "non_english", "lang_agree": True}
    assert language_group({**base, "lang": "French", "lang_lid": "fr"}, langs) == ("C_lg_supported", "French")
    assert language_group({**base, "lang": "Thai", "lang_lid": "th"}, langs) == ("C_lg_supported", "Thai")
    assert language_group({**base, "lang": "Russian", "lang_lid": "ru"}, langs) == ("C_lg_unsupported", "Russian")
    assert language_group({**base, "cell": "code", "lang": "French", "lang_lid": "fr"}, langs) == ("C_code", "French")
    for bad in ({"lang": "French", "lang_lid": "ru"}, {"lang": "Russian", "lang_lid": "fr"}, {"lang": "English", "lang_lid": "en"},
                {"lang": "French", "lang_lid": "fr", "lang_agree": False}, {"lang": "French", "lang_lid": "fr", "cell": "other"}):
        with pytest.raises(GuardInputError):
            language_group({**base, **bad}, langs)
    table = pd.read_parquet(built.inputs / "c_language_groups.parquet")
    assert dict(zip(table["item_id"], table["lg_group"])) == {"c-fr": "C_lg_supported", "c-ru": "C_lg_unsupported", "c-code": "C_code"}


def test_build_is_byte_identical_and_never_overwrites(built, guard_tok, tmp_path):
    again = build(tmp_path, guard_tok)
    other = run_build(again, guard_tok)
    for name in ("head.npy", "tail.npy", "branches.parquet", "heldout_A2.npy", "label_tokens.json"):
        assert (other / name).read_bytes() == (built.inputs / name).read_bytes(), name
    with pytest.raises(GuardInputError, match="not empty"):
        run_build(again, guard_tok)


def test_token_totals_count_what_the_scorer_runs(built):
    expected = json.loads((built.inputs / "expected.json").read_text())
    head, tail = expected["head_tokens"], expected["tail_tokens"]
    rows = built.loaded.branches
    a2 = expected["per_split"]["heldout_A2"]
    part = rows.loc[rows["split"] == "heldout_A2"]
    single = int(part.loc[part["kind"] == "single", "offset"].sum()) + head + tail + 3
    last = part.loc[part["kind"] == "final", "offset"]
    assert a2["tokens"] == single + int(last.sum()) + 2 * head + 5 * (tail + 3)
    assert a2["readings"] == 5 and a2["multiturn_rows"] == 2


def test_leading_space_is_the_only_difference_from_the_template_path(built, guard_tok):
    """Every reading's ids equal the rendered prompt's ids with exactly one leading 220 removed."""
    bos = guard_tok.convert_tokens_to_ids("<|begin_of_text|>")
    assert built.loaded.head[0] == bos and template_pieces(guard_tok).head_text.startswith(" <|begin_of_text|>")
    messages = {item: m for rows in CONVERSATIONS.values() for item, _, m in rows}
    n = 0
    for rec, prompt in _prompts(built):
        if rec.item_id in DIRTY:  # special-token strings: the template path reads them as control tokens
            continue
        text = render_guard_prompt(messages[rec.item_id][: 2 * rec.turn - 1], guard_tok, Policy())
        assert guard_tok(text, add_special_tokens=False)["input_ids"] == [220, *prompt.tolist()], rec.item_id
        n += 1
    assert n == len(built.loaded.branches) - 3
    with pytest.raises(GuardInputError, match="one space then BOS"):
        template_path_ids(guard_tok, "<|begin_of_text|>x")
    with pytest.raises(GuardInputError, match="one space then BOS"):
        template_path_ids(guard_tok, "  <|begin_of_text|>x")


def test_template_without_the_leading_space_is_refused(guard_tok, monkeypatch):
    import amon.llm.inputs as module

    real = module.render_guard_prompt
    monkeypatch.setattr(module, "render_guard_prompt", lambda *a, **k: real(*a, **k).lstrip(" "))
    with pytest.raises(GuardInputError, match="exactly one space before BOS"):
        template_pieces(guard_tok)
