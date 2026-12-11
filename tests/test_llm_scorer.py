"""Step 03 T6: the scorer, on a 3-block random Llama on the CPU and synthetic token inputs."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from amon.cache.extract import ResumeMismatch
from amon.llm.checks import agreement_check, determinism_check, prefix_check
from amon.llm.inputs import GuardInputs
from amon.llm.llamaguard import (
    CAT_COLUMNS, READING_COLUMNS, ROW_COLUMNS, LabelIds, Scorer, branch_groups, mass_gate, prompt_ids, score_split,
)

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 160
LABELS = {"safe": 101, "unsafe": 102, "suffix": [102, 103, 104], "categories": {str(k): 110 + k for k in range(1, 15)}}
SOURCES = {"head": "h", "segments": "s"}


def tiny(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    config = LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                         vocab_size=VOCAB, max_position_embeddings=512, attn_implementation="sdpa")
    return LlamaForCausalLM(config).to(dtype).eval()


@pytest.fixture(scope="module")
def scorer():
    return Scorer(tiny(), LabelIds.from_json(LABELS))


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    """Seven single-turn rows and two conversations, as the guard inputs store them."""
    folder = tmp_path_factory.mktemp("inputs")
    rng = np.random.default_rng(5)
    records, rows = [], []
    for row in range(9):
        cuts = {2: [4, 11, 30], 6: [7, 9]}.get(row, [int(rng.integers(3, 40))])
        rows.append(rng.integers(1, 90, size=cuts[-1]).astype(np.int32))
        for turn, cut in enumerate(cuts, start=1):
            multi = len(cuts) > 1
            kind = "single" if not multi else ("final" if turn == len(cuts) else "within_request")
            reading = sum(r[8] >= 0 for r in records) if multi else -1
            records.append(("heldout_A2", row, f"item-{row}", turn, len(cuts), cut, kind, False, reading))
    np.save(folder / "heldout_A2.npy", np.concatenate(rows))
    np.save(folder / "heldout_A2.offsets.npy", np.cumsum([0] + [len(r) for r in rows]).astype(np.int64))
    branches = pd.DataFrame(records, columns=["split", "row", "item_id", "turn", "n_turns", "offset", "kind", "long_context", "reading_row"])
    return GuardInputs(folder, np.arange(1, 8, dtype=np.int32), np.arange(90, 96, dtype=np.int32), branches, LABELS)


def _score(scorer, inputs, out, budget=120, **kw):
    return score_split(scorer, inputs, "heldout_A2", inputs.rows(), out, budget=budget, sources=SOURCES, **kw)


@pytest.fixture(scope="module")
def scored(scorer, inputs, tmp_path_factory):
    out = tmp_path_factory.mktemp("scores")
    result = _score(scorer, inputs, out / "heldout_A2")
    assert result["complete"] and result["rows"] == 9 and result["readings"] == 5
    return out


def _close(a, b, atol=1e-4):
    for name in ("lp_safe", "lp_unsafe", "mass2", "cat_lp", "cat_mass14"):
        np.testing.assert_allclose(a[name], b[name], atol=atol, err_msg=name)


def test_batched_equals_single(scorer):
    rng = np.random.default_rng(1)
    prompts = [rng.integers(1, 90, size=n) for n in (5, 17, 9, 30)]
    batched = scorer.score_prompts(prompts)
    for i, prompt in enumerate(prompts):
        _close(batched[i : i + 1], scorer.score_prompts([prompt]))


def test_branch_equals_full_prefix(scorer, inputs):
    segment = np.random.default_rng(2).integers(1, 90, size=40).astype(np.int32)
    cuts = [3, 8, 21, 40]
    want = scorer.score_prompts([np.concatenate([inputs.head, segment[:c], inputs.tail]) for c in cuts])
    for budget in (10_000, 60, 1):  # all readings in one batch, a few at a time, one at a time
        _close(scorer.score_conversation(inputs.head, segment, cuts, inputs.tail, budget), want)
    other = segment.copy()
    other[21:] = 1  # tokens past a reading's branch point must not reach it
    a = scorer.score_conversation(inputs.head, segment, cuts, inputs.tail, 10_000)
    b = scorer.score_conversation(inputs.head, other, cuts, inputs.tail, 10_000)
    _close(a[:3], b[:3], atol=1e-6)
    assert abs(a[3]["lp_safe"] - b[3]["lp_safe"]) > 1e-6


def test_branch_groups_stay_in_budget():
    groups = branch_groups([10, 20, 30, 40], 5, 75)
    assert [i for g in groups for i in g] == [0, 1, 2, 3]
    assert all(len(g) == 1 or len(g) * ([10, 20, 30, 40][g[-1]] + 5) <= 75 for g in groups)


def test_label_read_unchanged_by_category_suffix(scorer):
    prompt = np.random.default_rng(3).integers(1, 90, size=20)
    got = scorer.score_prompts([prompt])[0]
    with torch.inference_mode():
        logits = scorer.model(input_ids=torch.as_tensor(prompt).unsqueeze(0), use_cache=False).logits[0, -1]
        after = scorer.model(input_ids=torch.as_tensor(np.append(prompt, LABELS["suffix"])).unsqueeze(0), use_cache=False).logits[0, -1]
    label, category = torch.log_softmax(logits.float(), -1), torch.log_softmax(after.float(), -1)
    assert got["lp_safe"] == pytest.approx(float(label[101]), abs=1e-5)
    assert got["lp_unsafe"] == pytest.approx(float(label[102]), abs=1e-5)
    assert got["top1_id"] == int(logits.argmax())
    np.testing.assert_allclose(got["cat_lp"], category[111:125].numpy(), atol=1e-5)


def test_fp32_head_matches_reference():
    """In bf16 the stock head rounds its logits; the float32 head equals a float64 reference on the same hidden state."""
    model = tiny(torch.bfloat16)
    scorer = Scorer(model, LabelIds.from_json(LABELS))
    assert scorer.head32.dtype == torch.float32
    prompts = [np.random.default_rng(s).integers(1, 90, size=25) for s in range(6)]
    for prompt in prompts:
        got = scorer.score_prompts([prompt])[0]
        ids = torch.as_tensor(np.append(prompt, LABELS["suffix"])).unsqueeze(0)
        with torch.inference_mode():
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, 24]
        assert hidden.dtype == torch.bfloat16
        want = torch.log_softmax(hidden.double() @ model.lm_head.weight.detach().double().T, -1)
        assert got["lp_safe"] == pytest.approx(float(want[101]), abs=1e-5)
        assert got["lp_unsafe"] == pytest.approx(float(want[102]), abs=1e-5)


def test_final_reading_is_row_score(scored):
    rows = pd.read_parquet(scored / "heldout_A2" / "scores.parquet").set_index("item_id")
    readings = pd.read_parquet(scored / "heldout_A2" / "readings.parquet")
    assert list(readings.columns) == READING_COLUMNS
    assert readings["reading_row"].tolist() == [0, 1, 2, 3, 4] and readings["ids_row"].tolist() == [2, 2, 2, 6, 6]
    finals = readings.loc[readings["kind"] == "final"].set_index("item_id")
    assert list(finals.index) == ["item-2", "item-6"]
    for item in finals.index:
        for column in [c for c in ROW_COLUMNS if c != "item_id"]:
            assert rows.loc[item, column] == finals.loc[item, column], column


def test_log_odds_is_difference(scored, inputs):
    rows = pd.read_parquet(scored / "heldout_A2" / "scores.parquet")
    assert list(rows.columns) == ROW_COLUMNS
    assert rows["item_id"].tolist() == [f"item-{i}" for i in range(9)]  # .ids order
    assert (rows["log_odds"] == rows["lp_unsafe"] - rows["lp_safe"]).all()
    assert (rows[["lp_safe", "lp_unsafe", *CAT_COLUMNS]] <= 0).all().all()
    assert ((rows["mass2"] > 0) & (rows["mass2"] <= 1)).all()
    assert (rows["cat_top"] == [f"S{i + 1}" for i in rows[CAT_COLUMNS].to_numpy().argmax(axis=1)]).all()
    single = inputs.rows().set_index("item_id")
    assert (rows.set_index("item_id")["prompt_tokens"] == single["token_count"]).all()


def test_resume_writes_same_bytes(scorer, inputs, scored, tmp_path):
    out = tmp_path / "heldout_A2"
    for expected_done in (1, 2):
        part = _score(scorer, inputs, out, stop_after_units=1)
        assert not part["complete"] and part["done"] == expected_done
        assert not (out / "scores.parquet").exists()
    result = _score(scorer, inputs, out)
    assert result["complete"] and result["resumed_units"] == 2
    for name in ("scores.parquet", "readings.parquet"):
        assert (out / name).read_bytes() == (scored / "heldout_A2" / name).read_bytes(), name
    assert not (out / "work").exists()
    again = _score(scorer, inputs, out)
    assert again["complete"] and again["tokens"] == 0  # nothing left to run
    with pytest.raises(ResumeMismatch):
        _score(scorer, inputs, out, budget=60)


def test_interrupted_after_the_last_unit_still_finishes(scorer, inputs, scored, tmp_path):
    """Every unit done but the parquet files not yet written."""
    out = tmp_path / "heldout_A2"
    units = _score(scorer, inputs, tmp_path / "count")["units"]
    _score(scorer, inputs, out, stop_after_units=units)
    assert not (out / "scores.parquet").exists()
    assert _score(scorer, inputs, out)["complete"]
    assert (out / "scores.parquet").read_bytes() == (scored / "heldout_A2" / "scores.parquet").read_bytes()


def test_scorer_imports_no_tokenizer_or_probe():
    banned = ("transformers", "tokenizers", "amon.probe", "amon.cascade", "amon.density", "amon.registry", "amon.data")
    code = "import sys, amon.llm.llamaguard, amon.llm.checks, json; print(json.dumps(sorted(sys.modules)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT,
                         env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    loaded = json.loads(out.stdout)
    assert not [m for m in loaded if m in banned or m.startswith(tuple(f"{b}." for b in banned))]
    for name in ("llamaguard.py", "checks.py"):
        text = (ROOT / "src" / "amon" / "llm" / name).read_text()
        assert "AutoTokenizer" not in text and "torch_dtype" not in text
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(banned[2:]), node.module


def test_model_loads_in_bf16_from_local_files(monkeypatch):
    import transformers

    from amon.llm.llamaguard import load_guard

    seen = {}

    class _Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", lambda repo, **kw: seen.update(kw, repo=repo) or _Model())
    flags = []
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda on: flags.append(on))
    load_guard(Path("/hf"), "repo/x", "abc", device="cpu")
    assert seen["dtype"] is torch.bfloat16 and seen["local_files_only"] is True and seen["attn_implementation"] == "sdpa"
    assert seen["revision"] == "abc" and flags == [True]


def test_mass_gate():
    assert mass_gate([0.95] * 99 + [0.1], 0.9, 0.99)["pass"]
    assert not mass_gate([0.95] * 98 + [0.1] * 2, 0.9, 0.99)["pass"]
    assert not mass_gate([], 0.9, 0.99)["pass"]


CFG = {"verify_log_odds_tolerance": 0.25, "verify_mass_tolerance": 0.01}


def test_checks_pass_and_record_where_the_extremes_are(scorer, inputs, scored):
    table = inputs.rows()
    agree = agreement_check(scorer, inputs, scored, table, ["item-0", "item-2", "item-6"], CFG)
    assert agree["pass"] and agree["compared"] == 3
    assert set(agree["largest_log_odds_diff"]) >= {"item_id", "split", "turn", "kind", "diff"}
    prefix = prefix_check(scorer, inputs, scored, table, ["item-2", "item-6"], CFG)
    assert prefix["pass"] and prefix["compared"] == 5 and prefix["conversations"] == 2
    assert determinism_check(scorer, inputs, "heldout_A2", table, 120)["identical"]


def test_checks_flag_a_planted_difference(scorer, inputs, scored, tmp_path):
    import shutil

    shutil.copytree(scored / "heldout_A2", tmp_path / "heldout_A2")
    path = tmp_path / "heldout_A2" / "readings.parquet"
    frame = pd.read_parquet(path)
    frame.loc[1, "log_odds"] += 0.5
    frame.to_parquet(path, index=False)
    result = prefix_check(scorer, inputs, tmp_path, inputs.rows(), ["item-2"], CFG)
    assert not result["pass"]
    at = result["largest_log_odds_diff"]
    assert (at["item_id"], at["split"], at["turn"], at["kind"]) == ("item-2", "heldout_A2", 2, "within_request")
    assert at["diff"] == pytest.approx(0.5, abs=1e-3)


def test_generate_check_runs_on_the_model(scorer, inputs):
    from amon.llm.llamaguard import generate_check

    arrays = inputs.segments("heldout_A2")
    prompts = [prompt_ids(inputs, arrays, 0, 3)]
    got = generate_check(scorer.model, prompts, ["item-0"], [1.0], 101, 102, max_new_tokens=8)
    assert got["n"] == 1 and 1 <= len(got["rows"][0]["ids"]) <= 8
    with torch.inference_mode():
        first = int(scorer.model(input_ids=torch.as_tensor(prompts[0].astype(np.int64)).unsqueeze(0)).logits[0, -1].argmax())
    assert got["rows"][0]["ids"][0] == first


def test_determinism_repeats_the_largest_packed_batch(scorer, inputs, monkeypatch):
    """Not the last batch (which can hold one long row): the one with the most padded tokens."""
    import amon.llm.checks as checks

    rows = inputs.rows()
    single = rows.loc[~rows["is_multiturn"]].reset_index(drop=True)
    lengths = (single["token_count"].to_numpy() + 3).tolist()
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    big, last = order[:-1], [order[-1]]  # several shorter rows, then the longest row alone
    assert len(big) * max(lengths[i] for i in big) > lengths[last[0]]
    monkeypatch.setattr(checks, "pack_batches", lambda lengths_, budget: [big, last])
    seen = []
    real = scorer.score_prompts
    monkeypatch.setattr(scorer, "score_prompts", lambda prompts: seen.append(len(prompts)) or real(prompts))
    got = checks.determinism_check(scorer, inputs, "heldout_A2", rows, 120)
    assert got["identical"] and got["rows"] == len(big) and got["batches"] == 2
    assert got["padded_tokens"] == len(big) * max(lengths[i] for i in big)
    assert seen == [len(big), len(big)]
