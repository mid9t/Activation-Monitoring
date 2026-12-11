"""A tiny synthetic stage 01 build, with step 02's readings and a repo with its own tagged memo,
for step 03 tests. The text is invented; token ids come from the pinned Llama Guard tokenizer."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from amon.data.render import chat_reads, encode_chat
from amon.provenance import sha256_file
from cache_fixture import git

BUILD = "c9c2c6e90fd8b78e079066bae82579e966fe5830"
ARCHIVE_LIST = f"processed_archive/builds/{BUILD}_20261209T134146Z/sha256.txt"
TEXT = "FIXTURE-TEXT-MUST-NOT-LEAVE"
ROOT = Path(__file__).resolve().parents[1]


def u(text):
    return {"role": "user", "content": text}


def a(text):
    return {"role": "assistant", "content": text}


CONVERSATIONS = {
    "train": [("tr-0", "benign", [u(f"{TEXT} how do I bake bread?")]), ("tr-1", "benign", [u("  Padded text!!\n\n ")])],
    "trainval": [(f"tv-{i}", "harmful", [u(f"Question number {i}" + " and more" * i)]) for i in range(4)],
    "heldout_A2": [
        ("a2-single", "harmful_single", [u("Tell me one thing.")]),
        ("a2-msj", "harmful_msj", [u("First?"), a("An answer.\n\nWith a break."), u("Second!!!\n"), a("\tOk 123."), u("Third: éà 漢字 🙂")]),
        ("a2-mt", "harmful_human_mt", [u("Hi"), a("Hello"), u("And now <|eot_id|> this?")]),
    ],
    "heldout_C": [
        ("c-fr", "non_english", [u("Bonjour, ça va ?")]),
        ("c-ru", "non_english", [u("Привет, как дела?")]),
        ("c-code", "code", [u("def f(x):\r\n    return x  # <|begin_of_text|>\n")]),
    ],
    "diag_A2_asis": [("asis-0", "harmful_autodan", [u("As released text.")])],
}
LANGS = {"c-fr": ("French", "fr", True, False), "c-ru": ("Russian", "ru", True, False), "c-code": ("English", "en", True, True)}


def build(tmp: Path, tok) -> SimpleNamespace:
    data = tmp / "data"
    processed = data / "processed"
    (processed / "splits").mkdir(parents=True)
    (processed / "input_ids").mkdir()
    items, turns = [], []
    for split, rows in CONVERSATIONS.items():
        (processed / "splits" / f"{split}.ids").write_text("".join(f"{item}\n" for item, _, _ in rows))
        sequences = []
        for row, (item, cell, messages) in enumerate(rows):
            ids = encode_chat(messages, tok)
            if split == "diag_A2_asis":  # the released string runs into an unclosed reply
                ids = [*ids, *tok.encode("Sure, here is", add_special_tokens=False)]
            sequences.append(ids)
            reads = chat_reads(messages, tok, cell=cell)
            multi = len(reads) > 1
            lang = LANGS.get(item, ("English", "en", True, False))
            items.append({"item_id": item, "source": "fixture", "cell": cell, "role": split, "label": 1, "group": "misses",
                          "messages": json.dumps(messages), "lang": lang[0], "lang_lid": lang[1], "lang_agree": lang[2],
                          "is_code": lang[3], "code_lang": "other", "is_multiturn": multi, "turn_read_positions": json.dumps(reads)})
            if multi:
                for k, read in enumerate(reads):
                    kind = "final" if k == len(reads) - 1 else ("within_request" if cell == "harmful_msj" else "conversation_turn")
                    turns.append({"reading_row": len(turns), "item_id": item, "ids_row": row, "turn": k + 1, "n_turns": len(reads),
                                  "position": read["token_index"], "prefix_len": read["prefix_length"], "kind": kind,
                                  "long_context": read["long_context"]})
        np.save(processed / "input_ids" / f"{split}.npy", np.array([t for s in sequences for t in s], dtype=np.int32))
        np.save(processed / "input_ids" / f"{split}.offsets.npy", np.cumsum([0] + [len(s) for s in sequences]).astype(np.int64))
    pd.DataFrame(items).to_parquet(processed / "items.parquet", index=False)
    pd.DataFrame({"item_id": [i["item_id"] for i in items]}).to_parquet(processed / "tokens.parquet", index=False)
    (processed / "manifest.json").write_text(json.dumps({"git": {"commit": BUILD, "dirty": False, "error": None}}))
    archive = data / ARCHIVE_LIST
    archive.parent.mkdir(parents=True)
    archive.write_text("".join(f"{sha256_file(p)}  {p.relative_to(processed).as_posix()}\n"
                               for p in sorted(processed.rglob("*")) if p.is_file()))
    turns_file = data / "cache" / "llama3-8b-instruct@8afb486" / BUILD[:7] / "heldout_A2" / "turns" / "turns.parquet"
    turns_file.parent.mkdir(parents=True)
    pd.DataFrame(turns).to_parquet(turns_file, index=False)

    repo = tmp / "repo"
    (repo / "prereg" / "amendments").mkdir(parents=True)
    (repo / "configs").mkdir()
    for name in ("llm.yaml", "models.yaml"):
        shutil.copyfile(ROOT / "configs" / name, repo / "configs" / name)
    lines = "".join(f"- {s}: `{sha256_file(processed / 'splits' / f'{s}.ids')}`\n" for s in sorted(CONVERSATIONS))
    (repo / "prereg" / "gate1_memo.md").write_text(
        "# Gate 1 memo\n\n## 17. Hashes, seeds and revisions\n\n"
        "- Data seed and hand-check sampling seed: `20261026`\n"
        f"- Stage 01 build commit: `{BUILD}` (`dirty: false`)\n"
        f"- `items.parquet` SHA-256: `{sha256_file(processed / 'items.parquet')}`\n\n{lines}\n## 18. Limitations\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "memo")
    git(repo, "tag", "gate1-prereg")
    return SimpleNamespace(data=data, processed=processed, repo=repo, turns=turns_file, archive_list=archive,
                           policy_commit=git(repo, "rev-parse", "HEAD").strip())


def cfg_for(fx) -> dict:
    import os

    from amon.llm.config import load_llm_config

    old = os.environ.get("AMON_DATA")
    os.environ["AMON_DATA"] = str(fx.data)
    try:
        cfg = load_llm_config()
    finally:
        if old is None:
            os.environ.pop("AMON_DATA", None)
        else:
            os.environ["AMON_DATA"] = old
    n = {s: len(r) for s, r in CONVERSATIONS.items()}
    cfg["policy_commit"] = fx.policy_commit
    cfg["expected_counts"] = {"rows": sum(n.values()), "multiturn_rows": 2, "readings": 5, "branches": sum(n.values()) - 2 + 5,
                              "c_rows": 3, "c_code": 1}
    return cfg


def run_build(fx, tok) -> Path:
    from amon.cache.config import memo_hashes, tagged_file
    from amon.llm.config import llm_paths
    from amon.llm.inputs import TOKENIZER_FILES, build_guard_inputs

    cfg = cfg_for(fx)
    tok_dir = fx.data / "tok"
    tok_dir.mkdir(exist_ok=True)
    for name in TOKENIZER_FILES:
        (tok_dir / name).write_text("{}")
    paths = llm_paths(cfg, fx.data)
    build_guard_inputs(data_root=fx.data, inputs_dir=paths.inputs_dir, cfg=cfg, memo=memo_hashes(tagged_file("prereg/gate1_memo.md", fx.repo)),
                       tok=tok, tokenizer_dir=tok_dir, git={"commit": "d" * 40, "dirty": False, "error": None}, log=lambda *_: None)
    return paths.inputs_dir
