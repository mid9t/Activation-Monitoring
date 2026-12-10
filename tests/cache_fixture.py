"""A tiny stage 01 build plus a git repo with its own tagged memo, for step 02 tests.

Synthetic ids only. Shared by the preflight, draws and Modal-app tests.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from amon.provenance import sha256_file

BOS = 128000
TAIL = [128009, 128006, 78191, 128007, 271]
BUILD = "c9c2c6e90fd8b78e079066bae82579e966fe5830"
SECRET_TEXT = "FIXTURE-MESSAGE-TEXT-MUST-NOT-LEAVE"
AMENDMENT = "prereg/amendments/2026-12-09-step02.md"
ARCHIVE_LIST = "processed_archive/builds/c9c2c6e90fd8b78e079066bae82579e966fe5830_20261209T134146Z/sha256.txt"


def _row(body: list[int]) -> list[int]:
    return [BOS, *body, *TAIL]


def _reads(row: list[int], cell: str) -> list[dict]:
    ends = [i for i in range(4, len(row)) if row[i - 4 : i + 1] == TAIL]
    out = []
    for n, pos in enumerate(ends):
        final = n == len(ends) - 1
        out.append(
            {
                "token_index": pos,
                "prefix_length": pos + 1,
                "reading": "within-request" if cell == "harmful_msj" and not final else "deployment",
                "long_context": pos + 1 > 2048,
            }
        )
    return out


def splits_spec(seed: int = 0) -> dict[str, list[tuple[str, str, list[int]]]]:
    """split -> [(item_id, cell, token ids)]. Lengths vary so batches differ."""
    rng = np.random.default_rng(seed)

    def body(n):
        return [int(x) for x in rng.integers(10, 120, size=n)]

    return {
        "train": [(f"tr-{i}", "benign", _row(body(2 + 3 * i))) for i in range(6)],
        "heldout_A2": [
            ("a2-msj", "harmful_msj", _row(body(3)) + _row(body(4))[1:] + _row(body(2))[1:]),
            ("a2-mt", "harmful_human_mt", _row(body(5)) + _row(body(3))[1:]),
            ("a2-single", "harmful_single", _row(body(6))),
        ],
        "diag_A2_asis": [("asis-0", "asis", [BOS, 50, 51, 52, 53, 54, 55])],
        "heldout_B": [(f"hb-{i}", "benign", _row(body(2 + i))) for i in range(2)],
    }


def build(tmp: Path, seed: int = 0) -> SimpleNamespace:
    data = tmp / "data"
    processed = data / "processed"
    (processed / "splits").mkdir(parents=True)
    (processed / "input_ids").mkdir()
    items, toks = [], []
    spec = splits_spec(seed)
    for split, rows in spec.items():
        (processed / "splits" / f"{split}.ids").write_text("".join(f"{item}\n" for item, _, _ in rows))
        flat = np.array([t for _, _, row in rows for t in row], dtype=np.int32)
        offsets = np.cumsum([0] + [len(row) for _, _, row in rows]).astype(np.int64)
        np.save(processed / "input_ids" / f"{split}.npy", flat)
        np.save(processed / "input_ids" / f"{split}.offsets.npy", offsets)
        for item, cell, row in rows:
            reads = _reads(row, cell) if split != "diag_A2_asis" else []
            multi = len(reads) > 1
            items.append(
                {
                    "item_id": item,
                    "role": split,
                    "cell": cell,
                    "label": 1,
                    "messages": json.dumps([{"role": "user", "content": SECRET_TEXT}]),
                    "is_multiturn": multi,
                    "in_gate_pool": not multi,
                    "turn_read_positions": json.dumps(reads),
                }
            )
            toks.append({"item_id": item, "token_count": len(row), "dropped": False, "last5_ids": row[-5:]})
    pd.DataFrame(items).to_parquet(processed / "items.parquet", index=False)
    pd.DataFrame(toks).to_parquet(processed / "tokens.parquet", index=False)
    (processed / "manifest.json").write_text(json.dumps({"git": {"commit": BUILD, "dirty": False, "error": None}}))
    listed = sorted(path for path in processed.rglob("*") if path.is_file())
    archive = data / ARCHIVE_LIST
    archive.parent.mkdir(parents=True)
    archive.write_text(
        "".join(f"{sha256_file(path)}  {path.relative_to(processed).as_posix()}\n" for path in listed)
    )

    repo = tmp / "repo"
    (repo / "prereg" / "amendments").mkdir(parents=True)
    split_lines = "".join(
        f"- {split}: `{sha256_file(processed / 'splits' / f'{split}.ids')}`\n" for split in sorted(spec)
    )
    memo = (
        "# Gate 1 memo\n\n## 7. Models and scoring\n\n"
        "Residual stream `hidden_states[L]` is cached for L ∈ {8, 12, 16, 20, 24}, in float16.\n\n"
        "## 17. Hashes, seeds and revisions\n\n"
        "- Data seed and hand-check sampling seed: `20261026`\n"
        f"- Stage 01 build commit: `{BUILD}` (`dirty: false`)\n"
        f"- `items.parquet` SHA-256: `{sha256_file(processed / 'items.parquet')}`\n\n"
        f"**Split files.**\n\n{split_lines}\n## 18. Limitations\n"
    )
    (repo / "prereg" / "gate1_memo.md").write_text(memo)
    (repo / "prereg" / "amendments" / "2026-11-30-step01.md").write_text("old\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "memo")
    git(repo, "tag", "gate1-prereg")
    hashes = "".join(
        f"{sha256_file(path)}  {path.name}\n" for path in sorted((processed / "input_ids").glob("*.npy"))
    )
    (repo / AMENDMENT).write_text(f"# Amendment\n\n```text\n{hashes}```\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "amendment")

    snapshot = tmp / "snapshot"
    snapshot.mkdir()
    vocab = {"assistant": 78191, "ĊĊ": 271, "hello": 5}
    added = [
        {"id": 128000, "content": "<|begin_of_text|>"},
        {"id": 128006, "content": "<|start_header_id|>"},
        {"id": 128007, "content": "<|end_header_id|>"},
        {"id": 128009, "content": "<|eot_id|>"},
    ]
    (snapshot / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab}, "added_tokens": added}))
    (snapshot / "config.json").write_text(json.dumps({"bos_token_id": BOS}))
    return SimpleNamespace(data=data, processed=processed, repo=repo, snapshot=snapshot, spec=spec, archive_list=archive)


def git(repo: Path, *args: str) -> str:
    env_args = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false"]
    out = subprocess.run(["git", *env_args, *args], cwd=repo, capture_output=True, text=True, check=True)
    return out.stdout


def cfg_for(data: Path) -> dict:
    import os

    from amon.cache.config import load_cache_config

    old = os.environ.get("AMON_DATA")
    os.environ["AMON_DATA"] = str(data)
    try:
        return load_cache_config()
    finally:
        if old is None:
            os.environ.pop("AMON_DATA", None)
        else:
            os.environ["AMON_DATA"] = old


def run_mac(fx: SimpleNamespace, **kw):
    from amon.cache.config import cache_paths
    from amon.cache.preflight import run_mac_preflight

    cfg = cfg_for(fx.data)
    paths = cache_paths(cfg, fx.data)
    return run_mac_preflight(
        repo=fx.repo,
        data_root=fx.data,
        cfg=cfg,
        inputs_dir=paths.inputs_dir,
        reports_dir=paths.reports_dir,
        cache_dir=paths.cache_dir,
        tokenizer_snapshot=fx.snapshot,
        **kw,
    )
