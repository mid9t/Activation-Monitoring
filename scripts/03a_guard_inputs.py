"""Stage 03a. Build Llama Guard's token inputs on the Mac, then run the preflight.

    python scripts/03a_guard_inputs.py build
        Writes $AMON_DATA/guard_inputs/<model>/<build>/ from a clean tree. Never overwrites.

Token ids only reach the output: `messages` is read inside encode_guard and nowhere else.
"""

from __future__ import annotations

import argparse
import os

from amon.cache.config import forbidden_output, memo_hashes, tagged_file
from amon.cache.preflight import pinned_snapshot
from amon.config import repo_root
from amon.llm.config import llm_paths, load_llm_config
from amon.llm.inputs import build_guard_inputs
from amon.provenance import git_state, require_clean_tree


def load_guard_tokenizer(cfg: dict):
    """The pinned Llama Guard tokenizer, from the local cache only."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg["guard"]["repo"], revision=cfg["guard"]["revision"], local_files_only=True)


def build() -> int:
    require_clean_tree()
    cfg = load_llm_config()
    paths = llm_paths(cfg)
    for path in paths.outputs():
        hit = forbidden_output(path, paths.data_root)
        if hit:
            raise SystemExit(f"output {path} resolves under {hit}")
    snapshot = pinned_snapshot(cfg["guard"]["repo"], cfg["guard"]["revision"])
    if snapshot is None:
        raise SystemExit("the pinned Llama Guard tokenizer is not in the local cache; nothing is downloaded here")
    expected = build_guard_inputs(
        data_root=paths.data_root, inputs_dir=paths.inputs_dir, cfg=cfg,
        memo=memo_hashes(tagged_file("prereg/gate1_memo.md")), tok=load_guard_tokenizer(cfg),
        tokenizer_dir=snapshot, git=git_state(),
    )
    print("totals", expected["totals"])
    print("wrote", paths.inputs_dir)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("build")
    args = parser.parse_args(argv)
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    return {"build": build}[args.mode]()


if __name__ == "__main__":
    raise SystemExit(main())
