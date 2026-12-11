"""Stage 03. Llama Guard scoring, per docs/Step 03 design Llama Guard scoring.md.

    python scripts/03_score_llamaguard.py policy-review --scores PATH --out PATH
        Memo section 7's policy review: train-val ids, log-odds and first category, no text.

The policy comes only from configs/llm.yaml. Train-val is scored first, and no other split is
scored until the train-val manifest records the same policy hash.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from amon.llm import Policy, prompt_hash
from amon.llm.config import llm_paths, load_llm_config
from amon.llm.policy_review import write_policy_review


def _require_policy_decision(paths, sha: str, llm_cfg: dict, policy: Policy) -> None:
    if not llm_cfg.get("policy_decided"):
        raise SystemExit(
            "policy_decided is false. Commit the policy decision before scoring roles other than trainval."
        )
    manifest_path = _trainval_manifest(paths, sha)
    if not manifest_path.is_file():
        raise SystemExit(f"missing train-val manifest at {manifest_path}")
    recorded = json.loads(manifest_path.read_text()).get("policy_sha256")
    if recorded != prompt_hash(policy.identity()):
        raise SystemExit("train-val policy_sha256 does not match configs/llm.yaml")


def _trainval_manifest(paths, sha: str) -> Path:
    name = "03_llm_trainval.json"
    candidates = []
    if os.environ.get("AMON_MANIFESTS_DIR"):
        candidates.append(Path(os.environ["AMON_MANIFESTS_DIR"]) / name)
    if hasattr(paths, "out_dir"):
        candidates.append(Path(paths.out_dir) / "trainval" / "manifest.json")
    for path in candidates:
        if path.is_file():
            return path
    if not candidates:
        raise SystemExit("no train-val manifest location is known")
    return candidates[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    review = sub.add_parser("policy-review")
    review.add_argument("--scores", type=Path, default=None)
    review.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    cfg = load_llm_config()
    paths = llm_paths(cfg)
    scores = args.scores or paths.out_dir / "trainval" / "scores.parquet"
    dest = args.out or paths.out_dir / "policy_review.csv"
    count = write_policy_review(paths.data_root, scores, dest, cfg)
    print(f"wrote {count} missed harmful train-val ids to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
