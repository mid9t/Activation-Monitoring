"""Stage 02. Activation caching, per docs/Step 02 design activation caching.md.

    python scripts/02_cache_activations.py preflight
        Checks 1 to 8 on $AMON_DATA/processed/. Writes cache_inputs/c9c2c6e/ and
        reports/step02/preflight.json. Refuses a dirty tree.
    python scripts/02_cache_activations.py local --out DIR [--inputs DIR] [--limit N]
        The Modal job's code on the CPU with a tiny random Llama, for testing the path.
    python scripts/02_cache_activations.py verify [--cache DIR] [--inputs DIR]
        The file checks on a pulled cache; writes verify/report.json and
        reports/step02/cache_report.md.

Modal runs go through src/amon/cache/modal_app.py (modal run ... --mode smoke|full).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from amon.cache.config import cache_paths, forbidden_output, load_cache_config
from amon.cache.modal_app import REPO_ID, REVISION, run_job
from amon.cache.preflight import PreflightError, pinned_snapshot, run_mac_preflight
from amon.cache.verify import cache_report_md, verify_files, write_report
from amon.config import repo_root


def tiny_llama(max_layer: int, seed: int = 0):
    """A random Llama with the real vocabulary size, so stored ids embed. CPU, float32.
    It has two blocks past `max_layer`, like the real model, so the hooks check applies."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=max_layer + 2,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=128256,
        max_position_embeddings=8192,
        attn_implementation="sdpa",
    )
    torch.manual_seed(seed)
    return LlamaForCausalLM(config).eval()


def run_local(*, inputs_dir: Path, out_dir: Path, data_root: Path, cfg: dict, limit: int = 0) -> dict:
    hit = forbidden_output(out_dir, data_root)
    if hit:
        raise SystemExit(f"--out resolves under {hit}")
    max_layer = max(int(layer) for layer in cfg["layers"])
    return run_job(
        inputs_dir=inputs_dir, out_dir=out_dir, data_root=data_root, cfg=cfg,
        model_loader=lambda: tiny_llama(max_layer), gpu_name=None, limit=limit,
    )


def run_verify(*, cache_dir: Path, inputs_dir: Path, cfg: dict, reports_dir: Path,
               hidden: int = 4096, expect_modal: bool = True) -> dict:
    """The file checks on a pulled cache, then verify/report.json and reports/step02/cache_report.md."""
    report = verify_files(cache_dir, inputs_dir, cfg, hidden=hidden, expect_modal=expect_modal)
    write_report(report, cache_dir)
    Path(reports_dir).mkdir(parents=True, exist_ok=True)
    (Path(reports_dir) / "cache_report.md").write_text(cache_report_md(report, cache_dir))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("preflight")
    local = sub.add_parser("local")
    local.add_argument("--out", required=True, type=Path)
    local.add_argument("--inputs", type=Path, default=None)
    local.add_argument("--limit", type=int, default=0)
    check = sub.add_parser("verify")
    check.add_argument("--cache", type=Path, default=None)
    check.add_argument("--inputs", type=Path, default=None)
    args = parser.parse_args(argv)
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    cfg = load_cache_config()
    paths = cache_paths(cfg)
    if args.mode == "preflight":
        try:
            report = run_mac_preflight(
                repo=repo_root(), data_root=paths.data_root, cfg=cfg, inputs_dir=paths.inputs_dir,
                reports_dir=paths.reports_dir, cache_dir=paths.cache_dir,
                tokenizer_snapshot=pinned_snapshot(REPO_ID, REVISION),
            )
        except PreflightError as error:
            print(error)
            return 1
        for check in report["checks"]:
            print(check.get("check", check.get("name")), "pass" if check["pass"] else "FAIL", check["problems"][:3])
        print("totals", report["totals"])
        return 0
    if args.mode == "verify":
        report = run_verify(cache_dir=args.cache or paths.cache_dir, inputs_dir=args.inputs or paths.inputs_dir,
                            cfg=cfg, reports_dir=paths.reports_dir)
        for item in report["checks"]:
            print(item["name"], "skipped" if item.get("skipped") else ("pass" if item["pass"] else "FAIL"), item["problems"][:3])
        return 0 if report["pass"] else 1
    inputs = args.inputs or paths.inputs_dir
    record = run_local(inputs_dir=inputs, out_dir=args.out, data_root=paths.data_root, cfg=cfg, limit=args.limit)
    print({key: record[key] for key in ("kind", "rows", "tokens", "readings", "seconds")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
