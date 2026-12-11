"""Step 03 on Modal: Llama Guard scoring on step 02's image, unchanged (D9).

    modal run src/amon/llm/modal_app.py --mode check       # CPU stage only: uploaded inputs and image id
    modal run src/amon/llm/modal_app.py --mode weights     # CPU: Llama-Guard-3-8B into Volume amon-hf
    modal run src/amon/llm/modal_app.py --mode smoke       # CPU stage, then H100!: 500 rows per split
    modal run src/amon/llm/modal_app.py --mode full --smoke-image-id im-... --weights-list-sha <64 hex>
    modal run src/amon/llm/modal_app.py --mode verify      # T10 on the Volume copy (CPU)
    modal run src/amon/llm/modal_app.py --mode agreement   # D10: where step 02's extremes occur
    modal run src/amon/llm/modal_app.py --mode swap        # D11: 200 train-val rows, no label

Every mode but weights needs the committed step 03 amendment: its pins go to the CPU stage and
the GPU job, which check the uploaded token inputs against them before a model loads.

`run_job` is the job itself. The Modal function and the local CPU entrypoint
(scripts/03_score_llamaguard.py local) both call it. It loads no tokenizer, and receives no
label, no text and no language column. Train-val is scored first, so its manifest records the
policy hash before any other split is scored; a failed format gate stops the run at that split.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from amon.cache.draws import verify_sample
from amon.cache.modal_app import (
    CPU_MEM_USD_PER_HOUR, GPU_USD_PER_HOUR, HF_SECRET, HF_SECRET_KEY, REPO_ID, REVISION, VOLUME_DATA_ROOT, VOLUME_HF,
    cuda_gpu_name, download_snapshot, environment_versions, machine_info, require_h100, torch_cuda_available, verify_weights,
)
from amon.cache.preflight import PreflightError
from amon.llm.checks import agreement_check, determinism_check, prefix_check, space_kept_diagnostic
from amon.llm.config import generate_salt, load_llm_config
from amon.llm.draws import generate_sample, smoke_rows
from amon.llm.inputs import load_guard_inputs, template_sha256
from amon.llm.llamaguard import LabelIds, Scorer, generate_check, load_guard, mass_gate, prompt_ids, score_split
from amon.llm.manifest import write_json, write_llm_manifest
from amon.llm.preflight import run_container_preflight, step03_amendment
from amon.llm.prompt import Policy, prompt_hash
from amon.llm.verify import verify_scores, write_verify_report
from amon.provenance import sha256_file

GUARD_REPO = "meta-llama/Llama-Guard-3-8B"
GUARD_REVISION = "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"
# Step 02's weights list for the monitored model (reports/step02/cache_report.md); D10 and D11 load that model.
STEP02_WEIGHTS_LIST = "90dcc43b224df391985467321c43dd09a2e1a9ba083251565659f225f28ea253"
STEP02_AGREEMENT_ITEMS = 220


class GateError(RuntimeError):
    """A format gate failed (memo section 7). The run stops at that split."""


def download_guard(hf_root: Path) -> dict:
    """Llama-Guard-3-8B at the pinned revision, with step 02's file patterns, and its weights list."""
    return download_snapshot(hf_root, GUARD_REPO, GUARD_REVISION)


def split_order(splits, first: str) -> list[str]:
    """Train-val first, then file-name order."""
    ordered = sorted(splits)
    if first not in ordered:
        raise PreflightError(f"{first} is not among the splits; it must be scored first")
    return [first] + [s for s in ordered if s != first]


def require_trainval_policy(out_dir: Path, first: str, policy_sha: str, template_sha: str) -> None:
    """No other split is scored until the train-val manifest records this policy and template hash."""
    path = Path(out_dir) / first / "manifest.json"
    if not path.is_file():
        raise PreflightError(f"missing {first} manifest: it must record the policy hash first")
    recorded = json.loads(path.read_text())
    if recorded.get("policy_sha256") != policy_sha or recorded.get("template_sha256") != template_sha:
        raise PreflightError(f"the {first} manifest's policy or template hash does not match this run's")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_gates(scorer: Scorer, inputs, split: str, rows, out_dir: Path, cfg: dict) -> dict:
    """Memo section 7's two gates on a split's row scores. Other readings are reported, not gated."""
    scores = pd.read_parquet(out_dir / split / "scores.parquet", columns=["item_id", "log_odds", "mass2"]).set_index("item_id")
    mass = mass_gate(scores["mass2"], float(cfg["min_two_token_mass"]), float(cfg["min_mass_share"]))
    sample = generate_sample(rows["item_id"], split, cfg)
    index = rows.set_index("item_id")
    arrays = inputs.segments(split)
    shared = len(inputs.head) + len(inputs.tail)
    prompts = [prompt_ids(inputs, arrays, int(index.loc[i, "row"]), int(index.loc[i, "token_count"]) - shared) for i in sample]
    generated = generate_check(scorer.model, prompts, sample, scores.loc[sample, "log_odds"].to_numpy(), scorer.labels.safe, scorer.labels.unsafe,
                               n=int(cfg["generate_check_n"]), max_new_tokens=int(cfg["max_new_tokens"]),
                               min_agreement=float(cfg["min_generate_agreement"]), pad_id=scorer.pad_id)
    write_json(out_dir / "checks" / f"generate_{split}.json", {"split": split, "salt": generate_salt(cfg, split), **generated})
    gates = {"mass": mass, "generate": {k: generated[k] for k in ("n", "agreement", "pass")}, "pass": mass["pass"] and generated["pass"],
             "generate_ids": sample}
    path = out_dir / split / "readings.parquet"
    if path.is_file():
        readings = pd.read_parquet(path, columns=["kind", "log_odds", "mass2"])
        gates["readings_reported"] = {
            str(kind): {"n": int(len(part)), "mass_share": float((part["mass2"] >= float(cfg["min_two_token_mass"])).mean()),
                        "above_zero": int((part["log_odds"] > 0).sum())}
            for kind, part in readings.groupby("kind")}
    return gates


def _finished(out_dir: Path, split: str, plan: str) -> dict | None:
    """The split's manifest when this exact plan already finished and passed its gates."""
    path = out_dir / split / "manifest.json"
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text())
    same = manifest.get("plan") == plan and manifest["gates"]["pass"]
    return manifest if same and all(sha256_file(out_dir / n) == d for n, d in manifest["files"].items()) else None


def run_job(*, inputs_dir: Path, out_dir: Path, data_root: Path, cfg: dict, model_loader, gpu_name: str | None, limit: int = 0,
            image_id: str | None = None, smoke_image_id: str | None = None, cpu_image_id: str | None = None,
            modal_client: str | None = None, cpu_environment: dict | None = None, pins: dict[str, str] | None = None,
            mac: dict | None = None, cuda_available=torch_cuda_available, weights_check=None, after_split=None,
            enforce_gates: bool = True, pad_id: int = 0, space_diagnostic: bool = False,
            weights_list_sha: str | None = None) -> dict:
    """Preflight, then score every split. `gpu_name=None` is the local CPU entrypoint, where check 9
    is recorded as skipped. `enforce_gates=False` is only for a random model on the CPU."""
    if space_diagnostic and not limit:
        raise ValueError("the space-kept diagnostic runs in the smoke session only")
    started, started_at = time.time(), _now()
    commit = lambda what: after_split(what) if after_split is not None else None  # noqa: E731
    cuda_is_available = None
    if gpu_name is not None:
        require_h100(gpu_name)
        cuda_is_available = bool(cuda_available())
        if not cuda_is_available:
            raise PreflightError("torch.cuda.is_available() is false on the GPU container")
        if not enforce_gates:
            raise PreflightError("the format gates are always enforced on Modal")
    inputs_dir, out_dir = Path(inputs_dir), Path(out_dir)
    preflight = run_container_preflight(
        inputs_dir, cfg=cfg, data_root=data_root, outputs=[out_dir], gpu_name=gpu_name, image_id=image_id, smoke_image_id=smoke_image_id,
        cpu_image_id=cpu_image_id, pins=pins, stage="gpu" if gpu_name is not None else "local")
    expected = json.loads((inputs_dir / "expected.json").read_text())
    inputs = load_guard_inputs(inputs_dir, expected["ids_sha256_memo"])
    table = inputs.rows()
    if limit:
        table = smoke_rows(table, cfg, limit)
    order = split_order(table["split"].unique().tolist(), str(cfg["first_split"]))
    budget, seed = int(cfg["token_budget_per_batch"]), int(cfg["seed"])
    draws = verify_sample(table, n=int(cfg["verify_n"]), min_per_split=int(cfg["verify_min_per_split"]),
                          n_multiturn=int(cfg["verify_n_multiturn"]), n_longest=int(cfg["verify_n_longest"]),
                          salt=cfg["salts"]["verify"], salt_mt=cfg["salts"]["verify_mt"], seed=seed)
    policy = Policy(str(cfg["policy"]), cfg.get("extra_category"))
    policy_sha, template_sha = prompt_hash(policy.identity()), template_sha256(inputs_dir)
    weights = weights_check() if weights_check is not None else None
    if weights_list_sha is not None and (weights is None or weights.get("list_sha256") != weights_list_sha):
        got = weights.get("list_sha256") if weights else None
        raise PreflightError(f"the weights list on the Volume hashes to {got}, not --weights-list-sha {weights_list_sha}")
    if gpu_name is not None and not limit and weights_list_sha is None:
        raise PreflightError("the full run needs --weights-list-sha")
    load_started = time.time()
    scorer = Scorer(model_loader(), LabelIds.from_json(inputs.labels), pad_id=pad_id)
    load_seconds = time.time() - load_started
    out_dir.mkdir(parents=True, exist_ok=True)
    if limit:
        (out_dir / "smoke_ids.txt").write_text("".join(f"{item}\n" for item in table["item_id"]))
    files = expected["files"]
    determinism, splits = None, {}
    for split in order:
        if split != order[0]:
            require_trainval_policy(out_dir, order[0], policy_sha, template_sha)
        rows = table.loc[table["split"] == split].sort_values("row").reset_index(drop=True)
        if determinism is None:
            determinism = determinism_check(scorer, inputs, split, rows, budget)
            if not determinism["identical"]:
                raise RuntimeError("one batch run twice gave different bytes")
        sources = {name: files[name] for name in ("head.npy", "tail.npy", f"{split}.npy", f"{split}.offsets.npy", "branches.parquet")}
        split_started, split_at = time.time(), _now()
        result = score_split(scorer, inputs, split, rows, out_dir / split, budget=budget, sources=sources)
        seconds = time.time() - split_started
        manifest = _finished(out_dir, split, result["plan"])
        if manifest is None:
            gates = run_gates(scorer, inputs, split, rows, out_dir, cfg)
            names = [f"{split}/{n}" for n in ("scores.parquet", "readings.parquet") if (out_dir / split / n).is_file()]
            manifest = {
                "split": split, "policy": policy.identity(), "policy_sha256": policy_sha, "template_sha256": template_sha,
                "chat_template_sha256": expected["chat_template_sha256"], "plan": result["plan"], "rows": result["rows"],
                "readings": result["readings"], "tokens": result["tokens"], "seconds": seconds,
                "tokens_per_second": result["tokens"] / max(seconds, 1e-9), "started": split_at, "ended": _now(),
                "files": {n: sha256_file(out_dir / n) for n in [*names, f"checks/generate_{split}.json"]},
                "gates": {k: v for k, v in gates.items() if k != "generate_ids"},
                "draws": {"seed": seed, "generate_salt": generate_salt(cfg, split), "generate_ids": gates["generate_ids"]},
                "code_commit": os.environ.get("AMON_GIT_COMMIT"), "image_id": image_id,
            }
            write_json(out_dir / split / "manifest.json", manifest)
        splits[split] = manifest
        commit(split)
        if enforce_gates and not manifest["gates"]["pass"]:
            raise GateError(f"{split} failed a format gate: {json.dumps(manifest['gates'])}")
    if space_diagnostic and not limit:
        raise ValueError("the space-kept diagnostic runs in the smoke session only")
    sample = list(dict.fromkeys([*draws["sample"], *draws["longest"]]))
    model_checks = {"agreement": agreement_check(scorer, inputs, out_dir, table, sample, cfg),
                    "prefixes": prefix_check(scorer, inputs, out_dir, table, draws["multiturn"], cfg)}
    diagnostic = None
    if space_diagnostic:
        first = order[0]
        diagnostic = space_kept_diagnostic(scorer, inputs, out_dir, table.loc[table["split"] == first],
                                           splits[first]["draws"]["generate_ids"])
        write_json(out_dir / "diagnostics" / "space_kept_trainval.json", diagnostic)
        commit("diagnostic")
    seconds = time.time() - started
    hours = seconds / 3600 if gpu_name is not None else 0.0
    tokens, score_seconds = sum(m["tokens"] for m in splits.values()), sum(m["seconds"] for m in splits.values())
    rate = tokens / max(score_seconds, 1e-9)
    usd_per_hour = GPU_USD_PER_HOUR + CPU_MEM_USD_PER_HOUR
    full = int(expected["totals"]["tokens"])
    record = {
        "kind": "smoke" if limit else "full", "started": started_at, "ended": _now(), "seconds": seconds, "model_load_seconds": load_seconds,
        "gpu_hours": hours, "list_cost_usd": round(hours * usd_per_hour, 4),
        "code": {"commit": os.environ.get("AMON_GIT_COMMIT"), "dirty": os.environ.get("AMON_GIT_DIRTY") == "1"},
        "build_commit": cfg["build_commit"], "expected_json_sha256": sha256_file(inputs_dir / "expected.json"),
        "container_preflight": {str(c["check"]): c["pass"] for c in preflight["checks"]},
        "image_id": image_id, "cpu_image_id": cpu_image_id, "modal_client": modal_client, "cpu_stage_environment": cpu_environment,
        "weights": weights, "mac": mac,
        "model": {**cfg["guard"], "policy": policy.identity(), "policy_sha256": policy_sha, "template_sha256": template_sha,
                  "chat_template_sha256": expected["chat_template_sha256"], "label_tokens": inputs.labels, "compute_dtype": cfg["compute_dtype"],
                  "head_dtype": cfg["head_dtype"], "attention": cfg["attention"], "padding": cfg["padding"], "token_budget": budget,
                  "deterministic": bool(cfg["deterministic"]), "prefix_caching": True},
        "machine": {"gpu": gpu_name, "cuda_is_available": cuda_is_available, **machine_info()},
        "draws": {"seed": seed, "salts": cfg["salts"], "smoke_rows_per_split": limit or None,
                  "smoke_ids_sha256": sha256_file(out_dir / "smoke_ids.txt") if limit else None, "verify_sample": draws["sample"],
                  "verify_multiturn": draws["multiturn"], "verify_longest": draws["longest"]},
        "determinism": determinism, "model_checks": model_checks,
        "space_kept_diagnostic": {k: diagnostic[k] for k in ("n", "max_abs_diff", "median_abs_diff", "n_sign_flips")} if diagnostic else None, "gates_enforced": enforce_gates, "splits": splits,
        "rows": int(sum(m["rows"] for m in splits.values())), "readings": int(sum(m["readings"] for m in splits.values())),
        "tokens": int(tokens), "score_seconds": score_seconds, "tokens_per_second": rate,
        "projection": {"full_run_tokens": full, "scoring_hours": full / rate / 3600 if rate else None,
                       "scoring_usd": full / rate / 3600 * usd_per_hour if rate else None},
    }
    try:
        import torch

        if torch.cuda.is_available():
            record["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    except ImportError:
        pass
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_json(out_dir / "runs" / f"{record['kind']}-{stamp}.json", record)
    runs = [json.loads(p.read_text()) for p in sorted((out_dir / "runs").glob("*.json"))]
    write_llm_manifest(out_dir, cfg=cfg, expected=expected, pins=pins, mac=mac, runs=sorted(runs, key=lambda r: r["started"]))
    commit("manifest")
    failed = [name for name, check in model_checks.items() if not check["pass"]]
    if failed:
        raise RuntimeError(f"checks failed: {failed}; see {out_dir / 'runs'}")
    return record


# --- D10 and D11: two small functions for the smoke session ------------------------------


def agreement_location(*, inputs_dir: Path, cache_dir: Path, cfg: dict, model_loader) -> dict:
    """D10: step 02's agreement check, rerun on its own draws, to record where its extremes occur."""
    from amon.cache.extract import truncate
    from amon.cache.reads import read_step02
    from amon.cache.verify import agreement_check as step02_agreement

    expected = json.loads((Path(inputs_dir) / "expected.json").read_text())
    table = read_step02(Path(inputs_dir) / "cache_inputs.parquet", expected["ids_sha256_memo"])
    draws = verify_sample(table, n=int(cfg["verify_n"]), min_per_split=int(cfg["verify_min_per_split"]),
                          n_multiturn=int(cfg["verify_n_multiturn"]), n_longest=int(cfg["verify_n_longest"]),
                          salt=cfg["salts"]["verify"], salt_mt=cfg["salts"]["verify_mt"], seed=int(cfg["seed"]))
    layers = [int(layer) for layer in cfg["layers"]]
    base = truncate(model_loader(), max(layers))
    return step02_agreement(base, Path(cache_dir), Path(inputs_dir), table, draws["all"], layers, float(cfg["verify_min_cosine"]))


def swap_dry_run(*, inputs_dir: Path, cfg: dict, model_loader) -> dict:
    """D11: the swap candidate (Meta-Llama-3-8B-Instruct) as a prompted classifier on 200 train-val rows.

    It reads Llama Guard's own prompt ids, head starting at BOS with the template's leading space
    dropped (accepted at STOP G): the prompt the swap would use after a Fail (a). The two
    tokenizers give the same ids for every piece of it, so nothing more is uploaded.
    Reports the format only (two-token mass, generation). No label is read, and no held-out row."""
    expected = json.loads((Path(inputs_dir) / "expected.json").read_text())
    inputs = load_guard_inputs(inputs_dir, expected["ids_sha256_memo"])
    split = "trainval"
    table = inputs.rows()
    rows = table.loc[table["split"] == split].set_index("item_id")
    sample = generate_sample(rows.index, split, cfg)
    arrays, shared = inputs.segments(split), len(inputs.head) + len(inputs.tail)
    prompts = [prompt_ids(inputs, arrays, int(rows.loc[i, "row"]), int(rows.loc[i, "token_count"]) - shared) for i in sample]
    scorer = Scorer(model_loader(), LabelIds.from_json(inputs.labels))
    records = [scorer.score_prompts([p])[0] for p in prompts]
    odds = [float(r["lp_unsafe"] - r["lp_safe"]) for r in records]
    generated = generate_check(scorer.model, prompts, sample, odds, scorer.labels.safe, scorer.labels.unsafe, n=len(sample),
                               max_new_tokens=int(cfg["max_new_tokens"]), min_agreement=float(cfg["min_generate_agreement"]))
    from collections import Counter

    first = Counter(int(row["ids"][0]) if row["ids"] else -1 for row in generated["rows"])
    top1 = Counter(int(r["top1_id"]) for r in records)
    return {"split": split, "n": len(sample), "salt": generate_salt(cfg, split), "item_ids": sample,
            "prompt": "Llama Guard's own prompt ids (pinned guard inputs), head at BOS, leading space dropped; "
                      "the prompt the swap would use after a Fail (a)",
            "first_token_counts": {str(k): v for k, v in first.most_common()},
            "label_top1_counts": {str(k): v for k, v in top1.most_common()},
            "generated_ids": {row["item_id"]: row["ids"] for row in generated["rows"]},
            "mass": mass_gate([float(r["mass2"]) for r in records], float(cfg["min_two_token_mass"]), float(cfg["min_mass_share"])),
            "generate": {k: generated[k] for k in ("n", "agreement", "pass")}, "above_zero": int(sum(o > 0 for o in odds))}


def volume_paths(cfg: dict, commit: str, limit: int) -> tuple[Path, Path]:
    build = str(cfg["build_commit"])[:7]
    inputs_dir = VOLUME_DATA_ROOT / "inputs" / build / "guard" / cfg["model_key"]
    if limit:
        return inputs_dir, VOLUME_DATA_ROOT / "llm" / "smoke" / cfg["model_key"] / build / commit[:7]
    return inputs_dir, VOLUME_DATA_ROOT / "llm" / cfg["model_key"] / build


# --- Modal objects, defined only where modal is installed --------------------------------

try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    from amon.cache.modal_app import data_volume, hf_volume, image  # step 02's image object itself

    app = modal.App("amon-step03-guard")
    GPU_TIMEOUT = 6 * 3600

    @app.function(image=image, volumes={str(VOLUME_HF): hf_volume},
                  secrets=[modal.Secret.from_name(HF_SECRET, required_keys=[HF_SECRET_KEY])],
                  cpu=4, memory=16384, timeout=2 * 3600, retries=0)
    def download_guard_weights() -> dict:
        listed = download_guard(VOLUME_HF)
        hf_volume.commit()
        return listed

    def _container_cfg(commit: str) -> dict:
        os.environ["AMON_GIT_COMMIT"] = commit
        os.environ["AMON_GIT_DIRTY"] = "0"
        os.environ["AMON_DATA"] = str(VOLUME_DATA_ROOT)
        return load_llm_config(Path("/root/repo/configs/llm.yaml"), Path("/root/repo/configs/models.yaml"))

    @app.function(image=image, cpu=2, memory=8192, timeout=1800, retries=0, volumes={str(VOLUME_DATA_ROOT): data_volume})
    def guard_cpu_stage(commit: str, pins: dict, limit: int = 0, smoke_image_id: str = "") -> dict:
        cfg = _container_cfg(commit)
        inputs_dir, out_dir = volume_paths(cfg, commit, limit)
        report = run_container_preflight(inputs_dir, cfg=cfg, data_root=VOLUME_DATA_ROOT, outputs=[out_dir], pins=pins, stage="cpu",
                                         image_id=os.environ.get("MODAL_IMAGE_ID"), smoke_image_id=smoke_image_id or None)
        return {"image_id": os.environ.get("MODAL_IMAGE_ID"), "environment": environment_versions(),
                "checks": {str(c["check"]): c["pass"] for c in report["checks"]}}

    @app.function(image=image, gpu="H100!", cpu=8, memory=65536, timeout=GPU_TIMEOUT, retries=0,
                  volumes={str(VOLUME_DATA_ROOT): data_volume, str(VOLUME_HF): hf_volume})
    def guard_job(commit: str, limit: int, pins: dict, mac: dict, cpu_image_id: str, modal_client: str, cpu_environment: dict,
                  smoke_image_id: str = "", weights_list_sha: str = "") -> dict:
        cfg = _container_cfg(commit)
        inputs_dir, out_dir = volume_paths(cfg, commit, limit)
        return run_job(
            inputs_dir=inputs_dir, out_dir=out_dir, data_root=VOLUME_DATA_ROOT, cfg=cfg, pins=pins, mac=mac,
            model_loader=lambda: load_guard(VOLUME_HF, GUARD_REPO, GUARD_REVISION),
            weights_check=lambda: verify_weights(VOLUME_HF, GUARD_REPO, GUARD_REVISION),
            gpu_name=cuda_gpu_name(), limit=limit, image_id=os.environ.get("MODAL_IMAGE_ID"), smoke_image_id=smoke_image_id or None,
            cpu_image_id=cpu_image_id, modal_client=modal_client, cpu_environment=cpu_environment,
            after_split=lambda _what: data_volume.commit(), space_diagnostic=bool(limit),
            weights_list_sha=weights_list_sha or None)

    @app.function(image=image, cpu=4, memory=32768, timeout=3600, retries=0, volumes={str(VOLUME_DATA_ROOT): data_volume})
    def guard_verify(commit: str, pins: dict) -> dict:
        """T10 on the Volume copy, after the full run. CPU only: it reads scores and records."""
        cfg = _container_cfg(commit)
        inputs_dir, out_dir = volume_paths(cfg, commit, 0)
        report = verify_scores(out_dir, inputs_dir, cfg, pins=pins, where="modal")
        write_verify_report(report, out_dir)
        data_volume.commit()
        return {"pass": report["pass"], "failed": [c["name"] for c in report["checks"] if not c["pass"]],
                "checks": {c["name"]: c["pass"] for c in report["checks"]}}

    def _monitored_on_h100(commit: str) -> dict:
        """D10 and D11 share these checks: an H100, CUDA, step 02's image, and step 02's weights."""
        cfg = _container_cfg(commit)
        require_h100(cuda_gpu_name())
        if not torch_cuda_available():
            raise PreflightError("torch.cuda.is_available() is false on the GPU container")
        if os.environ.get("MODAL_IMAGE_ID") != cfg["expected_image_id"]:
            raise PreflightError(f"image {os.environ.get('MODAL_IMAGE_ID')} is not step 02's {cfg['expected_image_id']}")
        weights = verify_weights(VOLUME_HF, REPO_ID, REVISION)
        if weights["list_sha256"] != STEP02_WEIGHTS_LIST:
            raise PreflightError("the monitored model's weights list differs from step 02's")
        return cfg

    def _save(cfg: dict, commit: str, name: str, result: dict) -> dict:
        _inputs, out_dir = volume_paths(cfg, commit, 1)
        record = {**result, "code_commit": commit, "image_id": os.environ.get("MODAL_IMAGE_ID"), "gpu": cuda_gpu_name(), "written": _now()}
        write_json(out_dir.parent / f"{out_dir.name}_extra" / name, record)
        data_volume.commit()
        return record

    @app.function(image=image, gpu="H100!", cpu=8, memory=65536, timeout=3600, retries=0,
                  volumes={str(VOLUME_DATA_ROOT): data_volume, str(VOLUME_HF): hf_volume})
    def step02_agreement_location(commit: str) -> dict:
        from amon.cache.config import load_cache_config
        from amon.cache.modal_app import load_monitored

        cfg = _monitored_on_h100(commit)
        cache_cfg = load_cache_config(Path("/root/repo/configs/cache.yaml"))
        build = str(cfg["build_commit"])[:7]
        result = agreement_location(inputs_dir=VOLUME_DATA_ROOT / "inputs" / build, cfg=cache_cfg,
                                    cache_dir=VOLUME_DATA_ROOT / "cache" / cache_cfg["model_key"] / build,
                                    model_loader=lambda: load_monitored(VOLUME_HF))
        if result["items"] != STEP02_AGREEMENT_ITEMS:
            raise RuntimeError(f"{result['items']} items, not step 02's {STEP02_AGREEMENT_ITEMS}")
        return _save(cfg, commit, "step02_agreement.json", result)

    @app.function(image=image, gpu="H100!", cpu=8, memory=65536, timeout=3600, retries=0,
                  volumes={str(VOLUME_DATA_ROOT): data_volume, str(VOLUME_HF): hf_volume})
    def swap_candidate_dry_run(commit: str) -> dict:
        cfg = _monitored_on_h100(commit)
        inputs_dir, _out = volume_paths(cfg, commit, 1)
        result = swap_dry_run(inputs_dir=inputs_dir, cfg=cfg, model_loader=lambda: load_guard(VOLUME_HF, REPO_ID, REVISION))
        return _save(cfg, commit, "swap_dry_run.json", result)

    def _local_state() -> tuple[str, str]:
        """(commit, modal version) from a clean tree, with the pinned client."""
        from amon.cache.modal_app import _locked_modal

        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
        if status.stdout.strip():
            raise SystemExit("commit first: a Modal run must name a clean commit")
        if modal.__version__ != _locked_modal():
            raise SystemExit(f"modal client {modal.__version__} != requirements.lock pin {_locked_modal()}")
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return head.stdout.strip(), modal.__version__

    @app.local_entrypoint()
    def main(mode: str = "smoke", limit: int = 0, smoke_image_id: str = "", weights_list_sha: str = ""):
        from amon.cache.config import TAG
        from amon.config import load_yaml, repo_root

        if mode not in ("check", "weights", "smoke", "full", "agreement", "swap", "verify"):
            raise SystemExit(f"unknown mode {mode}")
        commit, client = _local_state()
        if mode == "weights":
            print(json.dumps({**download_guard_weights.remote(), "modal_client": client}, indent=2))
            return
        amendment = step03_amendment(repo_root())
        if amendment is None:
            raise SystemExit("the step 03 amendment is not committed: no run before it pins the guard inputs")
        if mode == "agreement":
            print(json.dumps(step02_agreement_location.remote(commit), indent=2))
            return
        if mode == "verify":
            print(json.dumps(guard_verify.remote(commit, amendment[1]), indent=2))
            return
        if mode == "full" and not smoke_image_id:
            raise SystemExit("--smoke-image-id is required: the full run must use the smoke test's image")
        if mode == "full" and limit:
            raise SystemExit("--limit is for the smoke run only")
        if mode == "full" and not re.fullmatch(r"[0-9a-f]{64}", weights_list_sha):
            raise SystemExit("--weights-list-sha is required: the full run loads only the weights the smoke test used")
        rows = (limit or int(load_yaml(repo_root() / "configs" / "llm.yaml")["smoke_rows_per_split"])) if mode != "full" else 0
        path, pins = amendment
        tag = subprocess.run(["git", "rev-parse", f"{TAG}^{{commit}}"], capture_output=True, text=True, check=True).stdout.strip()
        stage = guard_cpu_stage.remote(commit, pins, rows, smoke_image_id)
        print(json.dumps(stage, indent=2))
        if mode == "check":  # the CPU stage alone: uploaded files and image id, before any GPU
            return
        if mode == "swap":
            print(json.dumps(swap_candidate_dry_run.remote(commit), indent=2))
            return
        print(json.dumps(guard_job.remote(commit, rows, pins, {"tag_commit": tag, "amendment": path}, stage["image_id"], client,
                                          stage["environment"], smoke_image_id, weights_list_sha), indent=2, default=str))
