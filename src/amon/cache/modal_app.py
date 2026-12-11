"""Step 02 on Modal: one H100! container, bf16 compute, float16 storage.

    modal run src/amon/cache/modal_app.py --mode weights     # CPU: weights into Volume amon-hf
    modal run src/amon/cache/modal_app.py --mode smoke       # CPU check 9, then H100!: 500 rows per split
    modal run src/amon/cache/modal_app.py --mode full --smoke-image-id im-...

Smoke and full runs start with a CPU container on the same image: it checks the
uploaded files, checks 5 to 8 and check 9's image part (MODAL_IMAGE_ID set; for the
full run, equal to the smoke test's). No GPU starts unless it passes.

`run_job` is the job itself. The Modal function and the local CPU entrypoint
(scripts/02_cache_activations.py local) both call it. It checks the GPU name,
then every uploaded file against expected.json, before the model loads.
No tokenizer is loaded and no label or messages column is read.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from amon.cache.config import load_cache_config
from amon.config import load_yaml
from amon.cache.draws import smoke_subset, verify_sample
from amon.cache.extract import cache_split, check_and_cast, forward_reads, pack_batches, truncate
from amon.cache.preflight import PreflightError, check_machine, run_container_preflight
from amon.cache.manifest import write_cache_manifest
from amon.cache.pull import compare_dirs
from amon.cache.reads import read_step02
from amon.cache.verify import _row_tokens, agreement_check, hooks_check, prefix_check, verify_files, write_report
from amon.provenance import sha256_file

REPO_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
IMAGE_PYTHON = "3.13"  # the Python requirements.lock was frozen under (.venv)
# Exactly the distributions the job imports (tests/test_cache_modal.py derives this set
# from the job's import closure). Their dependencies are held to requirements.lock by
# installing with the lock as a pip constraints file.
IMAGE_PACKAGES = ("torch", "transformers", "numpy", "pandas", "pyarrow", "PyYAML", "huggingface_hub")
# modal is not a package in the image: the client version is recorded from the local entrypoint.
ENVIRONMENT_PACKAGES = ("torch", "transformers", "numpy", "huggingface_hub")
WEIGHT_PATTERNS = ["config.json", "generation_config.json", "model*.safetensors", "model.safetensors.index.json"]
DATA_VOLUME = "amon-data-c9c2c6e"
HF_SECRET = "huggingface-secret"  # Modal Secret holding the Hugging Face token
HF_SECRET_KEY = "HF_TOKEN"     # the key huggingface_hub reads; the code never reads or logs its value
VOLUME_DATA_ROOT = Path("/vol")
VOLUME_HF = Path("/hf")
GPU_USD_PER_HOUR = 4.29
CPU_MEM_USD_PER_HOUR = 0.89


def image_requirements(lock: Path) -> list[str]:
    """Pins for the image, taken from requirements.lock."""
    pins = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==(\S+)$", Path(lock).read_text(), flags=re.M))
    missing = [name for name in IMAGE_PACKAGES if name not in pins]
    if missing:
        raise RuntimeError(f"requirements.lock has no pin for {missing}")
    return [f"{name}=={pins[name]}" for name in IMAGE_PACKAGES]


def locked_version(lock: Path, package: str) -> str:
    pins = dict(re.findall(r"^([A-Za-z0-9_.\-]+)==(\S+)$", Path(lock).read_text(), flags=re.M))
    if package not in pins:
        raise RuntimeError(f"requirements.lock has no pin for {package}")
    return pins[package]


def environment_versions() -> dict:
    """Python, torch with torch.version.cuda, transformers, numpy, huggingface_hub and modal."""
    import importlib.metadata as metadata
    import platform

    info: dict = {"python": platform.python_version()}
    for name in ENVIRONMENT_PACKAGES:
        try:
            info[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info[name] = None
    try:
        import torch

        info["torch_cuda"] = torch.version.cuda
    except ImportError:
        info["torch_cuda"] = None
    return info


def torch_cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


CONTAINER_LOCK = Path("/root/requirements.lock")  # the image copies the lock here
# Every amon module the job imports, checked in a CPU container before any download or GPU.
IMPORT_CHECK_MODULES = (
    "amon.cache.config", "amon.cache.draws", "amon.cache.extract", "amon.cache.manifest",
    "amon.cache.modal_app", "amon.cache.preflight", "amon.cache.pull", "amon.cache.reads", "amon.cache.verify",
    "amon.config", "amon.guard", "amon.provenance", "amon.splits",
    "torch", "transformers", "numpy", "pandas", "pyarrow", "yaml", "huggingface_hub",
)


def repo_root(module_file) -> Path | None:
    """The repo root when this file sits at <repo>/src/amon/cache/modal_app.py; None when Modal
    has loaded it as a single file (/root/modal_app.py in the container)."""
    here = Path(module_file).resolve()
    if len(here.parents) < 4:
        return None
    root = here.parents[3]
    return root if (root / "requirements.lock").is_file() and (root / "src" / "amon").is_dir() else None


def lock_path(module_file) -> Path:
    root = repo_root(module_file)
    return root / "requirements.lock" if root is not None else CONTAINER_LOCK


def import_check() -> dict:
    """Import every module the job uses; return the environment versions and the modules imported."""
    import importlib

    imported = []
    for name in IMPORT_CHECK_MODULES:
        importlib.import_module(name)
        imported.append(name)
    return {"modules": imported, "environment": environment_versions(), "image_id": os.environ.get("MODAL_IMAGE_ID")}


def require_h100(gpu_name: str) -> None:
    result = check_machine(gpu_name)
    if not result["pass"]:
        raise PreflightError("; ".join(result["problems"]))


def cuda_gpu_name() -> str:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA device"


def snapshot_dir(hf_root: Path, repo: str = REPO_ID, revision: str = REVISION) -> Path:
    """Where huggingface_hub puts the pinned revision of `repo` under cache_dir=hf_root."""
    org, name = repo.split("/")
    return Path(hf_root) / f"models--{org}--{name}" / "snapshots" / revision


def weights_list_path(hf_root: Path, revision: str = REVISION) -> Path:
    return Path(hf_root) / "amon" / f"weights_sha256_{revision}.txt"


def download_snapshot(hf_root: Path, repo: str = REPO_ID, revision: str = REVISION) -> dict:
    """Download one pinned revision (weights and configs only, no tokenizer), then write its hash list."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo, revision=revision, cache_dir=str(hf_root), allow_patterns=WEIGHT_PATTERNS)
    want = snapshot_dir(hf_root, repo, revision)
    if Path(path).resolve() != want.resolve():
        raise PreflightError(f"snapshot_download returned {path}, not {want}")
    return write_weights_list(hf_root, repo, revision)


def _snapshot_files(snap: Path) -> list[str]:
    return sorted(str(p.relative_to(snap)) for p in snap.rglob("*") if p.is_file())


def write_weights_list(hf_root: Path, repo: str = REPO_ID, revision: str = REVISION) -> dict:
    """SHA-256 of every downloaded file of the pinned revision, written next to the HF cache."""
    snap = snapshot_dir(hf_root, repo, revision)
    if not snap.is_dir():
        raise PreflightError(f"no snapshot at {snap}")
    files = _snapshot_files(snap)
    index = snap / "model.safetensors.index.json"
    if "config.json" not in files or not index.is_file():
        raise PreflightError("snapshot lacks config.json or model.safetensors.index.json")
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    missing = [shard for shard in shards if shard not in files]
    if missing:
        raise PreflightError(f"snapshot lacks shards {missing}")
    lines = [f"{sha256_file(snap / name)}  {name}" for name in files]
    out = weights_list_path(hf_root, revision)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    return {"snapshot": str(snap), "list": str(out), "list_sha256": sha256_file(out), "files": len(files)}


def verify_weights(hf_root: Path, repo: str = REPO_ID, revision: str = REVISION) -> dict:
    """Before loading: the snapshot is the pinned revision's path and every file matches the list."""
    snap = snapshot_dir(hf_root, repo, revision)
    listed = weights_list_path(hf_root, revision)
    if not snap.is_dir():
        raise PreflightError(f"no snapshot at {snap}")
    if not listed.is_file():
        raise PreflightError(f"no weights hash list at {listed}")
    expected = {}
    for line in listed.read_text().splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    files = _snapshot_files(snap)
    if sorted(expected) != files:
        raise PreflightError(f"snapshot files differ from the list: extra {sorted(set(files) - set(expected))}, "
                             f"missing {sorted(set(expected) - set(files))}")
    bad = [name for name in files if sha256_file(snap / name) != expected[name]]
    if bad:
        raise PreflightError(f"weights hash mismatch: {bad}")
    return {"snapshot": str(snap), "revision": revision, "list": str(listed),
            "list_sha256": sha256_file(listed), "files": len(files)}


def load_monitored(cache_dir: Path, device: str = "cuda"):
    """The whole model in bf16, SDPA, eval, deterministic. Weights come from the Volume only.
    run_job checks the hooks on it, then cuts it after the last cached block."""
    import torch
    from transformers import AutoModelForCausalLM

    torch.use_deterministic_algorithms(True)
    model = AutoModelForCausalLM.from_pretrained(
        REPO_ID,
        revision=REVISION,
        cache_dir=str(cache_dir),
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    return model.to(device).eval()


def machine_info() -> dict:
    import importlib.metadata as metadata

    info: dict = {"versions": {}}
    import platform

    info["python"] = platform.python_version()
    for name in ("torch", "transformers", "numpy", "pandas", "pyarrow", "huggingface_hub"):
        try:
            info["versions"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            info["versions"][name] = None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        )
        info["nvidia_smi"] = out.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        info["nvidia_smi"] = None
    try:
        import torch

        info["cuda"] = torch.version.cuda
    except ImportError:
        info["cuda"] = None
    info["cpu_count"] = os.cpu_count()
    info["image_id"] = os.environ.get("MODAL_IMAGE_ID")
    return info


def determinism_check(base, tokens, offsets, rows, layers: list[int], budget: int, pad_id: int) -> dict:
    """The first batch of the first split, run twice: the float16 bytes must be identical."""
    lengths = rows["token_count"].to_numpy(dtype=np.int64)
    batch = pack_batches(lengths.tolist(), budget)[0]
    starts = np.asarray(offsets, dtype=np.int64)[rows["row"].to_numpy()]
    seqs = [np.asarray(tokens[starts[i] : starts[i] + lengths[i]]) for i in batch]
    reads = [list(rows["read_positions"].iat[i]) for i in batch]
    digests = []
    for _ in range(2):
        out = forward_reads(base, seqs, reads, layers, pad_id=pad_id)
        blob = b"".join(
            check_and_cast(out[layer][vector], "determinism")[0].tobytes()
            for layer in layers
            for vector in ("last", "mean", "turn")
        )
        digests.append(__import__("hashlib").sha256(blob).hexdigest())
    return {"rows": len(batch), "identical": digests[0] == digests[1], "sha256": digests}


def run_job(
    *,
    inputs_dir: Path,
    out_dir: Path,
    data_root: Path,
    cfg: dict,
    model_loader,
    gpu_name: str | None,
    limit: int = 0,
    image_id: str | None = None,
    smoke_image_id: str | None = None,
    cpu_image_id: str | None = None,
    modal_client: str | None = None,
    cpu_environment: dict | None = None,
    cuda_available=torch_cuda_available,
    weights_check=None,
    after_split=None,
    pad_id: int = 0,
) -> dict:
    """Preflight, then cache every split in file-name order. `gpu_name=None` is the
    local CPU entrypoint, where check 9 is recorded as skipped."""
    started = time.time()
    cuda_is_available = None  # the local CPU entrypoint does not ask
    if gpu_name is not None:
        require_h100(gpu_name)
        cuda_is_available = bool(cuda_available())
        if not cuda_is_available:
            raise PreflightError("torch.cuda.is_available() is false on the GPU container")
    out_dir = Path(out_dir)
    preflight = run_container_preflight(
        inputs_dir, cfg=cfg, gpu_name=gpu_name, data_root=data_root,
        outputs=[out_dir], image_id=image_id, smoke_image_id=smoke_image_id, cpu_image_id=cpu_image_id,
    )
    expected_splits = json.loads((Path(inputs_dir) / "expected.json").read_text())["ids_sha256_memo"]
    table = read_step02(Path(inputs_dir) / "cache_inputs.parquet", expected_splits)
    if limit:
        table = smoke_subset(table, limit, salt=cfg["salts"]["smoke"], seed=int(cfg["seed"]))
    layers = [int(layer) for layer in cfg["layers"]]
    budget = int(cfg["token_budget_per_batch"])
    draws = verify_sample(
        table, n=int(cfg["verify_n"]), min_per_split=int(cfg["verify_min_per_split"]),
        n_multiturn=int(cfg["verify_n_multiturn"]), n_longest=int(cfg["verify_n_longest"]),
        salt=cfg["salts"]["verify"], salt_mt=cfg["salts"]["verify_mt"], seed=int(cfg["seed"]),
    )
    weights = weights_check() if weights_check is not None else None
    load_started = time.time()
    full = model_loader()
    load_seconds = time.time() - load_started
    by_id = table.set_index("item_id")
    hook_items = draws["sample"][:8]
    hooks = hooks_check(
        full,
        [_row_tokens(inputs_dir, by_id.loc[i, "split"], by_id.loc[i]) for i in hook_items],
        [[int(p) for p in by_id.loc[i, "read_positions"]] for i in hook_items],
        layers,
    )
    base = truncate(full, max(layers))
    del full
    out_dir.mkdir(parents=True, exist_ok=True)
    if limit:
        (out_dir / "smoke_ids.txt").write_text("".join(f"{item}\n" for item in table["item_id"]))
    splits = {}
    determinism = None
    for split in sorted(table["split"].unique()):
        rows = table.loc[table["split"] == split].sort_values("row").reset_index(drop=True)
        tokens = np.load(Path(inputs_dir) / "input_ids" / f"{split}.npy", mmap_mode="r")
        offsets = np.load(Path(inputs_dir) / "input_ids" / f"{split}.offsets.npy")
        if determinism is None:
            determinism = determinism_check(base, tokens, offsets, rows, layers, budget, pad_id)
            if not determinism["identical"]:
                raise RuntimeError("one batch run twice gave different bytes")
        split_started = time.time()
        result = cache_split(base, tokens, offsets, rows, out_dir / split, layers=layers, budget=budget, pad_id=pad_id)
        result["seconds"] = time.time() - split_started
        result["tokens_per_second"] = result["tokens"] / max(result["seconds"], 1e-9)
        splits[split] = result
        if after_split is not None:
            after_split(split)
    min_cosine = float(cfg["verify_min_cosine"])
    model_checks = {
        "hooks": hooks,
        "agreement": agreement_check(base, out_dir, inputs_dir, table, draws["all"], layers, min_cosine),
        "prefixes": prefix_check(base, out_dir, inputs_dir, table, draws["multiturn"], layers, min_cosine),
    }
    seconds = time.time() - started
    hours = seconds / 3600
    record = {
        "kind": "smoke" if limit else "full",
        "started": datetime.fromtimestamp(started, timezone.utc).isoformat(),
        "seconds": seconds,
        "model_load_seconds": load_seconds,
        "gpu_hours": hours if gpu_name is not None else 0.0,
        "list_cost_usd": round(hours * (GPU_USD_PER_HOUR + CPU_MEM_USD_PER_HOUR), 4) if gpu_name is not None else 0.0,
        "code": {"commit": os.environ.get("AMON_GIT_COMMIT"), "dirty": os.environ.get("AMON_GIT_DIRTY") == "1"},
        "build_commit": cfg["build_commit"],
        "expected_json_sha256": sha256_file(Path(inputs_dir) / "expected.json"),
        "mac_preflight": preflight["mac_preflight"],
        "container_preflight": {str(c["check"]): c["pass"] for c in preflight["checks"]},
        "cpu_image_id": cpu_image_id,
        "image_id": image_id,
        "modal_client": modal_client,
        "cpu_stage_environment": cpu_environment,
        "weights": weights,
        "model": {"repo": REPO_ID, "revision": REVISION, "layers": layers, "vectors": ["last", "mean"],
                  "turn_readings": True, "compute_dtype": cfg["compute_dtype"], "storage_dtype": cfg["dtype_store"],
                  "attention": cfg["attention"], "padding": cfg["padding"], "token_budget": budget,
                  "deterministic": bool(cfg["deterministic"])},
        "machine": {"gpu": gpu_name, "cuda_is_available": cuda_is_available, **machine_info()},
        "draws": {"seed": int(cfg["seed"]), "salts": cfg["salts"], "smoke_rows_per_split": limit or None,
                  "smoke_ids_sha256": sha256_file(out_dir / "smoke_ids.txt") if limit else None,
                  "verify_sample": draws["sample"], "verify_multiturn": draws["multiturn"],
                  "verify_longest": draws["longest"], "hooks_items": hook_items},
        "determinism": determinism,
        "hooks": hooks["pass"],
        "model_checks": model_checks,
        "splits": splits,
        "rows": int(sum(r["rows"] for r in splits.values())),
        "tokens": int(sum(r["tokens"] for r in splits.values())),
        "readings": int(sum(r["readings"] for r in splits.values())),
    }
    try:
        import torch

        if torch.cuda.is_available():
            record["peak_gpu_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    except ImportError:
        pass
    runs = out_dir / "runs"
    runs.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (runs / f"{record['kind']}-{stamp}.json").write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    expected = json.loads((Path(inputs_dir) / "expected.json").read_text())
    all_runs = [json.loads(p.read_text()) for p in sorted(runs.glob("*.json"))]
    write_cache_manifest(out_dir, cfg=cfg, expected=expected, runs=all_runs, draws=record["draws"])
    report = verify_files(out_dir, inputs_dir, cfg, hidden=int(base.config.hidden_size), expect_modal=gpu_name is not None)
    write_report(report, out_dir)
    record["verify"] = {"pass": report["pass"], "failed": [c["name"] for c in report["checks"] if not c["pass"]]}
    if not report["pass"]:
        raise RuntimeError(f"verify failed: {record['verify']['failed']}; see {out_dir / 'verify' / 'report.json'}")
    return record


def cpu_stage(*, inputs_dir: Path, out_dir: Path, data_root: Path, cfg: dict, image_id: str | None,
              smoke_image_id: str | None = None) -> dict:
    """The checks a CPU container can run before any GPU starts, check 9's image part included."""
    return run_container_preflight(
        inputs_dir, cfg=cfg, gpu_name=None, data_root=data_root, outputs=[Path(out_dir)],
        image_id=image_id, smoke_image_id=smoke_image_id, stage="cpu",
    )


def _volume_paths(cfg: dict, commit: str, limit: int) -> tuple[Path, Path]:
    build = str(cfg["build_commit"])[:7]
    inputs_dir = VOLUME_DATA_ROOT / "inputs" / build
    if limit:
        return inputs_dir, VOLUME_DATA_ROOT / "cache" / "smoke" / cfg["model_key"] / build / commit[:7]
    return inputs_dir, VOLUME_DATA_ROOT / "cache" / cfg["model_key"] / build


# --- Modal objects, defined only where modal is installed --------------------------------

try:
    import modal
except ImportError:  # the Mac venv has no modal; tests import run_job without it
    modal = None

if modal is not None:
    # Locally _ROOT is the repo. In the container Modal loads this file as /root/modal_app.py, so
    # there is no repo around it: the local_* paths below are only read when building locally,
    # and the lock is read from the copy the image holds.
    _ROOT = repo_root(__file__) or Path("/root/repo")
    _LOCK = lock_path(__file__)

    def _locked_modal() -> str:
        return locked_version(_LOCK, "modal")
    app = modal.App("amon-step02-cache")
    data_volume = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True)
    hf_volume = modal.Volume.from_name("amon-hf", create_if_missing=True)
    image = (
        modal.Image.debian_slim(python_version=IMAGE_PYTHON)
        .add_local_file(str(_ROOT / "requirements.lock"), "/root/requirements.lock", copy=True)
        .pip_install(*image_requirements(_LOCK), extra_options="-c /root/requirements.lock")
        .env({"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONPATH": "/root/repo/src"})
        .add_local_dir(str(_ROOT / "src"), "/root/repo/src")
        .add_local_dir(str(_ROOT / "configs"), "/root/repo/configs")
    )

    @app.function(image=image, volumes={str(VOLUME_HF): hf_volume}, secrets=[modal.Secret.from_name(HF_SECRET, required_keys=[HF_SECRET_KEY])],
                  cpu=4, memory=16384, timeout=2 * 3600, retries=0)
    def download_weights() -> dict:
        listed = download_snapshot(VOLUME_HF)
        hf_volume.commit()
        return listed

    @app.function(image=image, cpu=2, memory=8192, timeout=900, retries=0)
    def container_import_check() -> dict:
        return import_check()

    def _container_env(commit: str) -> dict:
        os.environ["AMON_GIT_COMMIT"] = commit
        os.environ["AMON_GIT_DIRTY"] = "0"
        os.environ["AMON_DATA"] = str(VOLUME_DATA_ROOT)
        return load_cache_config(Path("/root/repo/configs/cache.yaml"))

    @app.function(image=image, cpu=2, memory=8192, timeout=1800, retries=0,
                  volumes={str(VOLUME_DATA_ROOT): data_volume})
    def cpu_preflight(commit: str, limit: int = 0, smoke_image_id: str = "") -> dict:
        cfg = _container_env(commit)
        inputs_dir, out_dir = _volume_paths(cfg, commit, limit)
        report = cpu_stage(inputs_dir=inputs_dir, out_dir=out_dir, data_root=VOLUME_DATA_ROOT, cfg=cfg,
                           image_id=os.environ.get("MODAL_IMAGE_ID"), smoke_image_id=smoke_image_id or None)
        return {"image_id": os.environ.get("MODAL_IMAGE_ID"), "environment": environment_versions(),
                "checks": {str(c["check"]): c["pass"] for c in report["checks"]}}

    @app.function(image=image, gpu="H100!", cpu=8, memory=65536, timeout=6 * 3600, retries=0,
                  volumes={str(VOLUME_DATA_ROOT): data_volume, str(VOLUME_HF): hf_volume})
    def cache_job(commit: str, limit: int, cpu_image_id: str, modal_client: str, cpu_environment: dict,
                  smoke_image_id: str = "") -> dict:
        cfg = _container_env(commit)
        inputs_dir, out_dir = _volume_paths(cfg, commit, limit)
        record = run_job(
            inputs_dir=inputs_dir, out_dir=out_dir, data_root=VOLUME_DATA_ROOT, cfg=cfg,
            model_loader=lambda: load_monitored(VOLUME_HF),
            weights_check=lambda: verify_weights(VOLUME_HF),
            gpu_name=cuda_gpu_name(), limit=limit, image_id=os.environ.get("MODAL_IMAGE_ID"),
            smoke_image_id=smoke_image_id or None, cpu_image_id=cpu_image_id, modal_client=modal_client,
            cpu_environment=cpu_environment,
            after_split=lambda _split: data_volume.commit(),
        )
        data_volume.commit()
        return record

    @app.function(image=image, cpu=4, memory=16384, timeout=3600, retries=0,
                  volumes={str(VOLUME_DATA_ROOT): data_volume})
    def compare_copies(old_rel: str, new_rel: str, splits: list[str]) -> dict:
        """Byte comparison of two cache copies on the Volume; neither leaves Modal."""
        old, new = VOLUME_DATA_ROOT / old_rel, VOLUME_DATA_ROOT / new_rel
        for path in (old, new):
            if not path.resolve().is_relative_to((VOLUME_DATA_ROOT / "cache").resolve()) or not path.is_dir():
                raise ValueError(f"{path} is not a cache directory on the Volume")
        return compare_dirs(old, new, splits)

    @app.local_entrypoint()
    def main(mode: str = "smoke", limit: int = 0, smoke_image_id: str = "", old_dir: str = "", new_dir: str = "",
             splits: str = ""):
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
        if status.stdout.strip():
            raise SystemExit("commit first: a Modal run must name a clean commit")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        if modal.__version__ != _locked_modal():
            raise SystemExit(f"modal client {modal.__version__} != requirements.lock pin {_locked_modal()}")
        if mode == "compare":
            if not (old_dir and new_dir and splits):
                raise SystemExit("--old-dir, --new-dir and --splits are required")
            print(json.dumps(compare_copies.remote(old_dir, new_dir, splits.split(",")), indent=2))
            return
        if mode == "imports":
            print(json.dumps({**container_import_check.remote(), "modal_client": modal.__version__}, indent=2))
            return
        if mode == "weights":
            print(json.dumps({**download_weights.remote(), "modal_client": modal.__version__}, indent=2))
            return
        if mode == "smoke":
            rows = limit or int(load_yaml(_ROOT / "configs" / "cache.yaml")["smoke_rows_per_split"])
        elif mode == "full":
            if not smoke_image_id:
                raise SystemExit("--smoke-image-id is required: the full run must use the smoke test's image")
            rows = 0
        else:
            raise SystemExit(f"unknown mode {mode}")
        stage = cpu_preflight.remote(commit, rows, smoke_image_id)
        print(json.dumps(stage, indent=2))
        client = modal.__version__
        print(json.dumps(cache_job.remote(commit, rows, stage["image_id"], client, stage["environment"], smoke_image_id), indent=2, default=str))
