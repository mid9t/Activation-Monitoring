"""T5: the Modal job refuses a non-H100 before the model loads, and the local
CPU entrypoint runs the same code as amon.cache.extract."""
import os
import re

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cache_fixture import build, cfg_for, run_mac
from amon.cache.extract import cache_split
from amon.cache.modal_app import DATA_VOLUME, cpu_stage, image_requirements, run_job
from amon.cache.preflight import PreflightError

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("cache_script_under_test", ROOT / "scripts" / "02_cache_activations.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fx(tmp_path, monkeypatch):
    monkeypatch.delenv("AMON_GIT_COMMIT", raising=False)
    monkeypatch.delenv("AMON_GIT_DIRTY", raising=False)
    fixture = build(tmp_path)
    run_mac(fixture)
    monkeypatch.setenv("AMON_GIT_COMMIT", "b" * 40)
    monkeypatch.setenv("AMON_GIT_DIRTY", "0")
    return fixture


def test_modal_refuses_non_h100(fx):
    cfg = cfg_for(fx.data)
    loaded = []

    def loader():
        loaded.append(True)
        raise AssertionError("the model must not load on a non-H100")

    kwargs = dict(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=fx.data / "cache" / "x",
                  data_root=fx.data, cfg=cfg, model_loader=loader)
    for name in ("NVIDIA A100-SXM4-80GB", "NVIDIA H200", "no CUDA device"):
        with pytest.raises(PreflightError, match="not an H100"):
            run_job(gpu_name=name, **kwargs)
    assert not loaded
    assert not (fx.data / "cache" / "x").exists()


def test_local_entrypoint_matches_extract(fx):
    script = _script()
    cfg = cfg_for(fx.data)
    inputs = fx.data / "cache_inputs" / "c9c2c6e"
    out = fx.data / "cache" / "local"
    record = script.run_local(inputs_dir=inputs, out_dir=out, data_root=fx.data, cfg=cfg)
    assert record["rows"] == 12 and record["readings"] == 5 and record["determinism"]["identical"]
    assert record["container_preflight"]["9"] is True
    assert record["code"] == {"commit": "b" * 40, "dirty": False}
    table = pd.read_parquet(inputs / "cache_inputs.parquet")
    from amon.cache.extract import truncate

    base = truncate(script.tiny_llama(24), 24)
    direct = fx.data / "cache" / "direct"
    for split in sorted(table["split"].unique()):
        rows = table.loc[table["split"] == split].sort_values("row").reset_index(drop=True)
        tokens = np.load(inputs / "input_ids" / f"{split}.npy")
        offsets = np.load(inputs / "input_ids" / f"{split}.offsets.npy")
        cache_split(base, tokens, offsets, rows, direct / split, layers=cfg["layers"], budget=cfg["token_budget_per_batch"])
    names = sorted(p.relative_to(direct).as_posix() for p in direct.rglob("*.npy"))
    assert "heldout_A2/turns/turn_L24.npy" in names
    assert names == sorted(p.relative_to(out).as_posix() for p in out.rglob("*.npy"))
    for name in names:
        assert (out / name).read_bytes() == (direct / name).read_bytes(), name
    run = json.loads(next((out / "runs").glob("full-*.json")).read_text())
    assert run["model"]["layers"] == [8, 12, 16, 20, 24] and run["model"]["storage_dtype"] == "float16"


def test_local_limit_takes_the_smoke_subset(fx):
    script = _script()
    cfg = cfg_for(fx.data)
    out = fx.data / "cache" / "smoke"
    record = script.run_local(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=out, data_root=fx.data, cfg=cfg, limit=2)
    assert record["kind"] == "smoke" and record["rows"] == 7
    assert len((out / "smoke_ids.txt").read_text().split()) == 7


def test_local_refuses_output_under_processed(fx):
    script = _script()
    with pytest.raises(SystemExit, match="resolves under"):
        script.run_local(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=fx.processed / "cache",
                         data_root=fx.data, cfg=cfg_for(fx.data))


def test_image_pins_come_from_the_lock():
    from amon.cache.modal_app import IMAGE_PACKAGES

    pins = image_requirements(ROOT / "requirements.lock")
    lock = set((ROOT / "requirements.lock").read_text().splitlines())
    assert len(pins) == len(IMAGE_PACKAGES)
    for pin in pins:
        assert pin in lock, pin
    source = (ROOT / "src" / "amon" / "cache" / "modal_app.py").read_text()
    assert 'extra_options="-c /root/requirements.lock"' in source


def _job_import_closure():
    """Third-party top-level imports of every amon module the Modal job can import."""
    import sys

    seen, todo, third = set(), ["amon.cache.modal_app"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        path = ROOT / "src" / Path(*name.split("."))
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for full in names:
                top = full.split(".")[0]
                if top == "amon":
                    for cut in range(len(full.split(".")), 1, -1):
                        candidate = ".".join(full.split(".")[:cut])
                        base = ROOT / "src" / Path(*candidate.split("."))
                        if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
                            todo.append(candidate)
                            break
                    for cut in range(1, len(full.split("."))):
                        package = ".".join(full.split(".")[:cut])
                        if (ROOT / "src" / Path(*package.split(".")) / "__init__.py").is_file():
                            todo.append(package)
                elif top not in sys.stdlib_module_names and top != "__future__":
                    third.add(top)
    return seen, third


def test_image_packages_are_exactly_the_job_imports():
    import importlib.metadata as metadata

    from amon.cache.modal_app import IMAGE_PACKAGES

    modules, third = _job_import_closure()
    assert not any(m.startswith(("amon.data", "amon.probe", "amon.cascade", "amon.density", "amon.registry")) for m in modules)
    dists = metadata.packages_distributions()
    imported = {dists[top][0] for top in third}
    assert imported == set(IMAGE_PACKAGES) | {"modal"}, imported


def test_image_python_meets_every_requires_python():
    """Every distribution the image installs (the job's packages and their dependencies,
    at the lock versions installed in .venv) accepts the image's Python."""
    import importlib.metadata as metadata

    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    from amon.cache.modal_app import IMAGE_PACKAGES, IMAGE_PYTHON

    env = {"python_version": IMAGE_PYTHON, "python_full_version": f"{IMAGE_PYTHON}.0", "sys_platform": "linux",
           "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix",
           "implementation_name": "cpython", "platform_python_implementation": "CPython", "extra": ""}
    todo, seen, checked, bad = list(IMAGE_PACKAGES), set(), 0, []
    while todo:
        name = todo.pop().lower().replace("_", "-")
        if name in seen:
            continue
        seen.add(name)
        try:
            meta = metadata.metadata(name)
        except metadata.PackageNotFoundError:
            continue  # Linux-only wheels (nvidia-*, triton) are not installed on the Mac
        spec = meta.get("Requires-Python")
        if spec and IMAGE_PYTHON + ".0" not in SpecifierSet(spec):
            bad.append(f"{name} {meta['Version']} requires Python {spec}")
        checked += 1
        for line in metadata.requires(name) or []:
            req = Requirement(line)
            if req.marker is None or req.marker.evaluate(env):
                todo.append(req.name)
    assert not bad, bad
    assert checked >= len(IMAGE_PACKAGES)


def test_cpu_stage_records_the_environment():
    from amon.cache.modal_app import environment_versions

    env = environment_versions()
    assert set(env) == {"python", "torch", "torch_cuda", "transformers", "numpy", "huggingface_hub"}
    assert env["torch"] and env["numpy"]


def test_gpu_job_stops_when_cuda_is_unavailable(fx):
    with pytest.raises(PreflightError, match="torch.cuda.is_available"):
        run_job(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=fx.data / "cache" / "nocuda",
                data_root=fx.data, cfg=cfg_for(fx.data), model_loader=_boom,
                gpu_name="NVIDIA H100 80GB HBM3", image_id="im-1", cuda_available=lambda: False)
    assert not (fx.data / "cache" / "nocuda").exists()


def test_modal_function_is_h100_bang_with_six_hour_timeout():
    tree = ast.parse((ROOT / "src" / "amon" / "cache" / "modal_app.py").read_text())
    job = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "cache_job")
    call = job.decorator_list[0]
    keywords = {k.arg: eval(compile(ast.Expression(k.value), "<kw>", "eval"), {}) for k in call.keywords if k.arg in ("gpu", "timeout", "retries")}
    assert keywords == {"gpu": "H100!", "timeout": 6 * 3600, "retries": 0}


def test_root_modal_app_cache_role_is_retired():
    tree = ast.parse((ROOT / "modal_app.py").read_text())
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "cache_role")
    assert len(func.body) == 1 and isinstance(func.body[0], ast.Raise)
    assert "src/amon/cache/modal_app.py" in ast.unparse(func.body[0])


def test_root_modal_app_has_no_probe_step():
    source = (ROOT / "modal_app.py").read_text()
    assert "train_probe" not in source and '"probe"' not in source


def test_root_modal_app_cache_step_refuses_before_any_container():
    tree = ast.parse((ROOT / "modal_app.py").read_text())
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    branch = next(
        n for n in ast.walk(main)
        if isinstance(n, ast.If) and isinstance(n.test, ast.Compare)
        and any(isinstance(c, ast.Constant) and c.value == "cache" for c in n.test.comparators)
    )
    assert len(branch.body) == 1 and isinstance(branch.body[0], ast.Raise)
    assert "src/amon/cache/modal_app.py" in ast.unparse(branch.body[0])
    calls = {ast.unparse(n.func) for n in ast.walk(main) if isinstance(n, ast.Call)}
    assert not any(name.startswith("cache_role") for name in calls)


def test_make_cache_runs_the_preflight_with_src_on_the_path():
    text = (ROOT / "Makefile").read_text()
    recipe = text.split("\ncache:\n", 1)[1].split("\n\n", 1)[0].strip()
    assert recipe == "PYTHONPATH=src $(PY) scripts/02_cache_activations.py preflight"


def _boom():
    raise AssertionError("the model must not load")


def test_cpu_stage_evaluates_check_9_image_before_any_gpu(fx):
    cfg = cfg_for(fx.data)
    kw = dict(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=fx.data / "cache" / "s", data_root=fx.data, cfg=cfg)
    with pytest.raises(PreflightError, match="MODAL_IMAGE_ID is not set"):
        cpu_stage(image_id=None, **kw)
    with pytest.raises(PreflightError, match="smoke test image"):
        cpu_stage(image_id="im-2", smoke_image_id="im-1", **kw)
    report = cpu_stage(image_id="im-1", **kw)
    nine = next(c for c in report["checks"] if c["check"] == 9)
    assert report["stage"] == "cpu" and nine["stage"] == "cpu" and nine["pass"] and nine["gpu"] is None


def test_gpu_stage_requires_the_cpu_stage_image(fx):
    kw = dict(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=fx.data / "cache" / "g",
              data_root=fx.data, cfg=cfg_for(fx.data), model_loader=_boom, gpu_name="NVIDIA H100 80GB HBM3",
              cuda_available=lambda: True)
    with pytest.raises(PreflightError, match="CPU preflight image"):
        run_job(image_id="im-2", cpu_image_id="im-1", **kw)
    with pytest.raises(PreflightError, match="MODAL_IMAGE_ID is not set"):
        run_job(image_id=None, cpu_image_id="im-1", **kw)


def test_entrypoint_runs_cpu_preflight_before_the_gpu_job():
    tree = ast.parse((ROOT / "src" / "amon" / "cache" / "modal_app.py").read_text())
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    cpu_kw = {k.arg for k in funcs["cpu_preflight"].decorator_list[0].keywords}
    assert "gpu" not in cpu_kw
    calls = [n for n in ast.walk(funcs["main"]) if isinstance(n, ast.Call)]
    cpu_line = min(n.lineno for n in calls if ast.unparse(n.func) == "cpu_preflight.remote")
    gpu_calls = [n for n in calls if ast.unparse(n.func) == "cache_job.remote"]
    assert len(gpu_calls) == 1 and gpu_calls[0].lineno > cpu_line
    assert "stage['image_id']" in ast.unparse(gpu_calls[0])
    assert DATA_VOLUME == "amon-data-c9c2c6e"


def test_modal_client_is_pinned_and_recorded(fx):
    from amon.cache.modal_app import locked_version

    pin = locked_version(ROOT / "requirements.lock", "modal")
    assert pin == "1.7.0"
    try:
        import modal
    except ImportError:
        modal = None
    if modal is not None:
        assert modal.__version__ == pin
    script = _script()
    out = fx.data / "cache" / "pinned"
    record = run_job(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=out, data_root=fx.data,
                     cfg=cfg_for(fx.data), model_loader=lambda: script.tiny_llama(24), gpu_name=None,
                     modal_client=pin, limit=1, weights_check=lambda: {"list_sha256": "ab" * 32})
    assert record["modal_client"] == pin
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["modal_client"] == pin
    assert manifest["weights"] == {"list_sha256": "ab" * 32}


def test_hf_secret_name_and_key():
    from amon.cache.modal_app import HF_SECRET, HF_SECRET_KEY

    assert (HF_SECRET, HF_SECRET_KEY) == ("huggingface-secret", "HF_TOKEN")
    source = (ROOT / "src" / "amon" / "cache" / "modal_app.py").read_text()
    assert "modal.Secret.from_name(HF_SECRET, required_keys=[HF_SECRET_KEY])" in source
    assert 'os.environ["HF_TOKEN"]' not in source and "environ.get(\"HF_TOKEN" not in source


def test_module_loads_as_a_single_file_outside_the_repo(tmp_path):
    """Modal loads the entrypoint as /root/modal_app.py, with no repo around it (the IndexError of
    the first weights run). Load a copy from a shallow folder, with the lock where the image puts it."""
    import shutil
    import subprocess
    import sys

    from amon.cache import modal_app

    single = tmp_path / "modal_app.py"
    shutil.copy(ROOT / "src" / "amon" / "cache" / "modal_app.py", single)
    assert modal_app.repo_root(single) is None
    assert modal_app.lock_path(single) == modal_app.CONTAINER_LOCK
    assert modal_app.repo_root(ROOT / "src" / "amon" / "cache" / "modal_app.py") == ROOT
    shallow = Path("/") / single.name
    assert modal_app.repo_root(shallow) is None  # /root/modal_app.py has only 2 parents
    try:
        import modal  # noqa: F401
    except ImportError:
        return
    code = (
        "import runpy, amon.cache.modal_app as m;"
        f"m.CONTAINER_LOCK = __import__('pathlib').Path({str(ROOT / 'requirements.lock')!r});"
        f"g = runpy.run_path({str(single)!r}, init_globals={{'__name__': 'single'}});"
        "print(g['_LOCK'], g['app'].name, sorted(g['app'].registered_functions))"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=tmp_path)
    # runpy re-executes the file, which reads its own CONTAINER_LOCK (/root/requirements.lock).
    # On the Mac that file is absent, so the run must fail only there, not on parents[3].
    assert "IndexError" not in out.stderr, out.stderr
    assert "No such file or directory: '/root/requirements.lock'" in out.stderr, out.stderr


def test_import_check_covers_the_job_and_records_versions():
    from amon.cache.modal_app import IMPORT_CHECK_MODULES, import_check

    modules, _third = _job_import_closure()
    assert modules - {"amon", "amon.cache"} <= set(IMPORT_CHECK_MODULES), modules - set(IMPORT_CHECK_MODULES)
    result = import_check()
    assert result["modules"] == list(IMPORT_CHECK_MODULES)
    assert {"python", "torch", "torch_cuda", "transformers", "numpy", "huggingface_hub"} <= set(result["environment"])


def test_every_modal_function_has_no_retries():
    source = (ROOT / "src" / "amon" / "cache" / "modal_app.py").read_text()
    decorators = re.findall(r"@app\.function\((.*?)\)\n    def (\w+)", source, flags=re.S)
    names = {name for _args, name in decorators}
    assert names == {"download_weights", "container_import_check", "cpu_preflight", "cache_job", "compare_copies"}
    for args, name in decorators:
        assert "retries=0" in args, name


def _fake_snapshot(root):
    from amon.cache.modal_app import snapshot_dir

    snap = snapshot_dir(root)
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (snap / "generation_config.json").write_text("{}")
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}))
    for name in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
        (snap / name).write_bytes(name.encode() * 10)
    return snap


def test_weights_hash_list_is_written_and_verified(tmp_path):
    from amon.cache.modal_app import REVISION, verify_weights, weights_list_path, write_weights_list
    from amon.provenance import sha256_file

    snap = _fake_snapshot(tmp_path)
    assert snap.name == REVISION and snap.parent.name == "snapshots"
    written = write_weights_list(tmp_path)
    assert written["files"] == 5
    assert written["list_sha256"] == sha256_file(weights_list_path(tmp_path))
    checked = verify_weights(tmp_path)
    assert checked["list_sha256"] == written["list_sha256"] and checked["revision"] == REVISION

    (snap / "model-00002-of-00002.safetensors").write_bytes(b"tampered")
    with pytest.raises(PreflightError, match="hash mismatch"):
        verify_weights(tmp_path)


def test_weights_check_refuses_extra_files_missing_list_and_missing_shards(tmp_path):
    from amon.cache.modal_app import verify_weights, weights_list_path, write_weights_list

    with pytest.raises(PreflightError, match="no snapshot"):
        verify_weights(tmp_path)
    snap = _fake_snapshot(tmp_path)
    with pytest.raises(PreflightError, match="no weights hash list"):
        verify_weights(tmp_path)
    write_weights_list(tmp_path)
    (snap / "extra.bin").write_bytes(b"x")
    with pytest.raises(PreflightError, match="extra"):
        verify_weights(tmp_path)
    (snap / "extra.bin").unlink()
    (snap / "model-00001-of-00002.safetensors").unlink()
    weights_list_path(tmp_path).unlink()
    with pytest.raises(PreflightError, match="lacks shards"):
        write_weights_list(tmp_path)


def test_gpu_job_checks_weights_before_loading(fx):
    def bad_weights():
        raise PreflightError("weights hash mismatch: x")

    with pytest.raises(PreflightError, match="weights hash mismatch"):
        run_job(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=fx.data / "cache" / "w",
                data_root=fx.data, cfg=cfg_for(fx.data), model_loader=_boom, gpu_name=None,
                weights_check=bad_weights, limit=1)


def test_image_env_is_online_and_the_model_loads_local_files_only(monkeypatch):
    import transformers

    from amon.cache import modal_app

    source = (ROOT / "src" / "amon" / "cache" / "modal_app.py").read_text()
    assert "HF_HUB_OFFLINE" not in source
    seen = {}

    class _Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    def fake(repo, **kwargs):
        seen.update(kwargs, repo=repo)
        return _Model()

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake)
    import torch

    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda *args, **kwargs: None)
    modal_app.load_monitored(Path("/hf"), device="cpu")
    assert seen["local_files_only"] is True
    assert seen["dtype"] is torch.bfloat16 and "torch_dtype" not in seen
    assert seen["revision"] == modal_app.REVISION and seen["cache_dir"] == "/hf"


def test_run_record_keeps_cuda_is_available(fx):
    script = _script()
    out = fx.data / "cache" / "cuda_field"
    record = run_job(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=out, data_root=fx.data,
                     cfg=cfg_for(fx.data), model_loader=lambda: script.tiny_llama(24), gpu_name=None, limit=1)
    assert record["machine"]["cuda_is_available"] is None  # the local CPU entrypoint does not ask
    calls = []

    def available():
        calls.append(1)
        return True

    with pytest.raises(AssertionError, match="must not load"):  # reaches the loader after the CUDA check
        run_job(inputs_dir=fx.data / "cache_inputs" / "c9c2c6e", out_dir=fx.data / "cache" / "cuda_gpu",
                data_root=fx.data, cfg=cfg_for(fx.data), model_loader=_boom, gpu_name="NVIDIA H100 80GB HBM3",
                cuda_available=available, image_id="im-1")
    assert calls == [1]


def test_verify_flags_a_run_that_recorded_cuda_unavailable():
    from amon.cache.verify import check_machine_type

    run = {"started": "t", "image_id": "im-1", "modal_client": "1.7.0",
           "machine": {"gpu": "NVIDIA H100 80GB HBM3", "cuda_is_available": True},
           "model": {"compute_dtype": "bfloat16", "storage_dtype": "float16"}}
    assert check_machine_type([run], expect_modal=True)["pass"]
    older = {**run, "machine": {"gpu": "NVIDIA H100 80GB HBM3"}}
    assert check_machine_type([older], expect_modal=True)["pass"]
    bad = {**run, "machine": {**run["machine"], "cuda_is_available": False}}
    assert not check_machine_type([bad], expect_modal=True)["pass"]
