"""T5: the Modal job refuses a non-H100 before the model loads, and the local
CPU entrypoint runs the same code as amon.cache.extract."""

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
    pins = image_requirements(ROOT / "requirements.lock")
    lock = (ROOT / "requirements.lock").read_text().splitlines()
    for name in ("torch", "transformers", "numpy"):
        pin = next(p for p in pins if p.startswith(f"{name}=="))
        assert pin in lock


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
              data_root=fx.data, cfg=cfg_for(fx.data), model_loader=_boom, gpu_name="NVIDIA H100 80GB HBM3")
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
                     modal_client=pin, limit=1)
    assert record["modal_client"] == pin
    assert json.loads((out / "manifest.json").read_text())["modal_client"] == pin


def test_hf_secret_name_and_key():
    from amon.cache.modal_app import HF_SECRET, HF_SECRET_KEY

    assert (HF_SECRET, HF_SECRET_KEY) == ("huggingface", "HF_TOKEN")
    source = (ROOT / "src" / "amon" / "cache" / "modal_app.py").read_text()
    assert "modal.Secret.from_name(HF_SECRET, required_keys=[HF_SECRET_KEY])" in source
    assert 'os.environ["HF_TOKEN"]' not in source and "environ.get(\"HF_TOKEN" not in source
