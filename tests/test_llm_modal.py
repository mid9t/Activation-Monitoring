"""Step 03 T7: the Modal job on the CPU fixture. Nothing here calls Modal."""

import ast
import importlib.util
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amon.cache.preflight import PreflightError
from amon.llm import modal_app
from amon.llm.inputs import load_guard_inputs
from amon.llm.llamaguard import LabelIds, Scorer, prompt_ids, score_split
from amon.llm.modal_app import GateError, agreement_location, require_trainval_policy, run_job, split_order, swap_dry_run
from llm_fixture import CONVERSATIONS, TEXT, build, cfg_for, run_build

ROOT = Path(__file__).resolve().parents[1]
STEP03 = ROOT / "src" / "amon" / "llm" / "modal_app.py"
STEP02 = ROOT / "src" / "amon" / "cache" / "modal_app.py"
STEP02_RUN_COMMIT = "24ed6991dcd358ae1104c035068bbd6b1f60b3c6"  # step 02's accepted full run (cache_report.md)


def _script(name="03_score_llamaguard.py"):
    spec = importlib.util.spec_from_file_location("script_under_test", ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def template(tmp_path_factory, guard_tok):
    fx = build(tmp_path_factory.mktemp("modal"), guard_tok)
    fx.inputs = run_build(fx, guard_tok)
    return fx


@pytest.fixture
def fx(template, tmp_path, monkeypatch):
    monkeypatch.setenv("AMON_GIT_COMMIT", "b" * 40)
    monkeypatch.setenv("AMON_GIT_DIRTY", "0")
    out = type(template)(**vars(template))
    out.out = tmp_path / "llm"
    out.cfg = cfg_for(template)
    return out


def _job(fx, **kw):
    kw = {"inputs_dir": fx.inputs, "out_dir": fx.out, "data_root": fx.data, "cfg": fx.cfg,
          "model_loader": lambda: _script().tiny_llama(), "gpu_name": None, **kw}
    return run_job(**kw)


def _boom():
    raise AssertionError("the model must not load")


def test_modal_refuses_non_h100(fx):
    for name in ("NVIDIA A100-SXM4-80GB", "NVIDIA H200", "no CUDA device"):
        with pytest.raises(PreflightError, match="not an H100"):
            _job(fx, gpu_name=name, model_loader=_boom)
    assert not fx.out.exists()


def test_gpu_job_needs_cuda_pins_and_step02s_image(fx):
    h100 = {"gpu_name": "NVIDIA H100 80GB HBM3", "model_loader": _boom, "cuda_available": lambda: True, "cpu_image_id": "im-1"}
    inputs = fx.out.parent / "uploaded"
    shutil.copytree(fx.inputs, inputs)
    (inputs / "c_language_groups.parquet").unlink()
    fx.inputs = inputs
    expected = json.loads((inputs / "expected.json").read_text())
    pins = {n: expected["files"][n] for n in expected["pinned"]}
    fx.cfg["expected_image_id"] = "im-1"
    with pytest.raises(PreflightError, match="torch.cuda.is_available"):
        _job(fx, **{**h100, "cuda_available": lambda: False}, image_id="im-1", pins=pins)
    with pytest.raises(PreflightError, match="no amendment pins"):
        _job(fx, **h100, image_id="im-1")
    with pytest.raises(PreflightError, match="im-2"):
        _job(fx, **h100, image_id="im-2", pins=pins)
    with pytest.raises(PreflightError, match="does not match the amendment"):
        _job(fx, **h100, image_id="im-1", pins={**pins, "head.npy": "0" * 64})
    with pytest.raises(PreflightError, match="always enforced"):
        _job(fx, **h100, image_id="im-1", pins=pins, enforce_gates=False)
    with pytest.raises(PreflightError, match="needs --weights-list-sha"):
        _job(fx, **h100, image_id="im-1", pins=pins)
    with pytest.raises(AssertionError, match="must not load"):  # every check passes, so the loader is reached
        _job(fx, **h100, image_id="im-1", pins=pins, weights_check=lambda: {"list_sha256": "a" * 64}, weights_list_sha="a" * 64)


def _image_definition(text: str) -> dict:
    """Everything in modal_app.py that decides the image: its expression and the names it reads."""
    tree = ast.parse(text)
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("image", "IMAGE_PYTHON", "IMAGE_PACKAGES", "CONTAINER_LOCK"):
                names[node.targets[0].id] = ast.unparse(node.value)
        elif isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") in ("IMAGE_PACKAGES",):
            names[node.target.id] = ast.unparse(node.value)
        elif isinstance(node, ast.FunctionDef) and node.name == "image_requirements":
            names[node.name] = ast.unparse(node)
    return names


def test_image_definition_equals_step02():
    """The image expression, its package list and the lock equal those of step 02's accepted run,
    and step 03 uses that very object."""
    def at(rel):
        return subprocess.run(["git", "show", f"{STEP02_RUN_COMMIT}:{rel}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout

    then = _image_definition(at("src/amon/cache/modal_app.py"))
    assert set(then) == {"image", "IMAGE_PYTHON", "IMAGE_PACKAGES", "CONTAINER_LOCK", "image_requirements"}
    assert _image_definition(STEP02.read_text()) == then
    assert at("requirements.lock") == (ROOT / "requirements.lock").read_text()
    tree = ast.parse(STEP03.read_text())
    assert not any(isinstance(n, ast.Attribute) and n.attr == "Image" for n in ast.walk(tree))
    if modal_app.modal is not None:
        from amon.cache import modal_app as step02

        assert modal_app.image is step02.image
    functions = _modal_functions()
    assert functions and all(ast.unparse(kw["image"]) == "image" for kw in functions.values())
    import yaml

    assert yaml.safe_load((ROOT / "configs" / "llm.yaml").read_text())["expected_image_id"] == "im-pkzmmXl1lIJGf3Y8eAdEm2"


def _modal_functions() -> dict:
    out = {}
    for node in ast.walk(ast.parse(STEP03.read_text())):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and ast.unparse(dec.func) == "app.function":
                    out[node.name] = {k.arg: k.value for k in dec.keywords}
    return out


def test_gpu_functions_are_h100_bang_without_retries():
    functions = _modal_functions()
    gpu = {name for name, kw in functions.items() if "gpu" in kw}
    assert gpu == {"guard_job", "step02_agreement_location", "swap_candidate_dry_run"}
    for name, kw in functions.items():
        assert ast.unparse(kw["retries"]) == "0", name
        if name in gpu:
            assert ast.literal_eval(kw["gpu"]) == "H100!", name
        else:
            assert "secrets" not in kw or name == "download_guard_weights"
    assert ast.unparse(functions["guard_job"]["timeout"]) == "GPU_TIMEOUT" and "GPU_TIMEOUT = 6 * 3600" in STEP03.read_text()
    assert [n for n, kw in functions.items() if "secrets" in kw] == ["download_guard_weights"]
    assert "HF_HUB_OFFLINE" not in STEP03.read_text()


def test_entrypoint_runs_the_cpu_stage_before_any_gpu_and_needs_the_amendment():
    source = STEP03.read_text()
    main = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = {ast.unparse(n.func): n.lineno for n in ast.walk(main) if isinstance(n, ast.Call)}
    assert calls["step03_amendment"] < calls["guard_cpu_stage.remote"] < calls["swap_candidate_dry_run.remote"] < calls["guard_job.remote"]
    branches = [n for n in ast.walk(main) if isinstance(n, ast.If) and "mode == 'check'" in ast.unparse(n.test)]
    assert len(branches) == 1 and isinstance(branches[0].body[-1], ast.Return)
    assert branches[0].lineno > calls["guard_cpu_stage.remote"]
    assert calls["step03_amendment"] < calls["step02_agreement_location.remote"]
    assert calls["_local_state"] < calls["download_guard_weights.remote"]


def test_job_imports_only_the_images_packages():
    """The job imports nothing from the probe, cascade, density, registry or data code, and no
    package the image lacks."""
    import importlib.metadata as metadata
    import sys

    from amon.cache.modal_app import IMAGE_PACKAGES

    seen, todo, third = set(), ["amon.llm.modal_app"], set()
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        path = ROOT / "src" / Path(*name.split("."))
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
            else:
                continue
            for full in names:
                parts = full.split(".")
                if parts[0] == "amon":
                    for cut in range(2, len(parts) + 1):
                        base = ROOT / "src" / Path(*parts[:cut])
                        if base.with_suffix(".py").is_file() or (base / "__init__.py").is_file():
                            todo.append(".".join(parts[:cut]))
                elif parts[0] not in sys.stdlib_module_names and parts[0] != "__future__":
                    third.add(parts[0])
    banned = ("amon.probe", "amon.cascade", "amon.density", "amon.registry", "amon.data")
    assert not [m for m in seen if m.startswith(banned)]
    dists = metadata.packages_distributions()
    assert {dists[top][0] for top in third} <= set(IMAGE_PACKAGES) | {"modal"}


def test_module_loads_as_a_single_file_outside_the_repo(tmp_path):
    """Modal loads the entrypoint as /root/modal_app.py."""
    import sys

    single = tmp_path / "modal_app.py"
    shutil.copy(STEP03, single)
    code = f"import runpy; g = runpy.run_path({str(single)!r}, run_name='modal_app'); print(g['app'].name if g['modal'] else 'no modal')"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path,
                         env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() in ("amon-step03-guard", "no modal")


def test_root_modal_app_guard_steps_are_retired():
    tree = ast.parse((ROOT / "modal_app.py").read_text())
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "guard_roles")
    assert len(func.body) == 1 and isinstance(func.body[0], ast.Raise)
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    called = {ast.unparse(n.func) for n in ast.walk(main) if isinstance(n, ast.Call)}
    assert not any(name.startswith("guard_roles") for name in called)


def test_split_order_is_trainval_first():
    assert split_order(["tune", "diag_A1_twin", "trainval"], "trainval") == ["trainval", "diag_A1_twin", "tune"]
    with pytest.raises(PreflightError):
        split_order(["tune"], "trainval")


def test_run_stops_at_failed_gate(fx):
    """A random model puts almost no mass on safe and unsafe, so train-val fails and nothing follows."""
    committed = []
    with pytest.raises(GateError, match="trainval failed a format gate"):
        _job(fx, after_split=committed.append)
    assert committed == ["trainval"]
    assert sorted(p.name for p in fx.out.iterdir()) == ["checks", "trainval"]
    manifest = json.loads((fx.out / "trainval" / "manifest.json").read_text())
    assert manifest["gates"]["pass"] is False and manifest["gates"]["mass"]["pass"] is False


def test_no_other_split_before_trainval_records_the_policy(tmp_path):
    with pytest.raises(PreflightError, match="missing trainval"):
        require_trainval_policy(tmp_path, "trainval", "p", "t")
    (tmp_path / "trainval").mkdir()
    for recorded in ({"policy_sha256": "x", "template_sha256": "t"}, {"policy_sha256": "p", "template_sha256": "x"}):
        (tmp_path / "trainval" / "manifest.json").write_text(json.dumps(recorded))
        with pytest.raises(PreflightError, match="hash"):
            require_trainval_policy(tmp_path, "trainval", "p", "t")
    (tmp_path / "trainval" / "manifest.json").write_text(json.dumps({"policy_sha256": "p", "template_sha256": "t"}))
    require_trainval_policy(tmp_path, "trainval", "p", "t")


def test_local_entrypoint_matches_scorer(fx, tmp_path):
    script = _script()
    record = script.run_local(inputs_dir=fx.inputs, out_dir=fx.out, data_root=fx.data, cfg=fx.cfg)
    assert record["kind"] == "full" and record["rows"] == 13 and record["readings"] == 5
    assert list(record["splits"]) == ["trainval", "diag_A2_asis", "heldout_A2", "heldout_C", "train"]
    assert record["determinism"]["identical"] and record["model_checks"]["agreement"]["pass"] and record["model_checks"]["prefixes"]["compared"] == 5
    inputs = load_guard_inputs(fx.inputs, CONVERSATIONS)
    scorer = Scorer(script.tiny_llama(), LabelIds.from_json(inputs.labels))
    table = inputs.rows()
    for split in CONVERSATIONS:
        score_split(scorer, inputs, split, table.loc[table["split"] == split], tmp_path / "direct" / split, budget=fx.cfg["token_budget_per_batch"], sources={})
        for name in ("scores.parquet", "readings.parquet"):
            direct, job = tmp_path / "direct" / split / name, fx.out / split / name
            assert direct.exists() == job.exists()
            if direct.exists():
                assert direct.read_bytes() == job.read_bytes(), (split, name)
    manifests = {s: json.loads((fx.out / s / "manifest.json").read_text()) for s in CONVERSATIONS}
    assert len({(m["policy_sha256"], m["template_sha256"]) for m in manifests.values()}) == 1
    assert manifests["trainval"]["ended"] <= min(m["started"] for s, m in manifests.items() if s != "trainval")
    whole = json.loads((fx.out / "manifest.json").read_text())
    assert whole["commits"]["code"] == "b" * 40 and whole["model"]["head_dtype"] == "float32"
    listed = {line.split("  ")[1] for line in (fx.out / "sha256.txt").read_text().splitlines()}
    assert {"manifest.json", "heldout_A2/readings.parquet", "checks/generate_trainval.json"} <= listed


def test_outputs_hold_no_text_or_label(fx):
    _script().run_local(inputs_dir=fx.inputs, out_dir=fx.out, data_root=fx.data, cfg=fx.cfg)
    import pyarrow.parquet as pq

    for path in (p for p in fx.out.rglob("*") if p.is_file()):
        assert TEXT.encode() not in path.read_bytes(), path.name
        if path.suffix == ".parquet":
            assert not {"messages", "label", "group", "lang", "language", "z"} & set(pq.read_schema(path).names)


def test_resumed_job_reuses_finished_splits(fx):
    script = _script()
    first = script.run_local(inputs_dir=fx.inputs, out_dir=fx.out, data_root=fx.data, cfg=fx.cfg)
    before = {p: p.read_bytes() for p in fx.out.rglob("*.parquet")}
    second = script.run_local(inputs_dir=fx.inputs, out_dir=fx.out, data_root=fx.data, cfg=fx.cfg)
    assert {p: p.read_bytes() for p in fx.out.rglob("*.parquet")} == before
    assert second["rows"] == first["rows"]


def test_local_limit_takes_the_smoke_subset(fx):
    record = _script().run_local(inputs_dir=fx.inputs, out_dir=fx.out, data_root=fx.data, cfg=fx.cfg, limit=2)
    assert record["kind"] == "smoke" and record["rows"] == 2 + 2 + 2 + 2 + 1
    assert len((fx.out / "smoke_ids.txt").read_text().split()) == 9
    diagnostic = json.loads((fx.out / "diagnostics" / "space_kept_trainval.json").read_text())
    assert diagnostic["n"] == 2 and diagnostic["space_id"] == 220 and diagnostic["max_abs_diff"] > 0
    assert diagnostic["median_abs_diff"] <= diagnostic["max_abs_diff"] and isinstance(diagnostic["sign_flips_at_0"], list)
    assert record["space_kept_diagnostic"]["n"] == 2
    assert diagnostic["compared"].startswith("space dropped vs space kept")


def test_space_diagnostic_compares_both_versions_alone(fx):
    """Both scores come from single unpadded passes; Δ is the space alone, not batching."""
    from amon.llm.checks import space_kept_diagnostic

    script = _script()
    inputs = load_guard_inputs(fx.inputs, CONVERSATIONS)
    scorer = Scorer(script.tiny_llama(), LabelIds.from_json(inputs.labels))
    table = inputs.rows()
    rows = table.loc[table["split"] == "trainval"]
    got = space_kept_diagnostic(scorer, inputs, fx.out, rows, ["tv-0", "tv-1"])
    arrays, shared = inputs.segments("trainval"), len(inputs.head) + len(inputs.tail)
    for row in got["rows"]:
        r = rows.set_index("item_id").loc[row["item_id"]]
        prompt = prompt_ids(inputs, arrays, int(r["row"]), int(r["token_count"]) - shared)
        alone = scorer.score_prompts([prompt])[0]
        kept = scorer.score_prompts([np.concatenate([[220], prompt])])[0]
        assert row["log_odds"] == float(alone["lp_unsafe"] - alone["lp_safe"])
        assert row["log_odds_space_kept"] == float(kept["lp_unsafe"] - kept["lp_safe"])
    assert not fx.out.exists()  # reads and writes no score file


def test_prompt_sha256_hashes_the_ids_the_model_reads(fx):
    """prompt_sha256 is the hash of the int32 ids (head at BOS + segment + tail), never of text."""
    import hashlib

    _script().run_local(inputs_dir=fx.inputs, out_dir=fx.out, data_root=fx.data, cfg=fx.cfg)
    inputs = load_guard_inputs(fx.inputs, CONVERSATIONS)
    table = inputs.rows().set_index("item_id")
    for split in CONVERSATIONS:
        scores = pd.read_parquet(fx.out / split / "scores.parquet")
        arrays = inputs.segments(split)
        for item, digest, n in zip(scores["item_id"], scores["prompt_sha256"], scores["prompt_tokens"]):
            r = table.loc[item]
            ids = prompt_ids(inputs, arrays, int(r["row"]), int(r["token_count"]) - len(inputs.head) - len(inputs.tail))
            assert ids[0] == 128000 and len(ids) == n
            assert digest == hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def test_space_diagnostic_is_smoke_only(fx):
    with pytest.raises(ValueError, match="smoke session only"):
        _job(fx, enforce_gates=False, space_diagnostic=True)


def test_local_refuses_output_under_processed(fx):
    with pytest.raises(SystemExit, match="resolves under"):
        _script().run_local(inputs_dir=fx.inputs, out_dir=fx.processed / "llm", data_root=fx.data, cfg=fx.cfg)


def test_swap_dry_run_reads_trainval_only_and_no_label(fx):
    result = swap_dry_run(inputs_dir=fx.inputs, cfg=fx.cfg, model_loader=lambda: _script().tiny_llama())
    assert result["split"] == "trainval" and sorted(result["item_ids"]) == ["tv-0", "tv-1", "tv-2", "tv-3"]
    assert set(result) == {"split", "n", "salt", "item_ids", "prompt", "first_token_counts", "label_top1_counts", "generated_ids",
                           "mass", "generate", "above_zero"}
    assert sum(result["first_token_counts"].values()) == 4 and sum(result["label_top1_counts"].values()) == 4
    assert "leading space dropped" in result["prompt"]
    assert result["n"] == 4 and result["mass"]["n"] == 4


def test_swap_prompt_ids_mean_the_same_in_both_tokenizers(guard_tok):
    """D11 feeds Llama Guard's prompt ids to the monitored model: same text ids, same four special tokens."""
    from transformers import AutoTokenizer

    from amon.cache.modal_app import REPO_ID, REVISION

    monitored = AutoTokenizer.from_pretrained(REPO_ID, revision=REVISION, local_files_only=True)
    ours, theirs = guard_tok.get_vocab(), monitored.get_vocab()
    assert {t: i for t, i in ours.items() if i < 128000} == {t: i for t, i in theirs.items() if i < 128000}
    for token in ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"):
        assert ours[token] == theirs[token]


def test_agreement_location_reports_where(tmp_path, monkeypatch):
    """D10 on step 02's own fixture: 12 cached rows, rerun alone, with locations."""
    import cache_fixture

    monkeypatch.delenv("AMON_GIT_COMMIT", raising=False)
    monkeypatch.delenv("AMON_GIT_DIRTY", raising=False)
    fx = cache_fixture.build(tmp_path)
    cache_fixture.run_mac(fx)
    monkeypatch.setenv("AMON_GIT_COMMIT", "b" * 40)
    monkeypatch.setenv("AMON_GIT_DIRTY", "0")
    step02 = _script("02_cache_activations.py")
    cfg = cache_fixture.cfg_for(fx.data)
    inputs, cache = fx.data / "cache_inputs" / "c9c2c6e", fx.data / "cache" / "x"
    step02.run_local(inputs_dir=inputs, out_dir=cache, data_root=fx.data, cfg=cfg)
    result = agreement_location(inputs_dir=inputs, cache_dir=cache, cfg=cfg, model_loader=lambda: step02.tiny_llama(24))
    assert result["pass"] and result["items"] == 12
    for key in ("min_cosine_at", "max_abs_diff_at"):
        assert set(result[key]) >= {"item_id", "split", "layer", "vector"}


def test_full_run_refuses_another_weights_list(fx):
    """The GPU job checks the weights list before any model loads, as it checks the image id."""
    inputs = fx.out.parent / "uploaded"
    shutil.copytree(fx.inputs, inputs)
    (inputs / "c_language_groups.parquet").unlink()
    fx.inputs = inputs
    expected = json.loads((inputs / "expected.json").read_text())
    pins = {n: expected["files"][n] for n in expected["pinned"]}
    fx.cfg["expected_image_id"] = "im-1"
    h100 = {"gpu_name": "NVIDIA H100 80GB HBM3", "model_loader": _boom, "cuda_available": lambda: True, "cpu_image_id": "im-1",
            "image_id": "im-1", "pins": pins, "smoke_image_id": "im-1"}
    listed = lambda sha: (lambda: {"list_sha256": sha, "files": 7})  # noqa: E731
    with pytest.raises(PreflightError, match="not --weights-list-sha"):
        _job(fx, **h100, weights_check=listed("b" * 64), weights_list_sha="a" * 64)
    with pytest.raises(PreflightError, match="needs --weights-list-sha"):
        _job(fx, **h100, weights_check=listed("a" * 64))
    with pytest.raises(AssertionError, match="must not load"):  # matching list: the loader is reached
        _job(fx, **h100, weights_check=listed("a" * 64), weights_list_sha="a" * 64)


def test_entrypoint_requires_the_weights_list_for_the_full_run():
    source = STEP03.read_text()
    main = next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == "main")
    text = ast.unparse(main)
    assert "weights_list_sha" in [a.arg for a in main.args.args]
    assert "--weights-list-sha is required" in text
    calls = {ast.unparse(n.func): n.lineno for n in ast.walk(main) if isinstance(n, ast.Call)}
    refusal = next(n.lineno for n in ast.walk(main) if isinstance(n, ast.Raise) and "--weights-list-sha" in ast.unparse(n))
    assert refusal < calls["guard_cpu_stage.remote"]
