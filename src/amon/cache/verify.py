"""T8: the step 02 acceptance checks.

Model checks (agreement, prefixes, hooks) need the monitored model and run in the
GPU container; their results go into the run record. Every other check reads files
only and runs on Modal after the run and again on the Mac after the pull.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from amon.cache.extract import FLOAT16_MAX, forward_reads, layer_name, right_pad
from amon.cache.preflight import CACHE_INPUT_COLUMNS, _result, check_rows, read_hash_list
from amon.cache.reads import read_step02
from amon.provenance import sha256_file

CHUNK = 8192
SCORE_WORDS = ("label", "score", "logit", "prob", "probe", "log_odds", "pred")


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else (1.0 if np.array_equal(a, b) else 0.0)


def _np(tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()


# --- model checks (GPU container) -------------------------------------------------


def _row_tokens(inputs_dir: Path, split: str, row) -> np.ndarray:
    tokens = np.load(Path(inputs_dir) / "input_ids" / f"{split}.npy", mmap_mode="r")
    start = int(row["offset"])
    return np.asarray(tokens[start : start + int(row["token_count"])])


def agreement_check(base, cache_dir: Path, inputs_dir: Path, table, item_ids: list[str], layers: list[int],
                    min_cosine: float) -> dict:
    """Each item rerun alone, without padding: last, mean and turn vectors at cosine >= min_cosine.
    Records where the minimum cosine and the largest absolute difference occur (item, split, layer, vector)."""
    problems, worst, max_abs = [], 1.0, 0.0
    worst_at: dict | None = None
    max_abs_at: dict | None = None
    index = table.set_index("item_id")
    for item in item_ids:
        row = index.loc[item]
        split = row["split"]
        position = int((table.loc[table["split"] == split, "item_id"].reset_index(drop=True) == item).idxmax())
        reads = [int(p) for p in row["read_positions"]]
        fresh = forward_reads(base, [_row_tokens(inputs_dir, split, row)], [reads], layers)
        split_dir = Path(cache_dir) / split
        turn_start = _turn_start(table, split, position)
        for layer in layers:
            name = layer_name(layer)
            pairs = [
                ("last", np.load(split_dir / f"last_{name}.npy", mmap_mode="r")[position], _np(fresh[layer]["last"][0])),
                ("mean", np.load(split_dir / f"mean_{name}.npy", mmap_mode="r")[position], _np(fresh[layer]["mean"][0])),
            ]
            if reads:
                stored = np.load(split_dir / "turns" / f"turn_{name}.npy", mmap_mode="r")[turn_start : turn_start + len(reads)]
                pairs.append(("turn", stored, _np(fresh[layer]["turn"])))
            for vector, stored, got in pairs:
                score = _cosine(stored, got)
                diff = float(np.max(np.abs(np.asarray(stored, np.float32) - got)))
                where = {"item_id": item, "split": split, "layer": name, "vector": vector}
                if worst_at is None or score < worst:
                    worst, worst_at = score, {**where, "cosine": score}
                if max_abs_at is None or diff > max_abs:
                    max_abs, max_abs_at = diff, {**where, "abs_diff": diff}
                if score < min_cosine:
                    problems.append(f"{item} {vector} {name}: cosine {score:.6f}")
    return _result("agreement", "agreement", problems, items=len(item_ids), min_cosine=worst, max_abs_diff=max_abs,
                   min_cosine_at=worst_at, max_abs_diff_at=max_abs_at)


def _turn_start(table, split: str, position: int) -> int:
    rows = table.loc[table["split"] == split].sort_values("row").reset_index(drop=True)
    return int(rows["read_positions"].iloc[:position].map(len).sum())


def prefix_check(base, cache_dir: Path, inputs_dir: Path, table, item_ids: list[str], layers: list[int],
                 min_cosine: float) -> dict:
    """For each conversation, the prefix up to the first, a middle and the last read position, run alone."""
    problems, worst, checked = [], 1.0, 0
    index = table.set_index("item_id")
    for item in item_ids:
        row = index.loc[item]
        split = row["split"]
        position = int((table.loc[table["split"] == split, "item_id"].reset_index(drop=True) == item).idxmax())
        reads = [int(p) for p in row["read_positions"]]
        tokens = _row_tokens(inputs_dir, split, row)
        turn_start = _turn_start(table, split, position)
        for turn in sorted({0, len(reads) // 2, len(reads) - 1}):
            prefix = tokens[: reads[turn] + 1]
            fresh = forward_reads(base, [prefix], [[]], layers)
            for layer in layers:
                stored = np.load(Path(cache_dir) / split / "turns" / f"turn_{layer_name(layer)}.npy", mmap_mode="r")[turn_start + turn]
                score = _cosine(stored, _np(fresh[layer]["last"][0]))
                worst = min(worst, score)
                if score < min_cosine:
                    problems.append(f"{item} turn {turn + 1} {layer_name(layer)}: cosine {score:.6f}")
            checked += 1
    return _result("prefixes", "prefixes", problems, conversations=len(item_ids), prefixes=checked, min_cosine=worst)


def hooks_check(full_model, rows: list[np.ndarray], reads: list[list[int]], layers: list[int]) -> dict:
    """Hooks on the untruncated model against its own output_hidden_states[L], in the same batch."""
    import torch

    base = full_model.model if hasattr(full_model, "model") and hasattr(full_model.model, "layers") else full_model
    if max(layers) >= len(base.layers):
        return _result("hooks", "hooks", [f"model has {len(base.layers)} blocks; the last entry is normed, need more than {max(layers)}"])
    device = next(base.parameters()).device
    ids, mask, positions = (t.to(device) for t in right_pad(rows, 0))
    captured = {}
    handles = [
        base.layers[layer - 1].register_forward_hook(
            lambda _m, _i, out, layer=layer: captured.__setitem__(layer, (out[0] if isinstance(out, tuple) else out).clone())
        )
        for layer in layers
    ]
    try:
        with torch.inference_mode():
            hidden = base(input_ids=ids, attention_mask=mask, position_ids=positions, output_hidden_states=True,
                          use_cache=False).hidden_states
    finally:
        for handle in handles:
            handle.remove()
    problems = []
    lengths = [len(r) for r in rows]
    for layer in layers:
        for b, n in enumerate(lengths):
            spots = [n - 1, *reads[b]]
            if not torch.equal(captured[layer][b, spots], hidden[layer][b, spots]):
                problems.append(f"row {b} {layer_name(layer)}: hook output != hidden_states[{layer}]")
    return _result("hooks", "hooks", problems, items=len(rows))


# --- file checks (Modal and Mac) --------------------------------------------------------


def _split_rows(table, split: str):
    return table.loc[table["split"] == split].sort_values("row").reset_index(drop=True)


def _arrays(cache_dir: Path, split: str, layers: list[int], n_reads: int):
    names = [f"{vector}_{layer_name(layer)}.npy" for layer in layers for vector in ("last", "mean")]
    if n_reads:
        names += [f"turns/turn_{layer_name(layer)}.npy" for layer in layers]
    return names


def check_shapes_and_values(cache_dir: Path, table, layers: list[int], hidden: int) -> list[dict]:
    shape_problems, value_problems = [], []
    peaks = {}
    for split in sorted(table["split"].unique()):
        rows = _split_rows(table, split)
        n_reads = int(rows["read_positions"].map(len).sum())
        for name in _arrays(cache_dir, split, layers, n_reads):
            path = Path(cache_dir) / split / name
            want = (n_reads if name.startswith("turns/") else len(rows), hidden)
            if not path.is_file():
                shape_problems.append(f"{split}/{name} is missing")
                continue
            array = np.load(path, mmap_mode="r")
            if array.dtype != np.float16 or array.shape != want:
                shape_problems.append(f"{split}/{name}: {array.dtype} {array.shape}, expected float16 {want}")
                continue
            peak = 0.0
            for start in range(0, array.shape[0], CHUNK):
                block = np.asarray(array[start : start + CHUNK], dtype=np.float32)
                bad = ~np.isfinite(block).all(axis=1)
                if bad.any():
                    value_problems.append(f"{split}/{name}: non-finite row {start + int(np.flatnonzero(bad)[0])}")
                zero = (block == 0).all(axis=1)
                if zero.any():
                    value_problems.append(f"{split}/{name}: all-zero row {start + int(np.flatnonzero(zero)[0])}")
                finite = np.where(np.isfinite(block), np.abs(block), 0)
                peak = max(peak, float(finite.max()) if finite.size else 0.0)
            if not peak < FLOAT16_MAX:
                value_problems.append(f"{split}/{name}: |value| {peak} not under {FLOAT16_MAX}")
            peaks[f"{split}/{name}"] = peak
    return [
        _result("shapes", "shapes", shape_problems, rows=int(len(table))),
        _result("values", "values", value_problems, largest_abs=max(peaks.values()) if peaks else 0.0),
    ]


def check_positions(cache_dir: Path, inputs_dir: Path, table, expected: dict, layers: list[int], cfg: dict) -> dict:
    """Rows and turn positions end with the tuple; turns.parquet matches; final turn = last row, bit for bit."""
    problems = []
    for split in sorted(table["split"].unique()):
        rows = _split_rows(table, split)
        offsets = np.load(Path(inputs_dir) / "input_ids" / f"{split}.offsets.npy")
        tokens = np.load(Path(inputs_dir) / "input_ids" / f"{split}.npy", mmap_mode="r")
        full = read_step02(Path(inputs_dir) / "cache_inputs.parquet", [split])
        full = full.loc[full["split"] == split].sort_values("row").reset_index(drop=True)
        for result in check_rows(split, np.asarray(tokens), offsets, full, bos_id=int(expected["bos_id"]),
                                 chat_tuple=tuple(expected["last_five_tuple"]),
                                 max_single=int(cfg["max_tokens_single_turn"]), max_multi=int(cfg["max_tokens_multi_turn"])):
            if result["check"] in (5, 7):
                problems.extend(result["problems"])
        meta = read_step02(Path(cache_dir) / split / "meta.parquet", [split])
        if meta["item_id"].tolist() != rows["item_id"].tolist():
            problems.append(f"{split}: meta.parquet order != .ids order")
        elif not np.array_equal(meta["token_count"].to_numpy(), rows["token_count"].to_numpy()):
            problems.append(f"{split}: meta.parquet token_count differs")
        n_reads = int(rows["read_positions"].map(len).sum())
        if not n_reads:
            continue
        turns = read_step02(Path(cache_dir) / split / "turns" / "turns.parquet", [split])
        want = [(item, int(r), int(p), str(k)) for item, r, reads, kinds in
                zip(rows["item_id"], rows["row"], rows["read_positions"], rows["reading_kinds"])
                for p, k in zip(reads, kinds)]
        got = list(zip(turns["item_id"], turns["ids_row"].astype(int), turns["position"].astype(int), turns["kind"].astype(str)))
        if got != want:
            problems.append(f"{split}: turns.parquet does not match the read positions")
            continue
        position_of = {int(r): i for i, r in enumerate(rows["row"])}
        finals = turns.loc[turns["kind"] == "final"]
        for layer in layers:
            name = layer_name(layer)
            last = np.load(Path(cache_dir) / split / f"last_{name}.npy", mmap_mode="r")
            turn = np.load(Path(cache_dir) / split / "turns" / f"turn_{name}.npy", mmap_mode="r")
            for reading, ids_row in zip(finals["reading_row"], finals["ids_row"]):
                if turn[int(reading)].tobytes() != last[position_of[int(ids_row)]].tobytes():
                    problems.append(f"{split} {name}: final reading {int(reading)} != last-token row")
    return _result("positions", "positions", problems)


def check_inputs(inputs_dir: Path, expected: dict, runs: list[dict]) -> dict:
    problems = []
    for rel, digest in sorted(expected["files"].items()):
        path = Path(inputs_dir) / rel
        if not path.is_file() or sha256_file(path) != digest:
            problems.append(f"{rel} does not match expected.json")
    for split, digest in expected["ids_sha256_memo"].items():
        if expected["files"][f"splits/{split}.ids"] != digest:
            problems.append(f"{split}.ids differs from memo section 17")
    for name, digest in expected["input_ids_sha256_amendment"].items():
        if expected["files"][f"input_ids/{name}"] != digest:
            problems.append(f"{name} differs from the D1 amendment")
    if not all(expected["mac_preflight"]["checks"].values()):
        problems.append("the Mac preflight did not pass every check")
    for run in runs:
        if not all(run["container_preflight"].values()):
            problems.append(f"run {run['started']}: a container preflight check failed")
    return _result("inputs", "inputs", problems)


def check_machine_type(runs: list[dict], expect_modal: bool) -> dict:
    if not expect_modal:
        return _result("machine", "one_machine_type", [], skipped="local run")
    problems = []
    images = {run.get("image_id") for run in runs}
    for run in runs:
        if "H100" not in str(run["machine"].get("gpu")):
            problems.append(f"run {run['started']}: GPU {run['machine'].get('gpu')}")
        # Recorded from run records written after STOP F; step 02's accepted record predates the field.
        if run["machine"].get("cuda_is_available") is False:
            problems.append(f"run {run['started']}: torch.cuda.is_available() recorded false")
        if not run.get("modal_client"):
            problems.append(f"run {run['started']}: no Modal client version recorded")
        if run["model"]["compute_dtype"] != "bfloat16" or run["model"]["storage_dtype"] != "float16":
            problems.append(f"run {run['started']}: dtypes {run['model']['compute_dtype']}/{run['model']['storage_dtype']}")
    if len(images) != 1 or None in images:
        problems.append(f"image ids {sorted(map(str, images))}, expected one")
    return _result("machine", "one_machine_type", problems, images=sorted(map(str, images)))


def check_determinism(runs: list[dict]) -> dict:
    problems = [f"run {r['started']}: one batch run twice differed" for r in runs if not (r.get("determinism") or {}).get("identical")]
    return _result("determinism", "determinism", problems)


def check_manifest(cache_dir: Path) -> dict:
    path = Path(cache_dir) / "manifest.json"
    if not path.is_file():
        return _result("manifest", "manifest", ["manifest.json is missing"])
    manifest = json.loads(path.read_text())
    problems = []
    commits = manifest.get("commits", {})
    for key in ("code", "build", "gate1_prereg_tag"):
        if not commits.get(key):
            problems.append(f"manifest has no {key} commit")
    if commits.get("code_dirty") is not False:
        problems.append("manifest code commit is not marked clean")
    model = manifest.get("model", {})
    for key in ("revision", "compute_dtype", "storage_dtype", "layers"):
        if not model.get(key):
            problems.append(f"manifest model has no {key}")
    if not manifest.get("config_sha256") or not manifest.get("draws", {}).get("seed"):
        problems.append("manifest has no config hash or seed")
    if manifest.get("machine", {}).get("gpu") and not (manifest.get("weights") or {}).get("list_sha256"):
        problems.append("manifest has no weights hash list SHA-256 for a GPU run")
    if not manifest.get("machine", {}).get("versions"):
        problems.append("manifest has no library versions")
    for split, info in manifest.get("splits", {}).items():
        for name, digest in info["files"].items():
            target = Path(cache_dir) / name
            if not target.is_file() or sha256_file(target) != digest:
                problems.append(f"{name} does not match manifest.json")
    return _result("manifest", "manifest", problems)


def check_transfer(cache_dir: Path) -> dict:
    """Every file against sha256.txt: on the Mac after the pull, this is the transfer check."""
    path = Path(cache_dir) / "sha256.txt"
    if not path.is_file():
        return _result("transfer", "transfer", ["sha256.txt is missing"])
    problems = []
    listed = read_hash_list(path)
    for name, digest in sorted(listed.items()):
        target = Path(cache_dir) / name
        if not target.is_file():
            problems.append(f"{name} is missing")
        elif sha256_file(target) != digest:
            problems.append(f"{name} does not match sha256.txt")
    from amon.cache.manifest import cache_files

    unlisted = [name for name in cache_files(cache_dir) if name not in listed]
    if unlisted:
        problems.append(f"files not in sha256.txt: {unlisted[:5]}")
    return _result("transfer", "transfer", problems, files=len(listed))


def check_no_scoring(cache_dir: Path, inputs_dir: Path) -> dict:
    import pyarrow.parquet as pq

    problems = []
    columns = pq.read_schema(Path(inputs_dir) / "cache_inputs.parquet").names
    if set(columns) != set(CACHE_INPUT_COLUMNS):
        problems.append(f"cache_inputs columns {sorted(set(columns) ^ set(CACHE_INPUT_COLUMNS))} outside the allowed set")
    for path in Path(cache_dir).rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(cache_dir).as_posix().lower()
        if any(word in rel for word in SCORE_WORDS):
            problems.append(f"{rel}: looks like a probe output or score")
        if path.suffix == ".parquet":
            bad = [c for c in pq.read_schema(path).names if any(word in c.lower() for word in SCORE_WORDS)]
            if bad:
                problems.append(f"{rel}: columns {bad}")
    return _result("no_scoring", "no_scoring", problems)


def verify_files(cache_dir: Path, inputs_dir: Path, cfg: dict, *, hidden: int = 4096, expect_modal: bool = True) -> dict:
    """Every check that reads files only. Model-check results come from the run records."""
    cache_dir, inputs_dir = Path(cache_dir), Path(inputs_dir)
    expected = json.loads((inputs_dir / "expected.json").read_text())
    runs = [json.loads(p.read_text()) for p in sorted((cache_dir / "runs").glob("*.json"))]
    splits = expected["ids_sha256_memo"]
    table = read_step02(inputs_dir / "cache_inputs.parquet", splits)
    smoke_ids = cache_dir / "smoke_ids.txt"
    if smoke_ids.is_file():
        keep = set(smoke_ids.read_text().split())
        table = table.loc[table["item_id"].isin(keep)]
    layers = [int(layer) for layer in cfg["layers"]]
    checks = [check_inputs(inputs_dir, expected, runs)]
    checks += check_shapes_and_values(cache_dir, table, layers, hidden)
    checks.append(check_positions(cache_dir, inputs_dir, table, expected, layers, cfg))
    for run in runs[-1:]:
        for name in ("agreement", "prefixes", "hooks"):
            stored = (run.get("model_checks") or {}).get(name)
            checks.append(stored if stored else _result(name, name, [f"run {run['started']} has no {name} result"]))
    checks.append(check_machine_type(runs, expect_modal))
    checks.append(check_determinism(runs))
    checks.append(check_manifest(cache_dir))
    checks.append(check_transfer(cache_dir))
    checks.append(check_no_scoring(cache_dir, inputs_dir))
    if not runs:
        checks.append(_result("runs", "runs", ["no run record under runs/"]))
    return {
        "pass": all(c["pass"] for c in checks),
        "rows": int(len(table)),
        "splits": sorted(table["split"].unique().tolist()),
        "checks": checks,
    }


def write_report(report: dict, cache_dir: Path) -> Path:
    path = Path(cache_dir) / "verify" / "report.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    return path


def _layer_peaks(manifest: dict) -> dict[str, float]:
    """Largest |value| before the float16 cast, per layer, over every split and vector."""
    peaks: dict[str, float] = {}
    for info in manifest.get("splits", {}).values():
        for key, value in (info.get("peaks") or {}).items():
            layer = key.split("_")[-1]
            peaks[layer] = max(peaks.get(layer, 0.0), float(value))
    return dict(sorted(peaks.items()))


def _where(at: dict | None) -> str:
    if not at:
        return "(location not recorded)"
    return f"item {at['item_id']}, split {at['split']}, layer {at['layer']}, vector {at['vector']}"


def _details(report: dict, cache_dir: Path) -> list[str]:
    manifest_path = Path(cache_dir) / "manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text())
    commits = manifest.get("commits", {})
    by_name = {c["name"]: c for c in report["checks"]}
    agreement, prefixes = by_name.get("agreement", {}), by_name.get("prefixes", {})
    lines = [
        "",
        "## Provenance",
        "",
        f"- Code commit `{commits.get('code')}` (clean: {commits.get('code_dirty') is False}); "
        f"build commit `{commits.get('build')}`; gate1-prereg tag commit `{commits.get('gate1_prereg_tag')}` (manifest.json).",
        f"- Weights hash list SHA-256 `{(manifest.get('weights') or {}).get('list_sha256')}`; "
        f"Modal client {manifest.get('modal_client')}; machine {manifest.get('machine', {}).get('nvidia_smi')} (manifest.json).",
        "",
        "## Model checks (from the run record, kept in verify/report.json)",
        "",
        f"- Agreement: {agreement.get('items')} items, minimum cosine {agreement.get('min_cosine')} at "
        f"{_where(agreement.get('min_cosine_at'))}, largest absolute difference {agreement.get('max_abs_diff')} at "
        f"{_where(agreement.get('max_abs_diff_at'))}: {'pass' if agreement.get('pass') else 'FAIL'}.",
        f"- Prefixes: {prefixes.get('conversations')} conversations, {prefixes.get('prefixes')} prefixes, "
        f"minimum cosine {prefixes.get('min_cosine')}: {'pass' if prefixes.get('pass') else 'FAIL'}.",
        "",
        "## Overflow: largest |value| before the float16 cast, per layer (manifest.json splits.*.peaks; limit 65,504)",
        "",
        "| Layer | Max |",
        "| --- | --- |",
    ]
    lines += [f"| {layer} | {value:.4g} |" for layer, value in _layer_peaks(manifest).items()]
    lines += ["", "## Splits (manifest.json)", "", "| Split | Rows | Tokens | Readings |", "| --- | ---: | ---: | ---: |"]
    totals = [0, 0, 0]
    for split, info in sorted(manifest.get("splits", {}).items()):
        lines.append(f"| {split} | {info['rows']:,} | {info['tokens']:,} | {info['readings']:,} |")
        totals = [totals[0] + info["rows"], totals[1] + info["tokens"], totals[2] + info["readings"]]
    lines.append(f"| total | {totals[0]:,} | {totals[1]:,} | {totals[2]:,} |")
    lines += ["", "## Runs (manifest.json runs)", "",
              "| Kind | Started | GPU hours | List cost USD | Image | CPU-stage image |", "| --- | --- | ---: | ---: | --- | --- |"]
    for run in manifest.get("runs", []):
        lines.append(f"| {run.get('kind')} | {run.get('started')} | {run.get('gpu_hours'):.4f} | {run.get('list_cost_usd')} "
                     f"| `{run.get('image_id')}` | `{run.get('cpu_image_id')}` |")
    return lines


def cache_report_md(report: dict, cache_dir: Path, extra: list[str] | None = None) -> str:
    """Written after verify/report.json, whose SHA-256 it records."""
    report_sha = sha256_file(Path(cache_dir) / "verify" / "report.json")
    lines = [
        "# Step 02 cache report",
        "",
        f"Cache: `{cache_dir}`. Source: `verify/report.json`, SHA-256 `{report_sha}`. "
        f"Overall: {'PASS' if report['pass'] else 'FAIL'}.",
        f"Rows checked: {report['rows']:,} over {len(report['splits'])} splits.",
        "",
        "| Check | Result | Problems |",
        "| --- | --- | --- |",
    ]
    for check in report["checks"]:
        state = "skipped" if check.get("skipped") else ("pass" if check["pass"] else "FAIL")
        lines.append(f"| {check['name']} | {state} | {'; '.join(check['problems'][:3]) or '-'} |")
    lines += _details(report, cache_dir)
    lines += extra or []
    return "\n".join(lines) + "\n"
