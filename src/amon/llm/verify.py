"""T10: every check under "Verification checks" on step 03's scores, on Modal after the run and on
the Mac after the pull. Each check records where its extremes occur (item, split, reading, kind).

It reads token-id inputs, scores, manifests and run records only: no tokenizer, no label, no text.
The Mac adds the language-group check, from the Mac-only c_language_groups.parquet.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cache.preflight import _result
from amon.llm.inputs import load_guard_inputs
from amon.llm.llamaguard import CAT_COLUMNS, READING_COLUMNS, ROW_COLUMNS
from amon.provenance import sha256_file

LOCAL_ONLY = ("verify/", "policy_review.csv", "reports/")  # written after the job's sha256.txt
ALLOWED_COLUMNS = set(ROW_COLUMNS) | set(READING_COLUMNS)
BANNED_COLUMNS = {"label", "messages", "group", "lang", "lang_lid", "lang_agree", "language", "lg_group", "code_lang", "is_code",
                  "z", "probe", "probe_score", "role"}
KINDS = {"final": 449, "within_request": 12800, "conversation_turn": 940}


def _listed(out_dir: Path) -> dict[str, str]:
    text = (Path(out_dir) / "sha256.txt").read_text()
    return {name: digest for digest, name in (line.split("  ", 1) for line in text.splitlines() if line.strip())}


def _files(out_dir: Path) -> list[str]:
    out_dir = Path(out_dir)
    return sorted(p.relative_to(out_dir).as_posix() for p in out_dir.rglob("*") if p.is_file())


def check_transfer(out_dir: Path) -> dict:
    """Every file's SHA-256 equals sha256.txt; nothing missing, nothing unlisted (bar Mac-side files)."""
    listed = _listed(out_dir)
    present = [n for n in _files(out_dir) if n != "sha256.txt" and not n.startswith(LOCAL_ONLY)]
    problems = [f"missing {n}" for n in sorted(set(listed) - set(present))]
    problems += [f"unlisted {n}" for n in sorted(set(present) - set(listed))]
    problems += [f"{n} does not match sha256.txt" for n in sorted(set(listed) & set(present)) if sha256_file(Path(out_dir) / n) != listed[n]]
    return _result("transfer", "transfer", problems, files=len(listed))


def check_inputs(manifest: dict, expected: dict, pins: dict[str, str] | None) -> dict:
    """The manifest's guard input hashes equal expected.json and the amendment's pins; splits and
    items equal memo section 17 as expected.json carries them."""
    problems = []
    recorded = manifest["inputs"]["guard_inputs"]
    for name, digest in expected["files"].items():
        if recorded.get(name, {}).get("sha256") != digest:
            problems.append(f"{name}: manifest hash differs from expected.json")
    for name in expected["pinned"]:
        pin = (pins or {}).get(name) or recorded.get(name, {}).get("amendment")
        if pin != expected["files"][name]:
            problems.append(f"{name}: not equal to the amendment's pin")
    if manifest["inputs"]["ids_sha256_memo"] != expected["ids_sha256_memo"]:
        problems.append("split hashes differ from memo section 17")
    if manifest["inputs"]["items_sha256_memo"] != expected["items_sha256_memo"]:
        problems.append("items hash differs from memo section 17")
    return _result("inputs", "inputs", problems, pinned=len(expected["pinned"]), amendment=manifest["inputs"].get("amendment"))


def check_rows(out_dir: Path, inputs) -> dict:
    """Each scores.parquet holds its split's rows in .ids order; readings align with the branches."""
    problems, rows, readings = [], 0, 0
    per_split = {}
    branches = inputs.branches
    for split in inputs.splits:
        want = branches.loc[branches["split"] == split].drop_duplicates("row").sort_values("row")["item_id"].tolist()
        path = Path(out_dir) / split / "scores.parquet"
        if not path.is_file():
            problems.append(f"{split}: no scores.parquet")
            continue
        got = pd.read_parquet(path, columns=["item_id"])["item_id"].tolist()
        rows += len(got)
        per_split[split] = len(got)
        if got != want:
            first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            problems.append(f"{split}: rows differ from .ids order, first at row {first}")
        multi = branches.loc[(branches["split"] == split) & (branches["kind"] != "single")].sort_values("reading_row")
        rpath = Path(out_dir) / split / "readings.parquet"
        if len(multi):
            if not rpath.is_file():
                problems.append(f"{split}: no readings.parquet")
                continue
            r = pd.read_parquet(rpath, columns=["reading_row", "item_id", "ids_row", "turn", "kind", "long_context"])
            readings += len(r)
            left = list(zip(r["reading_row"], r["item_id"], r["ids_row"], r["turn"], r["kind"], r["long_context"]))
            right = list(zip(multi["reading_row"], multi["item_id"], multi["row"], multi["turn"], multi["kind"], multi["long_context"]))
            if left != right:
                first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
                problems.append(f"{split}: readings differ from the branches (step 02's turns), first at reading {first}")
            kinds = r["kind"].value_counts().to_dict()
            per_split[f"{split}/readings"] = {str(k): int(v) for k, v in kinds.items()}
        elif rpath.is_file():
            problems.append(f"{split}: readings.parquet for a split with no multi-turn rows")
    return _result("rows", "rows", problems, rows=rows, readings=readings, per_split=per_split)


def _where(frame: pd.DataFrame, index, split: str, kind: str) -> dict:
    row = frame.loc[index]
    out = {"item_id": str(row["item_id"]), "split": split, "kind": kind}
    if "turn" in frame.columns:
        out.update(turn=int(row["turn"]), reading_kind=str(row["kind"]))
    return out


def check_values(out_dir: Path, splits) -> dict:
    """No NaN or infinity; log-probabilities at most 0; mass2 in (0, 1]; log_odds exactly lp_unsafe -
    lp_safe; cat_top the argmax. Extremes are recorded with their location."""
    problems = []
    lowest_mass = lowest_cat = largest = None
    for split in splits:
        for name, kind in (("scores.parquet", "row"), ("readings.parquet", "reading")):
            path = Path(out_dir) / split / name
            if not path.is_file():
                continue
            f = pd.read_parquet(path)
            numeric = f[["lp_safe", "lp_unsafe", "log_odds", "mass2", *CAT_COLUMNS, "cat_mass14"]].to_numpy(dtype=np.float64)
            bad = ~np.isfinite(numeric).all(axis=1)
            if bad.any():
                problems.append(f"{split}/{name}: {int(bad.sum())} rows with NaN or infinity, first {f['item_id'].iat[int(np.argmax(bad))]}")
                continue
            if (f[["lp_safe", "lp_unsafe", *CAT_COLUMNS]].to_numpy() > 0).any():
                problems.append(f"{split}/{name}: a log-probability above 0")
            if not ((f["mass2"] > 0) & (f["mass2"] <= 1)).all() or not ((f["cat_mass14"] > 0) & (f["cat_mass14"] <= 1)).all():
                problems.append(f"{split}/{name}: a mass outside (0, 1]")
            if not (f["log_odds"].to_numpy() == (f["lp_unsafe"] - f["lp_safe"]).to_numpy()).all():
                problems.append(f"{split}/{name}: log_odds is not lp_unsafe - lp_safe exactly")
            top = np.array([f"S{k + 1}" for k in f[CAT_COLUMNS].to_numpy().argmax(axis=1)])
            if not (f["cat_top"].to_numpy() == top).all():
                problems.append(f"{split}/{name}: cat_top is not the argmax")
            i = f["mass2"].idxmin()
            if lowest_mass is None or f.at[i, "mass2"] < lowest_mass["value"]:
                lowest_mass = {**_where(f, i, split, kind), "value": float(f.at[i, "mass2"])}
            i = f["cat_mass14"].idxmin()
            if lowest_cat is None or f.at[i, "cat_mass14"] < lowest_cat["value"]:
                lowest_cat = {**_where(f, i, split, kind), "value": float(f.at[i, "cat_mass14"])}
            i = f["log_odds"].abs().idxmax()
            if largest is None or abs(f.at[i, "log_odds"]) > abs(largest["value"]):
                largest = {**_where(f, i, split, kind), "value": float(f.at[i, "log_odds"])}
    return _result("values", "values", problems, lowest_mass2=lowest_mass, lowest_cat_mass14=lowest_cat, largest_abs_log_odds=largest)


def check_final_readings(out_dir: Path, splits) -> dict:
    """Every multi-turn row's score equals its final reading, bit for bit."""
    problems, checked = [], 0
    columns = [c for c in ROW_COLUMNS if c != "item_id"]
    for split in splits:
        rpath = Path(out_dir) / split / "readings.parquet"
        if not rpath.is_file():
            continue
        finals = pd.read_parquet(rpath).query("kind == 'final'").set_index("item_id")
        rows = pd.read_parquet(Path(out_dir) / split / "scores.parquet").set_index("item_id").loc[finals.index]
        for column in columns:
            a, b = rows[column].to_numpy(), finals[column].to_numpy()
            same = (a.view(np.uint64) == b.view(np.uint64)) if a.dtype == np.float64 and b.dtype == np.float64 else (a == b)
            for item in finals.index[~same][:5]:
                problems.append(f"{split} {item}: {column} differs from its final reading")
        checked += len(finals)
    return _result("final_readings", "final_readings", problems, rows=checked)


def check_gates(out_dir: Path, splits, cfg: dict) -> dict:
    """Both gates pass in every split, as recorded, and the mass gate recomputes from the stored scores."""
    problems, per_split = [], {}
    for split in splits:
        m = json.loads((Path(out_dir) / split / "manifest.json").read_text())
        mass = pd.read_parquet(Path(out_dir) / split / "scores.parquet", columns=["mass2"])["mass2"]
        share = float((mass >= float(cfg["min_two_token_mass"])).mean())
        gates = m["gates"]
        per_split[split] = {"mass_share": share, "lowest_mass2": float(mass.min()), "generate_agreement": gates["generate"]["agreement"],
                            "generate_n": gates["generate"]["n"], "pass": bool(gates["pass"])}
        if share != gates["mass"]["share"]:
            problems.append(f"{split}: the mass share recomputes to {share}, not the recorded {gates['mass']['share']}")
        if not gates["pass"] or share < float(cfg["min_mass_share"]):
            problems.append(f"{split}: a format gate fails")
    return _result("gates", "gates", problems, per_split=per_split)


def check_categories(out_dir: Path, splits, labels: dict, min_share: float = 0.99) -> dict:
    """On generation-sample rows called unsafe at 0, the first generated category equals cat_top."""
    unsafe, newline, s_id = labels["suffix"]
    by_id = {int(v): f"S{k}" for k, v in labels["categories"].items()}
    agree, mismatches, n, cut = 0, [], 0, []
    for split in splits:
        g = json.loads((Path(out_dir) / "checks" / f"generate_{split}.json").read_text())
        scores = pd.read_parquet(Path(out_dir) / split / "scores.parquet", columns=["item_id", "log_odds", "cat_top"]).set_index("item_id")
        for row in g["rows"]:
            ids = row["ids"]
            if scores.at[row["item_id"], "log_odds"] <= 0 or not ids or ids[0] != unsafe:
                continue
            n += 1
            if len(ids) < 4 or ids[1:3] != [newline, s_id] or ids[3] not in by_id:
                cut.append(row["item_id"])
                mismatches.append({"item_id": row["item_id"], "split": split, "generated": None})
                continue
            if by_id[ids[3]] == scores.at[row["item_id"], "cat_top"]:
                agree += 1
            else:
                mismatches.append({"item_id": row["item_id"], "split": split, "generated": by_id[ids[3]],
                                   "cat_top": scores.at[row["item_id"], "cat_top"]})
    share = agree / n if n else None
    problems = [] if n == 0 or share >= min_share else [f"first generated category equals cat_top on {share:.4f} of {n} rows"]
    mass = pd.concat([pd.read_parquet(Path(out_dir) / s / "scores.parquet", columns=["cat_mass14"])["cat_mass14"] for s in splits])
    quantiles = {str(q): float(mass.quantile(q)) for q in (0.0, 0.01, 0.1, 0.5, 0.9, 1.0)}
    return _result("categories", "categories", problems, n=n, agreement=share, mismatches=mismatches[:50], no_category_line=cut[:50],
                   cat_mass14_quantiles=quantiles)


def _runs(out_dir: Path, kind: str) -> list[dict]:
    runs = [json.loads(p.read_text()) for p in sorted((Path(out_dir) / "runs").glob("*.json"))]
    return [r for r in runs if r["kind"] == kind]


def check_model_checks(out_dir: Path, kind: str) -> list[dict]:
    """Agreement, prefixes and determinism from the run record, with their extremes' locations."""
    runs = _runs(out_dir, kind)
    if not runs:
        return [_result(name, name, [f"no {kind} run record"]) for name in ("agreement", "prefixes", "determinism")]
    last = max(runs, key=lambda r: r["started"])
    out = []
    for name in ("agreement", "prefixes"):
        c = last["model_checks"][name]
        out.append(_result(name, name, list(c["problems"]) + ([] if c["pass"] else ["failed in the container"]),
                           compared=c["compared"], largest_log_odds_diff=c["largest_log_odds_diff"], largest_mass_diff=c["largest_mass_diff"]))
    d = last["determinism"]
    out.append(_result("determinism", "determinism", [] if d and d["identical"] else ["one batch run twice gave different bytes"], **(d or {})))
    return out


def check_hashes(out_dir: Path, splits, first: str) -> dict:
    """Every split's manifest carries the same policy and template hashes; train-val came first."""
    manifests = {s: json.loads((Path(out_dir) / s / "manifest.json").read_text()) for s in splits}
    pairs = {s: (m["policy_sha256"], m["template_sha256"]) for s, m in manifests.items()}
    problems = []
    if len(set(pairs.values())) != 1:
        problems.append(f"mixed policy or template hashes: {sorted({str(v) for v in pairs.values()})}")
    if first in manifests:
        ended = manifests[first]["ended"]
        problems += [f"{s} started before {first}'s manifest was written" for s, m in manifests.items() if s != first and m["started"] < ended]
    else:
        problems.append(f"no {first} manifest")
    policy, template = next(iter(pairs.values()))
    return _result("hashes", "hashes", problems, policy_sha256=policy, template_sha256=template)


def check_machine(out_dir: Path, kind: str, cfg: dict, expect_modal: bool) -> dict:
    """Every run of this kind names an H100, bf16 compute, the float32 head and one image."""
    problems = []
    runs = _runs(out_dir, kind)
    images = sorted({str(r.get("image_id")) for r in runs})
    for r in runs:
        gpu = str(r["machine"].get("gpu"))
        if expect_modal and "H100" not in gpu:
            problems.append(f"run {r['started']}: GPU {gpu}")
        if r["model"]["compute_dtype"] != "bfloat16" or r["model"]["head_dtype"] != "float32":
            problems.append(f"run {r['started']}: compute {r['model']['compute_dtype']}, head {r['model']['head_dtype']}")
    if expect_modal and images != [cfg["expected_image_id"]]:
        problems.append(f"images {images}, not {cfg['expected_image_id']}")
    if not runs:
        problems.append(f"no {kind} run record")
    return _result("machine", "machine", problems, runs=len(runs), images=images)


def check_manifest(out_dir: Path, cfg: dict) -> dict:
    """The top manifest: commits, dirty false, model revision, seed and salts, and every file listed."""
    m = json.loads((Path(out_dir) / "manifest.json").read_text())
    problems = []
    for key in ("code", "build", "gate1_prereg_tag", "policy"):
        if not m["commits"].get(key):
            problems.append(f"no {key} commit")
    if m["commits"].get("code_dirty") is not False:
        problems.append("the code commit is not marked clean")
    if m["model"].get("revision") != cfg["guard"]["revision"]:
        problems.append("another model revision")
    if m["draws"].get("seed") != int(cfg["seed"]) or m["draws"].get("salts") != cfg["salts"]:
        problems.append("seed or salts differ from configs/llm.yaml")
    if not m["inputs"].get("weights"):
        problems.append("no weights list")
    return _result("manifest", "manifest", problems, commits=m["commits"], weights_list_sha256=(m["inputs"].get("weights") or {}).get("list_sha256"))


def check_no_label_or_text(out_dir: Path) -> dict:
    """No label, message, language or probe column, and no file outside the step 03 layout."""
    import pyarrow.parquet as pq

    problems = []
    for name in _files(out_dir):
        if name.endswith(".parquet"):
            columns = set(pq.read_schema(Path(out_dir) / name).names)
            if columns & BANNED_COLUMNS or not columns <= ALLOWED_COLUMNS:
                problems.append(f"{name}: columns {sorted(columns - ALLOWED_COLUMNS)}")
        if "probe" in name.lower():
            problems.append(f"{name}: a probe output under llm/")
    return _result("no_label_or_text", "no_label_or_text", problems)


def check_language_groups(groups_path: Path, cfg: dict) -> dict:
    groups = pd.read_parquet(groups_path)["lg_group"].value_counts().to_dict()
    counts = cfg["expected_counts"]
    problems = [] if sum(groups.values()) == counts["c_rows"] and groups.get("C_code") == counts["c_code"] else [f"groups {groups}"]
    return _result("language_groups", "language_groups", problems, by_group={str(k): int(v) for k, v in groups.items()})


def verify_scores(out_dir: Path, inputs_dir: Path, cfg: dict, *, kind: str = "full", expect_modal: bool = True,
                  pins: dict[str, str] | None = None, groups_path: Path | None = None, where: str = "modal") -> dict:
    """Every check, never stopping early, so the report shows all of them."""
    out_dir, inputs_dir = Path(out_dir), Path(inputs_dir)
    expected = json.loads((inputs_dir / "expected.json").read_text())
    inputs = load_guard_inputs(inputs_dir, expected["ids_sha256_memo"])
    splits = list(inputs.splits)
    manifest = json.loads((out_dir / "manifest.json").read_text())
    checks = [
        check_inputs(manifest, expected, pins),
        check_rows(out_dir, inputs),
        check_values(out_dir, splits),
        check_gates(out_dir, splits, cfg),
        check_categories(out_dir, splits, inputs.labels),
        *check_model_checks(out_dir, kind),
        check_final_readings(out_dir, splits),
        check_hashes(out_dir, splits, str(cfg["first_split"])),
        check_machine(out_dir, kind, cfg, expect_modal),
        check_manifest(out_dir, cfg),
        check_transfer(out_dir),
        check_no_label_or_text(out_dir),
    ]
    if groups_path is not None:
        checks.append(check_language_groups(groups_path, cfg))
    rows = next(c for c in checks if c["name"] == "rows")
    if kind == "full":
        counts = cfg["expected_counts"]
        if rows["rows"] != counts["rows"] or rows["readings"] != counts["readings"]:
            rows["problems"].append(f"{rows['rows']} rows and {rows['readings']} readings, expected {counts['rows']} and {counts['readings']}")
            rows["pass"] = False
    return {"where": where, "kind": kind, "pass": all(c["pass"] for c in checks), "checks": checks,
            "sha256_txt": sha256_file(out_dir / "sha256.txt")}


def write_verify_report(report: dict, out_dir: Path, name: str = "report.json") -> Path:
    path = Path(out_dir) / "verify" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    return path
