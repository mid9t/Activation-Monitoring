"""Step 06 verify (design: Verification checks, T10). The store is accepted only when all sixteen checks pass.

Verify reads the files as written, in the scratch store, and recounts with code that shares nothing with the stage's
counting: pandas on the item tables, with the calls made again from z, log_odds and the thresholds. A failed check
is reported by name, with its values in verify/report.json inside the store, never printed. Nothing is repaired.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amon.provenance import sha256_file

CHECKS = ("inputs", "amendments", "rehearsal", "pool", "sets", "recount", "a_against_b", "five_against_ten", "parts_add_up",
          "intervals", "deff_and_gain", "side_results", "determinism", "guard", "outputs", "seal_and_manifest")
SHIFTS = ("A", "B", "C")
TUNE_FILES = ("tune_side.json", "pipeline.json", "generator_shift.json")
BARRED = ("reports/step05/removed_items.json", "reports/step05/layers")
# Check 15's count of ids skipped as their own row's item_id, by kind, under names the store may hold (the column
# names themselves are barred keys).
SKIP_KEYS = {"user_id": "c_users", "group_id": "tune_wildchat_groups"}


def _check(number: int, problems: list[str], **detail) -> dict:
    return {"check": number, "name": CHECKS[number - 1], "pass": not problems, "problems": problems[:50], **detail}


def _json(root: Path, name: str) -> dict:
    return json.loads((Path(root) / name).read_text())


def _items(root: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(Path(root) / "items" / f"items_{name}.parquet")


# --- the second implementation (check 6) ---------------------------------------------------------------------------


def recount_table(items: pd.DataFrame, thresholds: dict) -> dict:
    """Both classifiers' errors, and D, F, U, I and R at both budgets, from an item table alone. The calls are made
    again from z and log_odds; the stored calls and outcomes must agree with them."""
    z, lo, y = items["z"].astype(float), items["log_odds"].astype(float), items["label"].astype(int)
    probe = (z > thresholds["t_star"]).astype(int)
    llm = (lo > thresholds["tau_llm"]).astype(int)
    out = {"n": int(len(items)), "probe_errors": int((probe != y).sum()), "llm_errors": int((llm != y).sum()),
           "stored_calls_agree": bool((items["probe_pred"].astype(int) == probe).all() and (items["llm_pred"].astype(int) == llm).all())}
    for budget, (t0, t1) in ((5, ("t0", "t1")), (10, ("t0_10", "t1_10"))):
        inside = (z > thresholds[t0]) & (z < thresholds[t1])
        cascade = pd.Series(np.where(z >= thresholds[t1], 1, np.where(z <= thresholds[t0], 0, llm)), index=items.index)
        wrong = cascade != y
        frame = pd.DataFrame({"inside": inside, "wrong": wrong, "llm_right": llm == y})
        kinds = frame.groupby(["inside", "wrong", "llm_right"]).size()

        def get(i, w, r):
            return int(kinds.get((i, w, r), 0))

        f = get(False, True, True)
        u = get(False, True, False)
        i_ = get(True, True, True) + get(True, True, False)
        outcome = np.where(~inside & wrong & (llm == y), "F", np.where(~inside & wrong, "U", np.where(inside & wrong, "I", "right")))
        region = np.where(z <= thresholds[t0], "below", np.where(z >= thresholds[t1], "above", "band"))
        out[str(budget)] = {"D": int(inside.sum()), "F": f, "U": u, "I": i_, "R": f + u + i_,
                            "probe_errors_inside_band": int((inside & (probe != y)).sum()),
                            "stored_outcomes_agree": bool((items[f"outcome_{budget}"].astype(str).to_numpy() == outcome).all()
                                                          and (items[f"region_{budget}"].astype(str).to_numpy() == region).all())}
    return out


def recount(root: Path, thresholds: dict) -> dict:
    return {name: recount_table(_items(root, name), thresholds) for name in (*SHIFTS, "A2_multiturn")}


# --- the checks --------------------------------------------------------------------------------------------------


def check_inputs(run: dict, paths, tcfg: dict, cfg: dict) -> dict:
    problems = []
    if run.get("preflight_pass") is not True:
        problems.append("the preflight did not pass")
    for name, root, pin in (("probe store", paths.probe_store, tcfg["probe_store"]["sha256_txt"]),
                            ("Llama Guard store", paths.guard_store, tcfg["guard_store"]["sha256_txt"])):
        if sha256_file(Path(root) / "sha256.txt") != pin:
            problems.append(f"the {name}'s sha256.txt no longer matches its pin")
    if sha256_file(paths.language_file) != cfg["language_groups"]["sha256"]:
        problems.append("c_language_groups.parquet no longer matches its pin")
    return _check(1, problems)


def check_amendments(repo: Path, run: dict, cfg: dict, gate: dict) -> dict:
    from amon.cache.config import MEMO_PATH, tagged_file
    from amon.cache.preflight import _git
    from amon.cascade.counts_config import counts_config_problems
    from amon.cascade.counts_pool import pool_amendment
    from amon.cascade.counts_store import rules_amendment
    from amon.cascade.store import second_amendment

    problems = []
    found = {"pool": pool_amendment(repo), "thresholds": second_amendment(repo), "rules": rules_amendment(repo)}
    for name, entry in found.items():
        if entry is None:
            problems.append(f"the {name} amendment is not committed at HEAD")
        elif _git(["merge-base", "--is-ancestor", entry["commit"], run["commit"]], repo).returncode != 0:
            problems.append(f"the {name} amendment was not committed before the run's commit")
    pool_text = found["pool"]["text"] if found["pool"] else None
    problems += counts_config_problems(cfg, gate, tagged_file(MEMO_PATH, repo), pool_text)
    if found["rules"] and cfg["language_groups"]["sha256"] not in found["rules"]["text"]:
        problems.append("the rules amendment does not record the language-group file's SHA-256")
    return _check(2, problems, commits={k: (v["commit"] if v else None) for k, v in found.items()})


def check_rehearsal(root: Path, run: dict, cfg: dict, paths, repo: Path) -> dict:
    from amon.cascade.counts_preflight import code_changes_since

    problems = []
    block = cfg["rehearsal"]
    report = paths.reports_dir / "rehearsal.json"
    if str(block.get("sha256")) in ("TBD", "None") or str(block.get("commit")) in ("TBD", "None"):
        problems.append("the rehearsal block is TBD")
    elif not report.is_file() or sha256_file(report) != block["sha256"]:
        problems.append("rehearsal.json does not hash to the approved SHA-256")
    else:
        problems += code_changes_since(repo, str(block["commit"]), run["commit"])
        for name in TUNE_FILES:
            mine, theirs = Path(root) / name, paths.rehearsal_dir / name
            if not theirs.is_file() or not mine.is_file() or theirs.read_bytes() != mine.read_bytes():
                problems.append(f"{name} differs from the rehearsal's")
    return _check(3, problems)


def check_pool(root: Path, run: dict, cfg: dict) -> dict:
    pool, problems = cfg["pool"], []
    a = _items(root, "A")
    roles = a["role"].value_counts().to_dict()
    if roles.get("heldout_A1") != pool["a1_in"] or roles.get("heldout_A2") != pool["a2_in"] or len(a) != pool["a"]:
        problems.append(f"A holds {roles}, the pins {pool['a1_in']} and {pool['a2_in']}")
    if not a["in_gate_pool"].astype(bool).all():
        problems.append("a row of A is out of the pool")
    multi = _items(root, "A2_multiturn")
    if len(multi) != pool["a2_out"] or multi["in_gate_pool"].astype(bool).any() or set(multi["item_id"]) & set(a["item_id"]):
        problems.append("the multi-turn slice is not the 449 rows out of the pool")
    counts = run.get("pool") or {}
    if counts.get("heldout_A2_out") != pool["a2_out"] or counts.get("heldout_A2_multiturn") != pool["a2_out"]:
        problems.append("the rows out of the pool are not exactly the multi-turn rows")
    for name in ("B", "C"):
        if _items(root, name)["in_gate_pool"].astype(bool).any() or counts.get(f"heldout_{name}_true", 0) != 0:
            problems.append(f"in_gate_pool is true on a row of {name}")
    return _check(4, problems)


def check_sets(root: Path, cfg: dict) -> dict:
    problems = []
    for name in SHIFTS:
        items, spec = _items(root, name), cfg["sets"][name]
        if len(items) != int(spec["rows"]):
            problems.append(f"{name} holds {len(items)} rows, expected {spec['rows']}")
        if set(items["label"].astype(int)) != {int(spec["label"])} or set(items["group"]) != {spec["group"]}:
            problems.append(f"{name} is not one label and one error group")
    c = _items(root, "C")
    if c["lg_group"].value_counts().to_dict() != {k: int(v) for k, v in cfg["language_groups"]["rows"].items()}:
        problems.append("C's language groups differ from the step 03 amendment")
    a1 = _items(root, "A").query("role == 'heldout_A1'")
    pool = cfg["pool"]
    if (a1["template_id"].nunique() != pool["a1_templates"] or a1["request_id"].nunique() != pool["a1_requests"]
            or set(a1.groupby("template_id").size()) != {pool["a1_rows_per_template"]}
            or set(a1.groupby("request_id").size()) != {pool["a1_rows_per_request"]}):
        problems.append("A1 is not 100 templates x 200 requests")
    return _check(5, problems)


def check_recount(root: Path, thresholds: dict) -> tuple[dict, dict]:
    problems, counted = [], recount(root, thresholds)
    files = {"A": "counts_A.json", "B": "counts_B.json", "C": "counts_C.json", "A2_multiturn": "multiturn_A2.json"}
    for name, file in files.items():
        payload, mine = _json(root, file), counted[name]
        whole = payload["condition_a"]["whole_numbers"]
        if (whole["probe"], whole["llm"]) != (mine["probe_errors"], mine["llm_errors"]) or payload["n"] != mine["n"]:
            problems.append(f"{name}: the classifiers' errors differ")
        if not mine["stored_calls_agree"]:
            problems.append(f"{name}: the stored calls differ from the thresholds")
        for budget in ("5", "10"):
            stored = payload["budgets"][budget]
            if any(stored[key] != mine[budget][key] for key in ("D", "F", "U", "I", "R", "probe_errors_inside_band")):
                problems.append(f"{name}: the counts at {budget}% differ")
            if not mine[budget]["stored_outcomes_agree"]:
                problems.append(f"{name}: the stored outcomes at {budget}% differ")
    return _check(6, problems), counted


def check_a_against_b(root: Path) -> dict:
    problems = []
    for name in SHIFTS:
        payload = _json(root, f"counts_{name}.json")
        probe = payload["condition_a"]["whole_numbers"]["probe"]
        for budget in ("5", "10"):
            row = payload["budgets"][budget]
            if probe != row["F"] + row["U"] + row["probe_errors_inside_band"]:
                problems.append(f"{name} at {budget}%: the probe's errors are not F + U plus its errors inside the band")
    return _check(7, problems)


def check_five_against_ten(root: Path) -> dict:
    problems = []
    for name in SHIFTS:
        five, ten = (_json(root, f"counts_{name}.json")["budgets"][b] for b in ("5", "10"))
        if name in ("B", "C") and (five["F"], five["U"]) != (ten["F"], ten["U"]):
            problems.append(f"{name}: F or U differs between 5% and 10%")
        if name == "A" and (ten["F"] > five["F"] or ten["U"] > five["U"]):
            problems.append("A: F or U grows at 10%")
        if ten["D"] < five["D"] or ten["I"] < five["I"]:
            problems.append(f"{name}: D or I shrinks at 10%")
    return _check(8, problems)


def check_parts(root: Path, thresholds: dict, cfg: dict) -> dict:
    problems = []
    keys = ("D", "F", "U", "I", "R")
    a, parts = _json(root, "counts_A.json"), _json(root, "counts_A_parts.json")
    for budget in ("5", "10"):
        if any(a["budgets"][budget][k] != parts["A1"]["budgets"][budget][k] + parts["A2_pool"]["budgets"][budget][k] for k in keys):
            problems.append(f"A1 and A2's pool rows do not give A at {budget}%")
    c, groups = _json(root, "counts_C.json"), _json(root, "counts_C_groups.json")["groups"]
    for budget in ("5", "10"):
        if any(c["budgets"][budget][k] != sum(g["budgets"][budget][k] for g in groups.values()) for k in keys):
            problems.append(f"the three groups do not give C at {budget}%")
    if c["n"] != sum(g["n"] for g in groups.values()):
        problems.append("the three groups' rows do not give C")
    tables = {"strata_A1.csv": ("A", "heldout_A1"), "strata_B.csv": ("B", None), "strata_C.csv": ("C", None)}
    for file, (name, role) in tables.items():
        table = pd.read_csv(Path(root) / "categories" / file)
        items = _items(root, name)
        if role:
            items = items.loc[items["role"] == role]
        if int(table["n"].sum()) != len(items) or any(int(table[k].sum()) != int((items["outcome_5"] == k).sum()) for k in ("F", "U", "I")):
            problems.append(f"{file} does not add up to its set")
    a2 = pd.read_csv(Path(root) / "categories" / "strata_A2_all.csv")
    if int(a2["n"].sum()) != int(cfg["pool"]["a2_all"]):
        problems.append("strata_A2_all.csv does not add up to every A2 row")
    for file, rows in (("weight50_C.csv", _items(root, "C")),):
        table = pd.read_csv(Path(root) / "categories" / file)
        kept = rows.loc[(rows["cat_mass14"] >= float(cfg["category_mass_min"])) & (rows["llm_pred"] == 1) & (rows["label"] == 0)]
        if int(table["n_errors"].sum()) != len(kept) or (len(kept) and abs(float(table["share"].sum()) - 1.0) > 1e-12):
            problems.append(f"{file} does not give Llama Guard's false alarms on its rows")
    return _check(9, problems)


def _boot_sets(root: Path) -> dict:
    """Every payload with resamples: name -> payload."""
    out = {name: _json(root, f"counts_{name}.json") for name in SHIFTS}
    parts = _json(root, "counts_A_parts.json")
    out.update(A1=parts["A1"], A2_pool=parts["A2_pool"], A_all=_json(root, "sensitivity_A_all.json"),
               A2_multiturn=_json(root, "multiturn_A2.json"),
               tune_adversarial=_json(root, "tune_side.json")["condition_a_tune_adversarial"])
    out.update({f"C_{k}": v for k, v in _json(root, "counts_C_groups.json")["groups"].items()})
    return out


def check_intervals(root: Path, cfg: dict) -> dict:
    problems = []
    B, seed = int(cfg["bootstrap"]["B"]), int(cfg["bootstrap"]["seed"])
    for name, payload in _boot_sets(root).items():
        names = payload["boot_columns"]
        for scheme, file in payload["boot"].items():
            totals = np.load(Path(root) / file)
            if totals.shape != (B, len(names)) or payload["resamples"][scheme]["seed"] != seed or payload["resamples"][scheme]["B"] != B:
                problems.append(f"{name} {scheme}: not {B} resamples from seed {seed}")
            if name == "A" and not (totals[:, names.index("n")] == int(cfg["sets"]["A"]["rows"])).all():
                problems.append(f"A {scheme}: a resample does not hold every row of A")
        if any(value != value for value in (payload["condition_a"]["probe_error"], payload["condition_a"]["llm_error"])):
            problems.append(f"{name}: a point estimate is not a number")
    for name in SHIFTS:
        payload, items = _json(root, f"counts_{name}.json"), _items(root, name)
        n = len(items)
        if payload["condition_a"]["probe_error"] != int((items["probe_pred"] != items["label"]).sum()) / n:
            problems.append(f"{name}: the probe's error is not the full sample's")
        if payload["budgets"]["5"]["deferral_items"] != int((items["region_5"] == "band").sum()) / n:
            problems.append(f"{name}: the deferral is not the full sample's")
    return _check(10, problems)


def check_deff_and_gain(root: Path, cfg: dict) -> dict:
    from amon.cascade.counts_compute import deff, gain

    problems = []
    a = _json(root, "counts_A.json")
    names = a["boot_columns"]
    share = {s: np.load(Path(root) / a["boot"][s])[:, names.index("F5")] / np.load(Path(root) / a["boot"][s])[:, names.index("n")]
             for s in ("templates", "items")}
    d = deff(share["templates"], share["items"])
    if d["deff"] != a["deff"] or d["below_one"] != a["deff_below_one"]:
        problems.append("A: DEFF or its flag does not recompute")
    for name in SHIFTS:
        payload = _json(root, f"counts_{name}.json")
        row = payload["budgets"]["5"]
        g = gain(row["D"], row["F"], payload["deff"], float(cfg["sets"][name]["weight"]), payload["n"], float(cfg["gain"]["factor"]))
        if (g["m"], g["gain"], g["delta"]) != (payload["m"], payload["gain"], payload["delta"]):
            problems.append(f"{name}: m, the gain or delta does not recompute")
        if name != "A" and payload["deff"] != 1.0:
            problems.append(f"{name}: DEFF is not 1")
    return _check(11, problems, below_one=bool(a["deff_below_one"]))


def check_side_results(root: Path) -> dict:
    problems = []
    labels = {"counts_A_parts.json": "part of A, not a decision", "sensitivity_A_all.json": "sensitivity, not a decision",
              "multiturn_A2.json": "slice, not a decision", "counts_C_groups.json": "descriptive"}
    for file, label in labels.items():
        if _json(root, file).get("label") != label:
            problems.append(f"{file} does not carry its label")
    parts = _json(root, "counts_A_parts.json")
    if parts["A1"]["label"] != labels["counts_A_parts.json"] or parts["A2_pool"]["label"] != labels["counts_A_parts.json"]:
        problems.append("a part of A does not carry its label")
    condition = _json(root, "condition_a.json")
    if set(condition["sets"]) != {"tune_adversarial", "A", "B", "C"}:
        problems.append("condition_a.json holds a set other than the four")
    for a_set in ("A", "B", "C"):
        if _json(root, f"counts_{a_set}.json").get("label") != "decides":
            problems.append(f"counts_{a_set}.json is not labelled as deciding")
    return _check(12, problems)


def check_determinism(root: Path) -> dict:
    path = Path(root) / "checks" / "determinism.json"
    if not path.is_file():
        return _check(13, ["checks/determinism.json is missing"])
    record = json.loads(path.read_text())
    problems = [] if record.get("equal") is True and record.get("files") else ["the second process wrote different files"]
    if record.get("pids") and len(set(record["pids"])) != 2:
        problems.append("the second process was not a second process")
    return _check(13, problems)


def check_guard(reads: list[dict], code_files: list[Path] | None = None) -> dict:
    from amon.guard import PURPOSE_COLUMNS, PURPOSE_SPLITS, _split_columns

    problems = []
    for read in reads:
        if read["purpose"] != "step06_counts":
            problems.append(f"a read of {read['split']} named {read['purpose']}")
            continue
        allowed = PURPOSE_COLUMNS["step06_counts"] | _split_columns("step06_counts", read["split"])
        if read["split"] not in PURPOSE_SPLITS["step06_counts"] or set(read["columns"]) - allowed:
            problems.append(f"a read of {read['split']} named columns outside its list")
    for path in code_files or []:
        if Path(path).name == "counts_verify.py":      # it names the barred paths in order to look for them
            continue
        text = Path(path).read_text()
        if any(barred in text for barred in BARRED) or "removed_items" in text:
            problems.append(f"{Path(path).name} names a barred step 05 report")
    return _check(14, problems)


def check_outputs(root: Path, store_cfg: dict, files: list[Path], marks: dict, paths, repo: Path, configs: dict,
                  skipped: dict | None = None) -> dict:
    """The fixed list, nothing under processed/ or raw/, the configs unchanged, and the leak scan (Ryu's A3): every
    output, log and error message searched as bytes, and every parquet file's decoded values and metadata, for the
    real held-out C user_id values and tune WildChat group_id values. `marks` is held in memory only; a hit reports
    the file and the kind, never the value. `skipped` counts, by kind, the rows whose id is their own item_id and
    was not scanned for; it goes to verify/report.json only."""
    from amon.cache.config import forbidden_output
    from amon.cascade.counts_store import listed_problems, scan_for_values

    problems = list(listed_problems(root, store_cfg))
    prereg = (Path(repo) / "prereg").resolve()
    for path in files:
        hit = forbidden_output(Path(path), paths.data_root, repo)
        if hit or Path(path).resolve().is_relative_to(prereg):
            problems.append(f"{Path(path).name} is written under {hit or 'prereg'}")
    for name, (start, end) in configs.items():
        if start != end:
            problems.append(f"{name} changed during the run")
    values = {kind: [value for value in found if value] for kind, found in marks.items()}
    if not all(values.get(kind) for kind in ("user_id", "group_id")):
        problems.append("the scan was given no user_id or group_id values")
    hits = scan_for_values(files, values)
    problems += [f"{Path(hit['file']).name} holds a {hit['kind']} ({hit['how']})" for hit in hits]
    return _check(15, problems, scanned_files=len(files), scan_pass=not hits,
                  self_item_id_skipped={SKIP_KEYS[kind]: int(n) for kind, n in (skipped or {}).items()})


def check_seal_and_manifest(root: Path, stop_r: dict | None, logs: list[str], allowed_log) -> dict:
    from amon.cascade.counts_store import SealError, sealed_payload

    problems = []
    if stop_r is not None:
        try:
            sealed_payload("stop_r", stop_r)
        except SealError as error:
            problems.append(str(error))
    bad = [line for line in logs if not allowed_log(line)]
    if bad:
        problems.append(f"{len(bad)} log lines are not on the allowlist")
    manifest_path = Path(root) / "manifest.json"
    if not manifest_path.is_file():
        problems.append("manifest.json is missing")
    else:
        manifest = json.loads(manifest_path.read_text())
        commits = manifest.get("commits", {})
        if commits.get("code_dirty") is not False:
            problems.append("the manifest does not say dirty: false")
        for key in ("code", "build", "gate1_prereg_tag", "pool_amendment", "thresholds_amendment", "rules_amendment"):
            if not commits.get(key):
                problems.append(f"the manifest has no {key} commit")
        inputs = manifest.get("inputs", {})
        for key in ("ids", "items_parquet", "thresholds", "probe_store", "guard_store", "language_groups", "configs", "files"):
            if key not in inputs:
                problems.append(f"the manifest has no {key} hashes")
        if not manifest.get("method", {}).get("rehearsal_sha256"):
            problems.append("the manifest does not name the approved rehearsal")
    return _check(16, problems)


# --- all sixteen -------------------------------------------------------------------------------------------


def run_verify(*, root: Path, run: dict, paths, cfg: dict, tcfg: dict, gate: dict, thresholds: dict, repo: Path, reads: list[dict],
               code_files: list[Path], files: list[Path], marks: dict, configs: dict, stop_r: dict | None, logs: list[str],
               allowed_log, skipped: dict | None = None) -> dict:
    """Every check, in order, on the store as written in `root`. Writes checks/recount.json and verify/report.json
    there, values included; returns each check's name and pass or fail only. Nothing is repaired."""
    from amon.cascade.counts_store import StoreWriter

    results = []

    def guarded(number: int, call):
        try:
            return call()
        except Exception as error:             # a check that cannot run fails; the error names no value
            return _check(number, [f"{CHECKS[number - 1]} could not run: {type(error).__name__}"])

    results.append(guarded(1, lambda: check_inputs(run, paths, tcfg, cfg)))
    results.append(guarded(2, lambda: check_amendments(repo, run, cfg, gate)))
    results.append(guarded(3, lambda: check_rehearsal(root, run, cfg, paths, repo)))
    results.append(guarded(4, lambda: check_pool(root, run, cfg)))
    results.append(guarded(5, lambda: check_sets(root, cfg)))
    counted = {}
    try:
        recount_result, counted = check_recount(root, thresholds)
    except Exception as error:
        recount_result = _check(6, [f"recount could not run: {type(error).__name__}"])
    results.append(recount_result)
    for number, call in ((7, lambda: check_a_against_b(root)), (8, lambda: check_five_against_ten(root)),
                         (9, lambda: check_parts(root, thresholds, cfg)), (10, lambda: check_intervals(root, cfg)),
                         (11, lambda: check_deff_and_gain(root, cfg)), (12, lambda: check_side_results(root)),
                         (13, lambda: check_determinism(root)), (14, lambda: check_guard(reads, code_files))):
        results.append(guarded(number, call))
    writer = StoreWriter(root, cfg["store"])
    writer.json("checks/recount.json", {"second_implementation": "pandas on the item tables; calls remade from z and log_odds",
                                        "sets": counted})
    every = [*files, Path(root) / "checks" / "recount.json"]
    results.append(guarded(15, lambda: check_outputs(root, cfg["store"], every, marks, paths, repo, configs, skipped)))
    results.append(guarded(16, lambda: check_seal_and_manifest(root, stop_r, logs, allowed_log)))
    report = {"pass": all(result["pass"] for result in results), "checks": results}
    writer.json("verify/report.json", report)
    return {"pass": report["pass"], "checks": [{"check": r["check"], "name": r["name"], "pass": r["pass"]} for r in results]}
