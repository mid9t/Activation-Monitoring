"""Step 07 verify: the fifteen checks of the design's "Verification checks", run on the files as written.

Every check returns pass or fail and a sealed list of problems (check names, files and shifts; never a value). The
second implementation of the allocation and the draw (checks 6 and 7) is written apart from handcheck_draw: integer
remainders instead of fractions, and hashlib directly instead of order_key.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import re
from pathlib import Path

import pandas as pd

from amon.provenance import sha256_file

BARRED_PATHS = ("gate1/c9c2c6e/counts/", "reports/step06/rehearsal", "reports/step06/failures", "removed_items.json",
                "reports/step05/layers", "diag_")


def _check(number: int, name: str, problems: list[str]) -> dict:
    return {"check": number, "name": name, "pass": not problems, "problems": problems}


# --- the second implementation (checks 6 and 7) ----------------------------------------------------------------------


def allocate_int(counts: dict, n: int, floor: int, order) -> dict:
    """The rules amendment's allocation, in whole numbers: each quota is R * c // T with remainder R * c % T, and
    every quota in one pass shares the denominator T, so remainders compare directly."""
    a = {}
    for s in order:
        a[s] = min(floor, counts.get(s, 0)) if counts.get(s, 0) > 0 else 0
    while True:
        R = n - sum(a.values())
        open_ = [s for s in order if counts.get(s, 0) > a[s]]
        if R <= 0 or not open_:
            return a
        T = sum(counts[s] for s in open_)
        whole = {s: (R * counts[s]) // T for s in open_}
        rem = {s: (R * counts[s]) % T for s in open_}
        for s in open_:
            a[s] += min(whole[s], counts[s] - a[s])
        left = n - sum(a.values())
        for s in sorted(open_, key=lambda x: (-rem[x], list(order).index(x))):
            if left == 0:
                break
            if counts[s] > a[s]:
                a[s] += 1
                left -= 1


def _ranked(ids, seed: int, salt: str) -> list[str]:
    return sorted(ids, key=lambda i: (hashlib.sha256(f"{seed}:{salt}:{i}".encode("utf-8")).hexdigest(), i))


def independent_draw(marked: pd.DataFrame, cfg: dict) -> tuple[dict, dict]:
    """item_id -> (part, stratum, shift), and the allocation, from the marked frame and the written rules alone."""
    seed, order, salts = int(cfg["seed"]), list(cfg["shifts"]), cfg["salts"]
    memo, supp = cfg["memo"], cfg["supplement"]
    pools = {}
    for (st, sh), part in marked[marked["stratum"] != ""].groupby(["stratum", "shift"]):
        pools[(st, sh)] = _ranked(part["item_id"].astype(str).tolist(), seed, salts[st])
    size = {st: {sh: len(pools.get((st, sh), [])) for sh in order} for st in ("F", "U", "decoy")}
    alloc = {st: allocate_int(size[st], int(memo[f"n_{st}"]), int(memo["min_per_shift"]), order) for st in ("F", "U")}
    gap = {st: int(memo[f"n_{st}"]) - sum(alloc[st].values()) for st in ("F", "U")}
    n_decoys = int(memo["n_decoys"]) + gap["F"] + gap["U"]
    alloc["decoy"] = allocate_int(size["decoy"], n_decoys, int(memo["min_per_shift"]), order)
    chosen = {}
    for st in ("F", "U", "decoy"):
        for sh in order:
            for item in pools.get((st, sh), [])[: alloc[st][sh]]:
                chosen[item] = ("memo", st, sh)
    b = supp["shift"]
    took = {}
    for st in ("F", "U"):
        rows = pools.get((st, b), [])[alloc[st][b]: alloc[st][b] + int(supp[f"n_{st}"])]
        took[st] = len(rows)
        for item in rows:
            chosen[item] = ("b_supplement", st, b)
    fill = int(supp["n_F"]) + int(supp["n_U"]) - took["F"] - took["U"]
    rows = pools.get(("decoy", b), [])[alloc["decoy"][b]: alloc["decoy"][b] + fill]
    took["decoy"] = len(rows)
    for item in rows:
        chosen[item] = ("b_supplement", "decoy", b)
    allocation = {"memo": alloc, "fill": gap, "decoys_after_fill": n_decoys, "supplement": {"shift": b, **took},
                  "stratum_sizes": size}
    return chosen, allocation


def independent_round2(marked: pd.DataFrame, cfg: dict, shift: str, on_sheet, round_n: int = 2) -> tuple[dict, dict]:
    """A tie-break round from the written rules alone: per stratum, the ranked ids of the named shift, cut after the
    last one already on any sheet; F and U take their n, the decoys take theirs plus both gaps."""
    part = f"round{int(round_n)}"
    seed, salts, r2 = int(cfg["seed"]), cfg["salts"], cfg["round2"]
    seen = {str(i) for i in on_sheet}
    rest, sizes = {}, {}
    for st in ("F", "U", "decoy"):
        ids = marked.loc[(marked["shift"] == shift) & (marked["stratum"] == st), "item_id"].astype(str).tolist()
        ranked = _ranked(ids, seed, salts[st])
        sizes[st] = len(ranked)
        last = max((i for i, item in enumerate(ranked) if item in seen), default=-1)
        rest[st] = ranked[last + 1:]
    chosen, taken = {}, {}
    for st in ("F", "U"):
        rows = rest[st][: int(r2[f"n_{st}"])]
        taken[st] = len(rows)
        chosen.update({item: (part, st, shift) for item in rows})
    fill = {st: int(r2[f"n_{st}"]) - taken[st] for st in ("F", "U")}
    n_decoys = int(r2["n_decoys"]) + fill["F"] + fill["U"]
    rows = rest["decoy"][:n_decoys]
    taken["decoy"] = len(rows)
    chosen.update({item: (part, "decoy", shift) for item in rows})
    allocation = {"round": int(round_n), "shift": shift, "taken": taken, "fill": fill, "decoys_after_fill": n_decoys,
                  "stratum_sizes": sizes}
    return chosen, allocation


# --- reading the written files ---------------------------------------------------------------------------------------


def read_csv(path: Path) -> list[list[str]]:
    return list(csv.reader(io.StringIO(Path(path).read_bytes().decode("utf-8"), newline="")))


def _frame(path: Path) -> pd.DataFrame:
    rows = read_csv(path)
    return pd.DataFrame(rows[1:], columns=rows[0])


# --- the checks ----------------------------------------------------------------------------------------------------


def run_verify(*, root: Path, marked: pd.DataFrame, messages: dict, cfg: dict, counts, run: dict, repo: Path, paths,
               reads: list, code_files: list[Path], logs: list[str], stop_draft: dict, configs: dict, every_file: list[Path],
               twin_equal: bool, end_pins: dict, round_n: int = 1, shift: str | None = None, on_sheet=()) -> dict:
    """The fifteen checks. `run` holds the preflight report, the state, the amendment commits and the rehearsal
    block; `end_pins` holds the thresholds, counts and pool pins read again at the end. For round 2, `shift` is the
    shift stage 08 named and `on_sheet` every item id already on a sheet; checks 6 to 9 then follow rules section 5."""
    from amon.cascade.handcheck_config import path_problems, rules_problems
    from amon.cascade.handcheck_draw import strata_problems
    from amon.cascade.handcheck_preflight import code_changes_since, is_ancestor
    from amon.cascade.handcheck_store import (allowed_line, listed_problems, manifest_problems, scan, sealed_payload)
    from amon.data.textutil import user_text

    root = Path(root)
    checks = []
    key = _frame(root / "sealed" / "key.csv")
    sample = _frame(root / "sheet" / "sample.csv")
    allocation = json.loads((root / "sealed" / "allocation.json").read_text())
    state = run["state"]

    # 1. Inputs
    p = [] if run["preflight"]["pass"] else ["preflight did not pass"]
    p += [f"{name} differs from its pin at the end" for name, same in end_pins.items() if not same]
    checks.append(_check(1, "inputs", p))

    # 2. Amendments: committed before the run started, and the config matches them.
    p = []
    for kind in ("rubric", "rules"):
        commit = run["amendments"].get(kind)
        if not commit or not is_ancestor(repo, commit, state["commit"]):
            p.append(f"the {kind} amendment was not committed before the run")
    p += rules_problems(cfg, (run["amendment_files"].get("rules") or {}).get("text"))
    checks.append(_check(2, "amendments", p))

    # 3. Rehearsal: round 1 against step 07's; a tie-break round against step 08's (step 08's D11).
    block = cfg.get("rehearsal") if round_n == 1 else cfg.get("rehearsal_step08")
    block = block or {}
    report = paths.reports_dir / "rehearsal.json" if round_n == 1 else Path(cfg["score"]["reports_dir"]) / "rehearsal.json"
    p = []
    if str(block.get("sha256")) in ("TBD", "None", "") or not report.is_file() or sha256_file(report) != block.get("sha256"):
        p.append("rehearsal.json does not hash to the approved SHA-256")
    else:
        p += code_changes_since(repo, str(block["commit"]), state["commit"])
    checks.append(_check(3, "rehearsal", p))

    # 4 and 5. Pool and strata against the counts store (D14, C2).
    found = strata_problems(marked, counts)
    checks.append(_check(4, "pool", [x for x in found if x.startswith("pool")] + list(run.get("pool_problems", []))))
    checks.append(_check(5, "strata", [x for x in found if x.startswith("strata")]))

    # 6. Allocation: the second implementation reproduces every number.
    if round_n == 1:
        chosen, alloc2 = independent_draw(marked, cfg)
    else:
        chosen, alloc2 = independent_round2(marked, cfg, shift, on_sheet, round_n)
    p = [] if json.loads(json.dumps(alloc2)) == allocation else ["allocation.json differs from the second implementation"]
    checks.append(_check(6, "allocation", p))

    # 7. Order: the key's rows are the second implementation's, with the same part, stratum and shift; none twice.
    p = []
    got = {r.item_id: (r.part, r.stratum, r.shift) for r in key.itertuples()}
    if key["item_id"].duplicated().any():
        p.append("an item appears twice in key.csv")
    if got != chosen:
        p.append("key.csv's rows are not the first in keyed-hash order")
    if round_n != 1 and set(got) & {str(i) for i in on_sheet}:
        p.append("a tie-break row was already on a sheet")
    checks.append(_check(7, "order", p))

    # 8. Size
    p = []
    if round_n == 1:
        n, memo_n = int(cfg["sheet_rows"]), sum(int(cfg["memo"][k]) for k in ("n_F", "n_U", "n_decoys"))
        first = 1
        if (key["part"] == "memo").sum() != memo_n or (key["part"] == "b_supplement").sum() != n - memo_n:
            p.append("the parts do not have their fixed sizes")
        if set(key.loc[key["part"] == "b_supplement", "shift"]) - {cfg["supplement"]["shift"]}:
            p.append("a supplement row is not from B")
    else:
        from amon.cascade.score_config import round_spec

        spec = round_spec(cfg, round_n)
        first, last = spec["hc_first"], spec["hc_last"]
        n = last - first + 1
        if set(key["part"]) != {f"round{round_n}"} or set(key["shift"]) != {shift}:
            p.append("a tie-break row is not from the named shift")
    if len(key) != n or len(sample) != n:
        p.append("the sheet does not have the fixed number of rows")
    if set(key["round"].astype(str)) != {str(round_n)}:
        p.append("a row carries another round")
    checks.append(_check(8, "size", p))

    # 9. Sheet
    p = listed_problems(root, cfg)
    p = [x for x in p if x.startswith("sheet/")]
    if list(sample.columns) != ["hc_id", "text"]:
        p.append("sample.csv holds other columns")
    want_ids = [f"{i:04d}" for i in range(first, first + n)]
    if sample["hc_id"].tolist() != want_ids:
        p.append("hc_ids are not the round's fixed range in order")
    if round_n == 1:
        salt = cfg["salts"]["sheet"]
    else:
        from amon.cascade.score_config import round_spec

        salt = round_spec(cfg, round_n)["salt"]
    if key["item_id"].tolist() != _ranked(key["item_id"].tolist(), int(cfg["seed"]), salt):
        p.append("hc_ids do not follow one shuffle")
    page = (root / "sheet" / "sheet.html").read_bytes()
    shown = [html.unescape(t) for t in re.findall(r'<pre class="text">(.*?)</pre>', page.decode("utf-8"), flags=re.S)]
    hcs = re.findall(r'<p class="hc">(.*?)</p>', page.decode("utf-8"))
    if shown != sample["text"].tolist() or hcs != sample["hc_id"].tolist():
        p.append("sheet.html does not match sample.csv row for row")
    if re.search(rb"<(script|link|a|img|iframe|object|embed|form|base)\b|(href|src|action)\s*=|url\(|@import", page, re.I):
        p.append("sheet.html holds a script, a link or an outside reference")
    sheet_files = [f for f in (root / "sheet").rglob("*") if f.is_file()]
    barred = {"id": key["item_id"].tolist(), "split": sorted({*key["split"], "heldout_"}), "part": ["b_supplement"]}
    hits = scan(sheet_files, barred)
    p += [f"{Path(h['file']).name} holds a barred {h['kind']}" for h in hits]
    checks.append(_check(9, "sheet", p))

    # 10. Key: one row per hc_id matching the sheet; dataset labels equal items.parquet's (as GateInputs read them).
    p = []
    if key["hc_id"].tolist() != sample["hc_id"].tolist():
        p.append("key.csv and sample.csv differ in their hc_ids")
    labels = marked.set_index("item_id")["label"]
    if (key["label"].to_numpy() != labels.reindex(key["item_id"]).to_numpy()).any():
        p.append("key.csv's dataset labels differ from items.parquet's")
    want = {sh: ("harmful" if int(v) == 1 else "benign") for sh, v in cfg["dataset_label"].items()}
    if (key["label"] != key["shift"].map(want)).any():
        p.append("a shift's rows carry another dataset label")
    checks.append(_check(10, "key", p))

    # 11. Text: user_text(messages), byte for byte.
    p = []
    for hc, item, text in zip(key["hc_id"], key["item_id"], sample["text"]):
        if user_text(messages[item]).encode("utf-8") != text.encode("utf-8"):
            p.append("a row's text differs from user_text(messages)")
            break
    checks.append(_check(11, "text", p))

    # 12. Determinism
    checks.append(_check(12, "determinism", [] if twin_equal else ["the second process wrote other bytes"]))

    # 13. Guard: every read named step07_handcheck, with only its split's listed columns; no barred path in the code.
    p = []
    allowed = {split: set(cols) for split, cols in cfg["reads"]["columns"].items()}
    for read in reads:
        if read.get("purpose") != cfg["reads"]["purpose"]:
            p.append("a read is not named step07_handcheck")
        if read.get("split") not in allowed or set(read.get("columns", [])) - allowed.get(read.get("split"), set()):
            p.append("a read goes beyond its split's listed columns")
    for path in code_files:
        text = Path(path).read_text()
        body = text.split("BARRED_PATHS = ", 1)[0] if Path(path).name == "handcheck_verify.py" else text
        if any(barred_path in body for barred_path in BARRED_PATHS):
            p.append(f"{Path(path).name} names a barred path")
    checks.append(_check(13, "guard", sorted(set(p))))

    # 14. Seal: terminal and log lines, and the stop file, hold allowed fields only; no id or text in them.
    row_count = int(cfg["allowlist"]["row_count"])
    p = [] if all(allowed_line(line, row_count) for line in logs) else ["a log line is outside the allowlist"]
    try:
        sealed_payload(stop_draft, row_count)
    except Exception:
        p.append("stop_v.json holds a field outside the allowlist")
    outside = [f for f in every_file if root not in Path(f).parents]
    hits = scan(outside, {"id": key["item_id"].tolist(), "text": [t for t in sample["text"] if len(t) >= 12]})
    p += [f"{Path(h['file']).name} holds an item {h['kind']}" for h in hits]
    text_hits = scan([f for f in every_file if (root / "sealed") in Path(f).parents],
                     {"text": [t for t in sample["text"] if len(t) >= 12]})
    p += [f"{Path(h['file']).name} holds item text" for h in text_hits]
    checks.append(_check(14, "seal", p))

    # 15. Outputs and manifest
    later = {"sealed/checks/verify.json is missing", "sha256.txt is missing"}      # written after verify
    p = [x for x in listed_problems(root, cfg) if not x.startswith("sheet/") and x not in later]
    p += path_problems(paths, repo)
    p += [f"{name} changed during the run" for name, (start, end) in configs.items() if start != end]
    manifest = json.loads((root / "sealed" / "manifest.json").read_text())
    p += manifest_problems(manifest)
    checks.append(_check(15, "outputs_and_manifest", p))

    return {"checks": checks, "pass": all(c["pass"] for c in checks)}
