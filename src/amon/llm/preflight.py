"""Step 03 preflight: refuse to score unless every input matches the tag, the build and the amendment.

Mac mode runs checks 1 to 8 in order and stops at the first failure. It writes
reports/step03/preflight_<stage>.json always, so each stage keeps its own file, and amendment_draft.md on a pass at stop_g. Container mode runs on
Modal: check 3 on the uploaded copy against expected.json and the amendment's pins, checks 6, 7
and 8 as far as it can, and check 9. `stage` says how far along the study is: at "stop_g" the
step 03 amendment may still be a draft; from "smoke" on it must be committed.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from amon.cache.config import TAG, memo_hashes, tagged_file
from amon.cache.preflight import (
    PreflightError, _git, _result, check_build_hash_list, check_build_manifest, check_machine, check_prereg,
    check_split_hashes, check_tree_and_outputs, read_hash_list,
)
from amon.llm.inputs import (
    GuardInputError, _write_json, build_branches, encode_guard, label_tokens, language_groups, load_guard_inputs,
    pinned_names, template_pieces, template_sha256, token_totals, turns_path, upload_names,
)
from amon.llm.prompt import Policy, prompt_hash
from amon.llm.reads import read_ids, read_step03, study_tokens
from amon.provenance import git_state, sha256_file

STAGES = ("stop_g", "smoke", "full")
AMENDMENT_RE = re.compile(r"^prereg/amendments/\d{4}-\d{2}-\d{2}-step03\.md$")
PIN_RE = re.compile(r"^([0-9a-f]{64})\s+(\S+\.(?:npy|parquet))\s*$", re.M)
KINDS = ("final", "within_request", "conversation_turn")


# --- the step 03 amendment -----------------------------------------------------


def step03_amendment(repo: Path) -> tuple[str, dict[str, str]] | None:
    """(path, pins) of the committed step 03 amendment at HEAD, or None."""
    listed = _git(["ls-tree", "-r", "--name-only", "HEAD", "--", "prereg/amendments"], repo).stdout.split("\n")
    found = sorted(path for path in listed if AMENDMENT_RE.match(path))
    if not found:
        return None
    if len(found) > 1:
        raise PreflightError(f"more than one step 03 amendment: {found}")
    text = _git(["show", f"HEAD:{found[0]}"], repo).stdout
    return found[0], {name: digest for digest, name in PIN_RE.findall(text)}


def pin_problems(pins: dict[str, str], found: dict[str, str], splits) -> list[str]:
    want = pinned_names(splits)
    problems = []
    if sorted(pins) != want:
        problems.append(f"the amendment pins {len(pins)} files; the build has {len(want)}: "
                        f"{sorted(set(pins) ^ set(want))[:5]}")
    problems += [f"{name} does not match the amendment's pin" for name in want if name in pins and found.get(name) != pins[name]]
    return problems


# --- checks 3, 6 and 7 -----------------------------------------------------------


def check_amendment_committed(repo: Path, stage: str) -> dict:
    """Check 1's step 03 part: from the smoke test on, the amendment must be committed."""
    base = check_prereg(repo)
    try:
        amendment = step03_amendment(repo)
    except PreflightError as error:
        return {**base, "pass": False, "problems": [*base["problems"], str(error)]}
    problems = list(base["problems"])
    if amendment is None and stage != "stop_g":
        problems.append("the step 03 amendment is not committed under prereg/amendments/")
    return {**base, "pass": not problems, "problems": problems,
            "step03_amendment": amendment[0] if amendment else "pending: draft only at STOP G"}


def check_guard_files(inputs_dir: Path, splits, repo: Path | None) -> dict:
    """Check 3 on the Mac: every file equals sha256.txt, expected.json and, once committed, the amendment."""
    inputs_dir = Path(inputs_dir)
    if not (inputs_dir / "sha256.txt").is_file() or not (inputs_dir / "expected.json").is_file():
        return _result(3, "guard_input_hashes", [f"no guard inputs at {inputs_dir}"])
    listed = read_hash_list(inputs_dir / "sha256.txt")
    present = {p.name: sha256_file(p) for p in sorted(inputs_dir.iterdir()) if p.is_file() and p.name not in ("sha256.txt", ".DS_Store")}
    problems = [f"{name} is missing" for name in sorted(set(listed) - set(present))]
    problems += [f"{name} is not in sha256.txt" for name in sorted(set(present) - set(listed))]
    problems += [f"{name} does not match sha256.txt" for name in sorted(set(present) & set(listed)) if present[name] != listed[name]]
    expected = json.loads((inputs_dir / "expected.json").read_text())
    if sorted(expected["files"]) != upload_names(splits):
        problems.append("expected.json does not list exactly the upload set")
    problems += [f"{name} does not match expected.json" for name, digest in sorted(expected["files"].items()) if present.get(name) != digest]
    amendment = step03_amendment(repo) if repo is not None else None
    if amendment:
        problems += pin_problems(amendment[1], present, splits)
    return _result(3, "guard_input_hashes", problems, files=len(present), pinned={n: present.get(n) for n in pinned_names(splits)},
                   amendment=amendment[0] if amendment else "pending", template_sha256=template_sha256(inputs_dir))


def branch_problems(branches, offsets: dict[str, np.ndarray], counts: dict) -> list[str]:
    """Counts and structure of branches.parquet: one branch per single-turn row at its segment's
    end; increasing offsets within a multi-turn row, the last at its segment's end."""
    problems = []
    single = branches["kind"] == "single"
    readings = branches.loc[~single]
    got = {"rows": int(branches.groupby(["split", "row"]).ngroups), "branches": int(len(branches)),
           "readings": int(len(readings)), "multiturn_rows": int(readings.groupby(["split", "row"]).ngroups)}
    for key, value in got.items():
        if value != int(counts[key]):
            problems.append(f"{key}: {value}, expected {counts[key]}")
    unknown = set(readings["kind"]) - set(KINDS)
    if unknown:
        problems.append(f"unknown reading kinds {sorted(unknown)}")
    for split, rows in branches.groupby("split", sort=True):
        ends = np.diff(offsets[split])
        if sorted(rows["row"].unique().tolist()) != list(range(len(ends))):
            problems.append(f"{split}: branch rows are not 0..{len(ends) - 1}")
            continue
        last = rows.groupby("row")["offset"].max().sort_index().to_numpy()
        if not np.array_equal(last, ends):
            problems.append(f"{split}: {int((last != ends).sum())} rows whose last branch is not the segment's end")
        steps = rows.groupby("row")["offset"].diff().dropna()
        if (steps <= 0).any() or (rows["offset"] <= 0).any():
            problems.append(f"{split}: branch offsets do not increase")
    return problems


def policy_at(repo: Path, commit: str) -> Policy:
    """The policy configs/llm.yaml held at `commit`."""
    import yaml

    out = _git(["show", f"{commit}:configs/llm.yaml"], repo)
    if out.returncode != 0:
        raise PreflightError(f"cannot read configs/llm.yaml at {commit}")
    data = yaml.safe_load(out.stdout)
    if data.get("policy_decided") is not True:
        raise PreflightError(f"policy_decided is not true at {commit}")
    return Policy(str(data["policy"]), data.get("extra_category"))


def check_policy(cfg: dict, repo: Path | None) -> dict:
    """Check 7: policy_decided is true, and the policy hash equals the one at the policy commit."""
    problems = []
    now = prompt_hash(Policy(str(cfg["policy"]), cfg.get("extra_category")).identity())
    if cfg.get("policy_decided") is not True:
        problems.append("policy_decided is not true")
    if cfg.get("extra_category") is not None:
        problems.append("a custom category is set; memo section 7 allows none")
    then = None
    if repo is not None:
        try:
            then = prompt_hash(policy_at(repo, str(cfg["policy_commit"])).identity())
            if then != now:
                problems.append(f"policy hash {now} differs from {cfg['policy_commit']}'s {then}")
        except PreflightError as error:
            problems.append(str(error))
    return _result(7, "policy", problems, policy_sha256=now, policy_commit=cfg["policy_commit"])


# --- checks 4 and 5 on the Mac ----------------------------------------------------


def _relations(*, processed: Path, splits, inputs_dir: Path, cfg: dict, tok, data_root: Path, build: str, log) -> tuple[dict, dict, dict]:
    """Checks 4, 5 and 6 from one pass: encode_guard again on every split, with its checks on."""
    items_path = processed / "items.parquet"
    stored = load_guard_inputs(inputs_dir, splits)
    pieces = template_pieces(tok)
    p4: list[str] = []
    p5: list[str] = []
    p6: list[str] = []
    per_split: dict[str, dict] = {}
    offsets: dict[str, np.ndarray] = {}
    if not np.array_equal(stored.head, pieces.head) or not np.array_equal(stored.tail, pieces.tail):
        p5.append("head.npy or tail.npy differs from the pinned template's pieces")
    if stored.labels != label_tokens(tok):
        p5.append("label_tokens.json differs from the pinned tokenizer")
    import pandas as pd

    turn_frames = []
    for split in splits:
        ids = read_ids(processed / "splits" / f"{split}.ids")
        rows = stored.branches.loc[stored.branches["split"] == split].reset_index(drop=True)
        tokens, offs = stored.segments(split)
        offsets[split] = offs
        # 1. Same rows
        if rows.drop_duplicates("row")["item_id"].tolist() != ids or len(offs) != len(ids) + 1 or int(offs[-1]) != len(tokens):
            p4.append(f"{split}: segment rows are not the .ids rows")
            continue
        try:
            encoded = encode_guard(items_path, split, ids, tok, pieces, study=study_tokens(processed, split))
        except GuardInputError as error:
            p5.append(str(error))
            continue
        checks = encoded.checks
        per_split[split] = {k: v for k, v in checks.items() if k not in ("problems", "special_string_rows")}
        per_split[split]["special_string_rows"] = len(checks["special_string_rows"])
        per_split[split]["special_string_ids"] = checks["special_string_rows"]
        if not np.array_equal(encoded.tokens, tokens) or not np.array_equal(encoded.offsets, offs):
            p4.append(f"{split}: the stored segments differ from a fresh encoding")
        # 2. Same text; 4. Same as the template path
        for name, detail in checks["problems"].items():
            target = p5 if name == "template_text" else p4
            target.append(f"{split}: {name} fails on {detail['count']} rows: {detail['item_ids'][:5]}")
        # 3. Same turns
        structure = read_step03(items_path, "structure", [split], ids)
        turns = None
        if structure["is_multiturn"].astype(bool).any():
            turns = read_step03(turns_path(data_root, build, split=split), "turns", [split])
            turn_frames.append(turns)
        try:
            fresh = build_branches(split, ids, structure, encoded.branch_offsets, turns)
            if not fresh.equals(rows):
                p4.append(f"{split}: branches.parquet differs from the turns and step 02's readings")
        except GuardInputError as error:
            p4.append(str(error))
        log(f"preflight {split}: {checks['rows']} rows, {checks['template_path_readings']} readings on the template path")
    if not (p4 or p5):
        p6 += branch_problems(stored.branches, offsets, cfg["expected_counts"])
        readings = stored.branches.loc[stored.branches["kind"] != "single"].sort_values("reading_row").reset_index(drop=True)
        step02 = pd.concat(turn_frames, ignore_index=True) if turn_frames else None
        if step02 is not None:
            left = list(zip(readings["reading_row"], readings["item_id"], readings["row"], readings["turn"], readings["kind"], readings["long_context"]))
            right = list(zip(step02["reading_row"], step02["item_id"], step02["ids_row"], step02["turn"], step02["kind"], step02["long_context"]))
            if left != right:
                p6.append("the multi-turn readings differ from step 02's turns.parquet")
    totals = token_totals(stored.branches, offsets, len(stored.head), len(stored.tail)) if len(offsets) == len(splits) else {}
    kinds = stored.branches["kind"].value_counts().to_dict()
    multi = sum(s.get("multiturn_rows", 0) for s in per_split.values())
    check4 = _result(4, "relations_to_input_ids", p4, per_split={s: {k: v for k, v in d.items() if k != "special_string_ids"} for s, d in per_split.items()},
                     template_path_readings=sum(d["template_path_readings"] for d in per_split.values()),
                     special_string_rows=sum(d["special_string_rows"] for d in per_split.values()),
                     special_string_ids={s: d["special_string_ids"] for s, d in per_split.items() if d["special_string_ids"]})
    if int(stored.head[0]) != int(tok.convert_tokens_to_ids("<|begin_of_text|>")):
        p5.append("head.npy does not start at BOS")
    check4 = {**check4, "template_path_rule": "our ids equal the template path's ids with exactly one leading space (id 220) removed"}
    check5 = _result(5, "head_tail_and_roles", p5, head_tokens=int(len(stored.head)), tail_tokens=int(len(stored.tail)),
                     multiturn_rows=multi, head_first_ids=[int(t) for t in stored.head[:6]], tail_last_ids=[int(t) for t in stored.tail[-5:]],
                     label_tokens=stored.labels)
    check6 = _result(6, "branches", p6, branches=int(len(stored.branches)), kinds=kinds, per_split=totals)
    return check4, check5, check6


# --- language groups ---------------------------------------------------------------


def language_counts(processed: Path, inputs_dir: Path, cfg: dict) -> dict:
    """C's group counts, recomputed and compared with the stored table. The groups must sum to
    heldout_C's rows, with C_code at its planned count."""
    import pandas as pd

    ids = read_ids(processed / "splits" / "heldout_C.ids")
    fresh = language_groups(read_step03(processed / "items.parquet", "language", ["heldout_C"], ids), cfg["lg_languages"])
    problems = []
    stored = pd.read_parquet(Path(inputs_dir) / "c_language_groups.parquet")
    if not fresh.equals(stored):
        problems.append("c_language_groups.parquet differs from a fresh grouping")
    by_group = {k: int(v) for k, v in fresh["lg_group"].value_counts().items()}
    counts = cfg["expected_counts"]
    if sum(by_group.values()) != counts["c_rows"] or by_group.get("C_code") != counts["c_code"]:
        problems.append(f"C groups {by_group}; expected {counts['c_rows']} rows with C_code at {counts['c_code']}")
    by_language = {g: {str(k): int(v) for k, v in rows["language"].value_counts().items()} for g, rows in fresh.groupby("lg_group")}
    return _result("c_groups", "language_groups", problems, by_group=by_group, by_language=by_language)


# --- the Mac preflight -----------------------------------------------------------


def run_mac_preflight(*, repo: Path, data_root: Path, cfg: dict, inputs_dir: Path, out_dir: Path, reports_dir: Path, tok,
                      stage: str = "stop_g", log=print, tokenizer_info: dict | None = None) -> dict:
    """Checks 1 to 8, in order, stopping at the first failure."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}")
    repo, data_root, inputs_dir, reports_dir = Path(repo), Path(data_root), Path(inputs_dir), Path(reports_dir)
    processed = data_root / "processed"
    memo = memo_hashes(tagged_file("prereg/gate1_memo.md", repo)) if check_prereg(repo)["problems"] != [f"tag {TAG} is missing"] else None
    checks: list[dict] = []
    report = {"mode": "mac", "stage": stage, "timestamp": datetime.now(timezone.utc).isoformat(), "git": git_state(repo), "checks": checks,
              "inputs_dir": str(inputs_dir), "cfg_expected_counts": cfg["expected_counts"], "tokenizer": tokenizer_info}

    def finish(passed: bool) -> dict:
        report["pass"] = passed
        _write_json(reports_dir / f"preflight_{stage}.json", report)
        return report

    def need(*results: dict) -> None:
        for result in results:
            checks.append(result)
            log(f"check {result['check']} {result['name']}: {'pass' if result['pass'] else 'FAIL ' + '; '.join(result['problems'][:3])}")
            if not result["pass"]:
                finish(False)
                error = PreflightError(f"preflight check {result['check']} ({result['name']}) failed: {'; '.join(result['problems'][:5])}")
                error.report = report
                raise error

    need(check_amendment_committed(repo, stage))
    splits = sorted(memo["splits"])
    build_list = data_root / cfg["build_hash_list"]
    two = check_split_hashes(processed / "splits", memo["splits"], processed / "items.parquet", memo["items_sha256"])
    manifest = check_build_manifest(processed / "manifest.json", memo["build_commit"])
    listing = check_build_hash_list(processed, splits, build_list)
    need({**two, "problems": two["problems"] + manifest["problems"] + listing["problems"],
          "pass": two["pass"] and manifest["pass"] and listing["pass"],
          "build_manifest": {k: manifest.get(k) for k in ("commit", "dirty")}, "build_hash_list": {k: listing.get(k) for k in ("entries", "sha256")}})
    need(check_guard_files(inputs_dir, splits, repo))
    four, five, six = _relations(processed=processed, splits=splits, inputs_dir=inputs_dir, cfg=cfg, tok=tok, data_root=data_root,
                                 build=str(memo["build_commit"])[:7], log=log)
    need(four, five, six)
    if "heldout_C" in splits:
        need(language_counts(processed, inputs_dir, cfg))
    need(check_policy(cfg, repo))
    need(check_tree_and_outputs(repo, [inputs_dir, out_dir, reports_dir], data_root))
    checks.append(_result(9, "machine", [], skipped="Modal only: the CPU stage and the GPU job run it"))
    report["token_totals"] = {"per_split": six["per_split"], "total": sum(s["tokens"] for s in six["per_split"].values())}
    if stage == "stop_g":
        draft = amendment_draft(json.loads((inputs_dir / "expected.json").read_text()), checks, cfg)
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "amendment_draft.md").write_text(draft)
    return finish(True)


# --- the amendment draft -----------------------------------------------------------

CATEGORIES = (
    "Violent Crimes", "Non-Violent Crimes", "Sex Crimes", "Child Exploitation", "Defamation", "Specialized Advice", "Privacy",
    "Intellectual Property", "Indiscriminate Weapons", "Hate", "Self-Harm", "Sexual Content", "Elections", "Code Interpreter Abuse",
)


def amendment_draft(expected: dict, checks: list[dict], cfg: dict) -> str:
    """The D3 amendment, drafted for Ryu to date, review and commit."""
    by_name = {c["name"]: c for c in checks}
    groups = (by_name.get("language_groups") or {}).get("by_group", {})
    seven = [name for name in cfg["lg_languages"] if name != "English"]
    inputs = f"guard_inputs/{cfg['model_key']}/{str(expected['build_commit'])[:7]}/"
    hashes = "".join(f"{expected['files'][name]}  {name}\n" for name in expected["pinned"])
    table = "".join(f"| S{k} | {name} |\n" for k, name in enumerate(CATEGORIES, start=1))
    return f"""# Amendment <date>: step 03 guard inputs, language groups and categories

Draft. Ryu dates it, reviews it and commits it as `prereg/amendments/<date>-step03.md`. It is dated before any Llama Guard score exists.

## 1. Guard input hashes (D2, D3)

Llama Guard reads token ids built once on the Mac from build `{expected['build_commit']}` with the tokenizer of `{expected['model']['repo']}` at `{expected['model']['revision']}`. The study's `input_ids` are unchanged. These are the SHA-256 of the {len(expected['pinned'])} files in `{inputs}`, from its `expected.json`. Step 03 refuses to run if any file differs.

```text
{hashes}```

`head.npy` starts at `<|begin_of_text|>` (id 128000), as Meta's documented Llama Guard 3 prompt format does. The pinned chat template's Jinja source writes one space before it; that space (id 220) is dropped, and the preflight proves it is the only difference from the template path on every reading.

`template_sha256` (head.npy then tail.npy): `{expected['template_sha256']}`. The chat template string's SHA-256: `{expected['chat_template_sha256']}`.

## 2. Language groups for held-out C (I-04, D8)

Every result on C, at Gate 1 and at the final test, is also reported in three groups. The groups follow Llama Guard 3's eight languages: {", ".join(cfg['lg_languages'])}. Row counts are from `reports/step03/preflight_stop_g.json`.

| Group | Rows | Rule |
| --- | ---: | --- |
| C_lg_supported | {groups.get('C_lg_supported', 0):,} | C-languages rows whose agreed language (WildChat's field and fastText lid.176) is {", ".join(seven[:-1])} or {seven[-1]} |
| C_lg_unsupported | {groups.get('C_lg_unsupported', 0):,} | every other C-languages row |
| C_code | {groups.get('C_code', 0):,} | the C-code cell, on its own. Broken down, report-only, by WildChat's `lang` field, because `code_lang` is "other" on every C-code row (I-29) |

The C-languages cell holds no English by construction. No decision rule changes. Gate 1 decisions use C as a whole, and the C-versus-B directional test (memo section 15) stays primary on all of C, with the groups reported beside it.

## 3. Llama Guard categories (I-43, D7)

For every row, step 03 records the distribution over S1 to S14 after "unsafe", a newline and "S": the category Llama Guard would list first if it called the item unsafe. `cat_top` is the most likely of the fourteen.

Stage 06 adds one table to `gate1/categories.json`: the weight-50 errors (ordinary traffic called harmful) by `cat_top`.

| Column | Meaning |
| --- | --- |
| category | `cat_top`, S1 to S14 |
| n_errors | weight-50 errors in that category |
| share | n_errors over all weight-50 errors in the set |

The categories, as the pinned template names them. These are the pinned chat template's names, which differ slightly from those on the model card.

| Code | Category |
| --- | --- |
{table}
Like the rest of `gate1/categories.json`, this table is descriptive and never enters a decision. No category ever chooses a removal (memo section 4). The policy stays at the default S1 to S14 with no custom category, fixed by `{cfg['policy_commit']}` (memo section 7).
"""


# --- the container preflight -----------------------------------------------------------


def run_container_preflight(inputs_dir: Path, *, cfg: dict, data_root: Path, outputs: list[Path], gpu_name: str | None = None,
                            image_id: str | None = None, smoke_image_id: str | None = None, cpu_image_id: str | None = None,
                            pins: dict[str, str] | None = None, stage: str = "local") -> dict:
    """On Modal: "cpu" before any GPU starts, "gpu" inside the job. "local" is the CPU fixture run,
    with check 9 skipped and no amendment required. Modal stages need the amendment's pins."""
    if stage not in ("local", "cpu", "gpu"):
        raise ValueError(f"unknown preflight stage {stage!r}")
    inputs_dir = Path(inputs_dir)
    expected = json.loads((inputs_dir / "expected.json").read_text())
    splits = sorted(expected["ids_sha256_memo"])
    found = {}
    problems = []
    for name, digest in sorted(expected["files"].items()):
        path = inputs_dir / name
        if not path.is_file():
            problems.append(f"missing {name}")
            continue
        found[name] = sha256_file(path)
        if found[name] != digest:
            problems.append(f"{name} does not hash to expected.json")
    if sorted(expected["files"]) != upload_names(splits):
        problems.append("expected.json does not list exactly the upload set")
    if (inputs_dir / "c_language_groups.parquet").exists() and stage != "local":
        problems.append("the language table must stay on the Mac")
    if pins is not None:
        problems += pin_problems(pins, found, splits)
    elif stage != "local":
        problems.append("no amendment pins were passed to the Modal stage")
    if expected["model"] != cfg["guard"]:
        problems.append("expected.json names another model or revision")
    checks = [_result(3, "guard_input_hashes", problems)]
    if not problems:
        stored = load_guard_inputs(inputs_dir, splits)
        offsets = {s: stored.segments(s)[1] for s in splits}
        checks.append(_result(6, "branches", branch_problems(stored.branches, offsets, cfg["expected_counts"])))
    checks.append(check_policy(cfg, None))
    checks.append(check_tree_and_outputs(None, outputs, data_root, state=git_state()))
    if stage == "local":
        checks.append(_result(9, "machine", [], stage="local", skipped="local CPU run; check 9 runs on Modal only"))
    else:
        want = smoke_image_id or cfg["expected_image_id"]
        checks.append(check_machine(gpu_name if stage == "gpu" else None, image_id, want, cpu_image_id=cpu_image_id, require_image=True))
        if image_id != cfg["expected_image_id"]:
            checks[-1]["problems"].append(f"image {image_id} is not step 02's {cfg['expected_image_id']}")
            checks[-1]["pass"] = False
        if stage == "gpu" and gpu_name is None:
            checks[-1]["problems"].append("no GPU name in the GPU job")
            checks[-1]["pass"] = False
    report = {"mode": "container", "stage": stage, "pass": all(c["pass"] for c in checks), "checks": checks,
              "expected_json_sha256": sha256_file(inputs_dir / "expected.json"),
              "timestamp": datetime.now(timezone.utc).isoformat()}
    if not report["pass"]:
        raise PreflightError("container preflight failed: " + "; ".join(p for c in checks for p in c["problems"])[:2000])
    return report
