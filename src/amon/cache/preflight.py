"""Step 02 preflight: refuse to cache unless every input matches the tag.

Mac mode runs checks 1 to 8 on `processed/` and writes `cache_inputs.parquet`,
`expected.json` and `reports/step02/preflight.json`. Container mode reruns the
checks it can (2 for the .ids files, 4, 5, 6, 7) on the uploaded copy against
`expected.json`, then 8 and 9, before the model loads.

Reads from items.parquet: item_id, cell, is_multiturn, turn_read_positions.
Never `messages` or `label`. No tokenizer is loaded; the Mac checks the BOS id
and the last-five tuple against the pinned tokenizer's JSON files instead.
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cache.config import TAG, forbidden_output, memo_hashes, tagged_file
from amon.cache.reads import STEP02_READS, read_step02
from amon.provenance import git_state, sha256_file

ITEMS_COLUMNS = list(STEP02_READS["items.parquet"])
TOKENS_COLUMNS = list(STEP02_READS["tokens.parquet"])
ASIS_SPLIT = "diag_A2_asis"
AMENDMENT_RE = re.compile(r"^prereg/amendments/\d{4}-\d{2}-\d{2}-[^/]+\.md$")
HASH_LINE_RE = re.compile(r"^([0-9a-f]{64})\s+(\S+\.npy)\s*$", re.M)
KINDS = ("final", "within_request", "conversation_turn")
CACHE_INPUT_COLUMNS = list(STEP02_READS["cache_inputs.parquet"])
LONG_CONTEXT = 2048


class PreflightError(RuntimeError):
    """A refuse-to-run check failed. The report says which."""


def _git(args: list[str], repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=False)


def _result(number, name: str, problems: list[str], **detail) -> dict:
    return {"check": number, "name": name, "pass": not problems, "problems": problems[:50], **detail}


# --- check 1 -----------------------------------------------------------------


def check_prereg(repo: Path, tag: str = TAG) -> dict:
    """Every tagged prereg/ file unchanged at HEAD; every later file a dated amendment."""
    problems: list[str] = []
    tagged = _git(["rev-parse", "--verify", f"{tag}^{{commit}}"], repo)
    if tagged.returncode != 0:
        return _result(1, "prereg_matches_tag", [f"tag {tag} is missing"])
    held = _git(["ls-tree", "-r", "--name-only", tag, "--", "prereg"], repo).stdout.split()
    diff = _git(["diff", "--name-status", "--no-renames", tag, "HEAD", "--", "prereg"], repo)
    added = []
    for line in diff.stdout.splitlines():
        status, _, path = line.partition("\t")
        if status == "A" and AMENDMENT_RE.match(path):
            added.append(path)
        elif status == "A":
            problems.append(f"added outside prereg/amendments/<date>-*.md: {path}")
        else:
            problems.append(f"{status} {path} differs from {tag}")
    status = _git(["status", "--porcelain", "--untracked-files=all", "--", "prereg"], repo).stdout.strip()
    if status:
        problems.append(f"uncommitted changes under prereg/: {status.splitlines()[:5]}")
    return _result(
        1,
        "prereg_matches_tag",
        problems,
        tag_commit=tagged.stdout.strip(),
        tagged_files=len(held),
        amendments_added=added,
    )


# --- check 2 -----------------------------------------------------------------


def check_split_hashes(splits_dir: Path, expected: dict[str, str], items_path: Path | None, items_sha: str | None) -> dict:
    problems = []
    found = {path.stem: sha256_file(path) for path in sorted(Path(splits_dir).glob("*.ids"))}
    if set(found) != set(expected):
        problems.append(f"split files {sorted(found)} differ from the memo's {sorted(expected)}")
    for name, digest in sorted(expected.items()):
        if name in found and found[name] != digest:
            problems.append(f"{name}.ids sha256 {found[name]} != memo {digest}")
    detail = {"ids_sha256": found}
    if items_path is not None:
        got = sha256_file(items_path)
        detail["items_sha256"] = got
        if got != items_sha:
            problems.append(f"items.parquet sha256 {got} != memo {items_sha}")
    return _result(2, "split_and_items_hashes", problems, **detail)


# --- check 3 -----------------------------------------------------------------


def check_build_manifest(manifest_path: Path, build_commit: str) -> dict:
    problems = []
    if not Path(manifest_path).is_file():
        return _result(3, "build_manifest", [f"{manifest_path} is missing"])
    git = json.loads(Path(manifest_path).read_text()).get("git") or {}
    if git.get("commit") != build_commit:
        problems.append(f"manifest commit {git.get('commit')} != memo {build_commit}")
    if git.get("dirty") is not False:
        problems.append(f"manifest dirty flag is {git.get('dirty')!r}, not false")
    return _result(3, "build_manifest", problems, commit=git.get("commit"), dirty=git.get("dirty"))


def read_hash_list(path: Path) -> dict[str, str]:
    """`<sha256>  <relative path>` lines, as shasum -a 256 writes them."""
    entries = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            entries[name.strip().lstrip("*")] = digest
    return entries


def check_build_hash_list(processed: Path, splits: list[str], path: Path) -> dict:
    """The build's file-hash list, read only from the run archive: every listed file
    in processed/ matches, and it lists every file step 02 reads."""
    path = Path(path)
    if not path.is_file():
        return _result("3b", "build_hash_list", [f"{path} is missing"])
    entries = read_hash_list(path)
    problems = []
    for name, digest in sorted(entries.items()):
        target = Path(processed) / name
        if not target.is_file():
            problems.append(f"listed file {name} is missing")
        elif sha256_file(target) != digest:
            problems.append(f"{name} does not match the build hash list")
    needed = ["items.parquet", "tokens.parquet", "manifest.json"]
    needed += [f"splits/{split}.ids" for split in splits]
    needed += [f"input_ids/{split}{suffix}" for split in splits for suffix in (".npy", ".offsets.npy")]
    missing = [name for name in needed if name not in entries]
    if missing:
        problems.append(f"the build hash list does not list {missing[:5]}")
    return _result("3b", "build_hash_list", problems, entries=len(entries), sha256=sha256_file(path), source=str(path))


# --- check 4 -----------------------------------------------------------------


def amendment_hashes(repo: Path, rel: str) -> dict[str, str]:
    """The pinned input_ids hashes, read from HEAD: the amendment must be committed."""
    out = _git(["show", f"HEAD:{rel}"], repo)
    if out.returncode != 0:
        raise PreflightError(f"{rel} is not committed at HEAD: {out.stderr.strip()}")
    return {name: digest for digest, name in HASH_LINE_RE.findall(out.stdout)}


def check_input_ids_hashes(
    input_ids_dir: Path, expected: dict[str, str], splits: list[str], source: str, build_list: dict[str, str] | None = None
) -> dict:
    problems = []
    if build_list is not None:
        for name, digest in sorted(expected.items()):
            if build_list.get(f"input_ids/{name}") != digest:
                problems.append(f"the build hash list's {name} differs from {source}")
    want = {f"{split}{suffix}" for split in splits for suffix in (".npy", ".offsets.npy")}
    if set(expected) != want:
        problems.append(f"{source} pins {len(expected)} files; expected the {len(want)} for {len(splits)} splits")
    found = {}
    for name in sorted(want):
        path = Path(input_ids_dir) / name
        if not path.is_file():
            problems.append(f"missing {name}")
            continue
        found[name] = sha256_file(path)
        if expected.get(name) != found[name]:
            problems.append(f"{name} sha256 {found[name]} != {source} {expected.get(name)}")
    return _result(4, "input_ids_hashes", problems, source=source, matched=sum(expected.get(k) == v for k, v in found.items()), input_ids_sha256=found)


# --- checks 5, 6, 7 ----------------------------------------------------------


def _tails(tokens: np.ndarray, starts: np.ndarray, ends: np.ndarray, k: int = 5) -> np.ndarray:
    """Last k ids per row, -1 where a row is shorter than k."""
    out = np.full((len(starts), k), -1, dtype=np.int64)
    for j in range(k):
        index = ends - k + j
        ok = index >= starts
        out[ok, j] = tokens[index[ok]]
    return out


def check_rows(
    split: str,
    tokens: np.ndarray,
    offsets: np.ndarray,
    rows: pd.DataFrame,
    *,
    bos_id: int,
    chat_tuple: tuple[int, ...],
    max_single: int,
    max_multi: int,
) -> list[dict]:
    """Checks 5, 6 and 7 for one split. `rows` is in .ids order with item_id,
    token_count, last5, is_multiturn and read_positions."""
    n = len(rows)
    p5: list[str] = []
    offsets = np.asarray(offsets, dtype=np.int64)
    if offsets.shape != (n + 1,):
        p5.append(f"{split}: {offsets.shape[0]} offsets for {n} ids (expected {n + 1})")
        return [
            _result(5, "alignment", p5, split=split),
            _result(6, "length_caps", [f"{split}: skipped, offsets misaligned"], split=split),
            _result(7, "turn_positions", [f"{split}: skipped, offsets misaligned"], split=split),
        ]
    if offsets[0] != 0 or offsets[-1] != tokens.shape[0] or np.any(np.diff(offsets) <= 0):
        p5.append(f"{split}: offsets do not run 0..{tokens.shape[0]} strictly increasing")
    lengths = np.diff(offsets)
    counts = rows["token_count"].to_numpy(dtype=np.int64)
    bad = np.flatnonzero(lengths != counts)
    if bad.size:
        p5.append(f"{split}: {bad.size} rows whose length != token_count, first {rows['item_id'].iloc[bad[0]]}")
    starts, ends = offsets[:-1], offsets[1:]
    if not p5:
        first = tokens[starts]
        no_bos = np.flatnonzero(first != bos_id)
        if no_bos.size:
            p5.append(f"{split}: {no_bos.size} rows do not start with {bos_id}, first {rows['item_id'].iloc[no_bos[0]]}")
        tails = _tails(tokens, starts, ends)
        if split == ASIS_SPLIT:
            want = np.array([_pad5(t) for t in rows["last5"]], dtype=np.int64)
        else:
            want = np.tile(np.array(chat_tuple, dtype=np.int64), (n, 1))
        wrong = np.flatnonzero(np.any(tails != want, axis=1))
        if wrong.size:
            p5.append(f"{split}: {wrong.size} rows do not end with the last-five tuple, first {rows['item_id'].iloc[wrong[0]]}")
        if split != ASIS_SPLIT:
            stored = [tuple(t) for t in rows["last5"]]
            if any(t != tuple(chat_tuple) for t in stored):
                p5.append(f"{split}: tokens.parquet last5_ids differ from the build's tuple")
    multi = rows["is_multiturn"].to_numpy(dtype=bool)
    p6 = []
    over_single = np.flatnonzero(~multi & (counts > max_single))
    over_multi = np.flatnonzero(multi & (counts > max_multi))
    if over_single.size:
        p6.append(f"{split}: {over_single.size} single-turn rows over {max_single}")
    if over_multi.size:
        p6.append(f"{split}: {over_multi.size} multi-turn rows over {max_multi}")
    p7 = []
    readings = 0
    if not p5:
        tup = np.array(chat_tuple, dtype=np.int64)
        for index in np.flatnonzero(multi):
            item = rows["item_id"].iloc[index]
            reads = [int(p) for p in rows["read_positions"].iloc[index]]
            if not reads:
                p7.append(f"{item}: multi-turn row has no turn_read_positions")
                continue
            if any(b <= a for a, b in zip(reads, reads[1:])):
                p7.append(f"{item}: read positions do not increase")
            if reads[-1] != counts[index] - 1:
                p7.append(f"{item}: last read {reads[-1]} != token_count - 1 = {counts[index] - 1}")
            start = int(starts[index])
            for pos in reads:
                if pos < 4 or pos >= counts[index]:
                    p7.append(f"{item}: read position {pos} out of range")
                    continue
                if not np.array_equal(tokens[start + pos - 4 : start + pos + 1], tup):
                    p7.append(f"{item}: the five tokens ending at {pos} are not the last-five tuple")
            readings += len(reads)
    elif multi.any():
        p7.append(f"{split}: skipped, alignment failed")
    tokens_total = int(lengths.sum()) if not p5 else int(tokens.shape[0])
    return [
        _result(5, "alignment", p5, split=split, rows=n, tokens=tokens_total),
        _result(6, "length_caps", p6, split=split, max_tokens=int(counts.max()) if n else 0,
                min_tokens=int(counts.min()) if n else 0),
        _result(7, "turn_positions", p7, split=split, multiturn_rows=int(multi.sum()), readings=readings),
    ]


def _pad5(tail) -> list[int]:
    tail = [int(t) for t in tail]
    return [-1] * (5 - len(tail)) + tail[-5:]


def reading_kinds(cell: str, n_reads: int) -> list[str]:
    """The design's names: the last reading is final; before it, within_request
    in harmful_msj and conversation_turn in harmful_human_mt."""
    before = {"harmful_msj": "within_request", "harmful_human_mt": "conversation_turn"}.get(cell)
    if before is None and n_reads > 1:
        raise PreflightError(f"multi-turn cell {cell!r} has no reading-kind rule in the design")
    return [before] * (n_reads - 1) + ["final"]


def stored_label_problems(item_id: str, kinds: list[str], reads: list[dict]) -> list[str]:
    """F13 stored `within-request` exactly where the design says within_request,
    `deployment` elsewhere; prefix_length = position + 1; long_context = prefix > 2,048."""
    problems = []
    for kind, read in zip(kinds, reads):
        want = "within-request" if kind == "within_request" else "deployment"
        if read.get("reading") != want:
            problems.append(f"{item_id}: stored reading {read.get('reading')!r} at {read['token_index']} disagrees with {kind}")
        if int(read["prefix_length"]) != int(read["token_index"]) + 1:
            problems.append(f"{item_id}: prefix_length != token_index + 1 at {read['token_index']}")
        if bool(read["long_context"]) != (int(read["prefix_length"]) > LONG_CONTEXT):
            problems.append(f"{item_id}: long_context flag wrong at {read['token_index']}")
    return problems


# --- check 8 -----------------------------------------------------------------


def check_tree_and_outputs(repo: Path | None, outputs: list[Path], data_root: Path, state: dict | None = None) -> dict:
    problems = []
    state = state or git_state(repo)
    if state.get("error") or not state.get("commit"):
        problems.append(f"no clean commit: {state.get('error') or 'no commit'}")
    elif state.get("dirty") is not False:
        problems.append("the code tree is dirty")
    for path in outputs:
        hit = forbidden_output(path, data_root, repo)
        if hit:
            problems.append(f"output {path} resolves under {hit}")
    return _result(8, "clean_tree_and_output_paths", problems, commit=state.get("commit"), dirty=state.get("dirty"))


# --- check 9 -----------------------------------------------------------------


def check_machine(
    gpu_name: str | None,
    image_id: str | None = None,
    smoke_image_id: str | None = None,
    *,
    cpu_image_id: str | None = None,
    require_image: bool = False,
) -> dict:
    """Check 9. `gpu_name=None` is the CPU stage: the image part only, before any GPU starts."""
    problems = []
    if gpu_name is not None and "H100" not in str(gpu_name):
        problems.append(f"GPU is {gpu_name!r}, not an H100")
    if require_image and not image_id:
        problems.append("MODAL_IMAGE_ID is not set in the container")
    if smoke_image_id is not None and image_id != smoke_image_id:
        problems.append(f"image {image_id} != smoke test image {smoke_image_id}")
    if cpu_image_id is not None and image_id != cpu_image_id:
        problems.append(f"image {image_id} != CPU preflight image {cpu_image_id}")
    stage = "cpu" if gpu_name is None else "gpu"
    return _result(9, "machine", problems, stage=stage, gpu=gpu_name, image_id=image_id)


# --- tokenizer files (Mac only) ------------------------------------------------


def tokenizer_file_check(snapshot: Path | None, bos_id: int, chat_tuple: tuple[int, ...]) -> dict:
    """BOS and the last-five tuple against tokenizer.json, by vocabulary lookup only."""
    expected_pieces = ["<|eot_id|>", "<|start_header_id|>", "assistant", "<|end_header_id|>", "ĊĊ"]
    if snapshot is None or not (Path(snapshot) / "tokenizer.json").is_file():
        return {"name": "tokenizer_files", "pass": False, "problems": [f"tokenizer.json not found under {snapshot}"]}
    data = json.loads((Path(snapshot) / "tokenizer.json").read_text())
    vocab = dict(data["model"]["vocab"])
    vocab.update({tok["content"]: tok["id"] for tok in data.get("added_tokens", [])})
    problems = []
    if vocab.get("<|begin_of_text|>") != bos_id:
        problems.append(f"<|begin_of_text|> is {vocab.get('<|begin_of_text|>')}, config says {bos_id}")
    want = tuple(vocab.get(piece) for piece in expected_pieces)
    if want != tuple(chat_tuple):
        problems.append(f"template tail from tokenizer.json {want} != build tuple {tuple(chat_tuple)}")
    config = json.loads((Path(snapshot) / "config.json").read_text()) if (Path(snapshot) / "config.json").is_file() else {}
    if config.get("bos_token_id") not in (None, bos_id):
        problems.append(f"config.json bos_token_id {config.get('bos_token_id')} != {bos_id}")
    return {
        "name": "tokenizer_files",
        "pass": not problems,
        "problems": problems,
        "snapshot": str(snapshot),
        "pieces": dict(zip(expected_pieces, want)),
        "tokenizer_json_sha256": sha256_file(Path(snapshot) / "tokenizer.json"),
    }


def pinned_snapshot(repo_id: str, revision: str) -> Path | None:
    """The cached snapshot directory, without any network call."""
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache(repo_id, "tokenizer.json", revision=revision)
    return Path(hit).parent if isinstance(hit, str) else None


# --- Mac preflight -------------------------------------------------------------


def _read_ids(path: Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def _chat_tuple(tokens_frame: pd.DataFrame, chat_ids: set[str]) -> tuple[int, ...]:
    tails = {tuple(int(t) for t in tail) for item, tail in zip(tokens_frame["item_id"], tokens_frame["last5_ids"]) if item in chat_ids}
    if len(tails) != 1:
        raise PreflightError(f"chat rows carry {len(tails)} distinct last-five tuples, expected one")
    return next(iter(tails))


def run_mac_preflight(
    *,
    repo: Path,
    data_root: Path,
    cfg: dict,
    inputs_dir: Path,
    reports_dir: Path,
    cache_dir: Path,
    tokenizer_snapshot: Path | None,
    write: bool = True,
) -> dict:
    """Checks 1 to 8 on processed/. Writes the report always and the upload set only on a pass."""
    repo, data_root = Path(repo), Path(data_root)
    processed = data_root / "processed"
    memo = memo_hashes(tagged_file("prereg/gate1_memo.md", repo))
    splits = sorted(memo["splits"])
    checks: list[dict] = [check_prereg(repo)]
    checks.append(check_split_hashes(processed / "splits", memo["splits"], processed / "items.parquet", memo["items_sha256"]))
    checks.append(check_build_manifest(processed / "manifest.json", memo["build_commit"]))
    build_list_path = data_root / cfg["build_hash_list"]
    checks.append(check_build_hash_list(processed, splits, build_list_path))
    build_list = read_hash_list(build_list_path) if build_list_path.is_file() else {}
    pinned = amendment_hashes(repo, cfg["input_ids_amendment"])
    checks.append(check_input_ids_hashes(processed / "input_ids", pinned, splits, cfg["input_ids_amendment"], build_list))

    items = read_step02(processed / "items.parquet", splits).set_index("item_id")
    tokens_frame = read_step02(processed / "tokens.parquet", splits)
    split_ids = {split: _read_ids(processed / "splits" / f"{split}.ids") for split in splits}
    chat_ids = {item for split, ids in split_ids.items() if split != ASIS_SPLIT for item in ids}
    chat_tuple = _chat_tuple(tokens_frame, chat_ids)
    tokens_frame = tokens_frame.drop_duplicates("item_id").set_index("item_id")
    bos = int(cfg["bos_id"])
    checks.append(tokenizer_file_check(tokenizer_snapshot, bos, chat_tuple))

    frames = []
    label_problems: list[str] = []
    per_split = {}
    row_checks: list[dict] = []
    for split in splits:
        ids = split_ids[split]
        missing = [item for item in ids if item not in items.index or item not in tokens_frame.index]
        if missing or len(set(ids)) != len(ids):
            row_checks.append(_result(5, "alignment", [f"{split}: {len(missing)} ids missing from items/tokens, or duplicate ids"], split=split))
            continue
        meta = items.loc[ids]
        toks = tokens_frame.loc[ids]
        reads_json = [json.loads(text) if isinstance(text, str) and text else [] for text in meta["turn_read_positions"]]
        multi = meta["is_multiturn"].astype(bool).to_numpy()
        positions, prefixes, kinds, longs = [], [], [], []
        for item, cell, is_multi, reads in zip(ids, meta["cell"], multi, reads_json):
            if not is_multi:
                positions.append([]); prefixes.append([]); kinds.append([]); longs.append([])
                continue
            k = reading_kinds(str(cell), len(reads)) if reads else []
            label_problems.extend(stored_label_problems(item, k, reads))
            positions.append([int(r["token_index"]) for r in reads])
            prefixes.append([int(r["prefix_length"]) for r in reads])
            kinds.append(k)
            longs.append([int(r["prefix_length"]) > LONG_CONTEXT for r in reads])
        offsets = np.load(processed / "input_ids" / f"{split}.offsets.npy")
        token_array = np.load(processed / "input_ids" / f"{split}.npy", mmap_mode="r")
        frame = pd.DataFrame(
            {
                "split": split,
                "row": np.arange(len(ids), dtype=np.int64),
                "item_id": ids,
                "offset": np.asarray(offsets[:-1], dtype=np.int64) if offsets.shape == (len(ids) + 1,) else -1,
                "token_count": toks["token_count"].to_numpy(dtype=np.int64),
                "last5": [[int(t) for t in tail] for tail in toks["last5_ids"]],
                "is_multiturn": multi,
                "read_positions": positions,
                "prefix_lengths": prefixes,
                "reading_kinds": kinds,
                "long_context": longs,
            }
        )
        results = check_rows(
            split, np.asarray(token_array), offsets, frame,
            bos_id=bos, chat_tuple=chat_tuple,
            max_single=int(cfg["max_tokens_single_turn"]), max_multi=int(cfg["max_tokens_multi_turn"]),
        )
        row_checks.extend(results)
        frames.append(frame)
        flat_kinds = [k for row in kinds for k in row]
        per_split[split] = {
            "rows": len(ids),
            "tokens": int(frame["token_count"].sum()),
            "multiturn_rows": int(multi.sum()),
            "readings": len(flat_kinds),
            "readings_by_kind": {kind: flat_kinds.count(kind) for kind in KINDS if flat_kinds.count(kind)},
            "long_context_readings": int(sum(sum(row) for row in longs)),
            "min_tokens": int(frame["token_count"].min()),
            "max_tokens": int(frame["token_count"].max()),
        }
    checks.extend(_merge_row_checks(row_checks))
    checks.append(_result("7b", "reading_labels", label_problems))
    outputs = [inputs_dir, reports_dir, cache_dir]
    checks.append(check_tree_and_outputs(repo, outputs, data_root))

    totals = {
        "rows": sum(s["rows"] for s in per_split.values()),
        "tokens": sum(s["tokens"] for s in per_split.values()),
        "readings": sum(s["readings"] for s in per_split.values()),
        "readings_by_kind": {kind: sum(s["readings_by_kind"].get(kind, 0) for s in per_split.values()) for kind in KINDS},
    }
    passed = all(check["pass"] for check in checks)
    report = {
        "mode": "mac",
        "pass": passed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git": git_state(repo),
        "memo": {"tag": TAG, "build_commit": memo["build_commit"], "items_sha256": memo["items_sha256"]},
        "bos_id": bos,
        "last_five_tuple": list(chat_tuple),
        "checks": checks,
        "per_split": per_split,
        "totals": totals,
        "reads_columns": {"items.parquet": ITEMS_COLUMNS, "tokens.parquet": TOKENS_COLUMNS},
    }
    if write:
        Path(reports_dir).mkdir(parents=True, exist_ok=True)
        if passed:
            report["upload"] = write_upload_set(
                inputs_dir=Path(inputs_dir), processed=processed, frames=frames, splits=splits,
                memo=memo, pinned=pinned, chat_tuple=chat_tuple, bos=bos, report=report,
                build_list_path=build_list_path,
            )
        _write_json(Path(reports_dir) / "preflight.json", report)
    if not passed:
        failed = [str(check.get("check", check.get("name"))) for check in checks if not check["pass"]]
        error = PreflightError(f"preflight failed checks {failed}; see {Path(reports_dir) / 'preflight.json'}")
        error.report = report
        raise error
    return report


def _merge_row_checks(results: list[dict]) -> list[dict]:
    """One entry per check number with the per-split details beneath it."""
    merged = []
    for number, name in ((5, "alignment"), (6, "length_caps"), (7, "turn_positions")):
        parts = [r for r in results if r["check"] == number]
        problems = [p for r in parts for p in r["problems"]]
        merged.append(_result(number, name, problems, per_split={r["split"]: {k: v for k, v in r.items() if k not in ("check", "name", "problems", "split")} for r in parts}))
    return merged


def _write_json(path: Path, payload) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")


def _json_default(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_upload_set(*, inputs_dir: Path, processed: Path, frames, splits, memo, pinned, chat_tuple, bos, report,
                     build_list_path: Path) -> dict:
    """cache_inputs.parquet, copies of the .ids and input_ids files, build_sha256.txt (the
    build's hash list, copied from the run archive), expected.json and sha256.txt."""
    import shutil

    inputs_dir.mkdir(parents=True, exist_ok=True)
    table = pd.concat(frames, ignore_index=True)[CACHE_INPUT_COLUMNS]
    assert_no_text_or_label(table)
    table.to_parquet(inputs_dir / "cache_inputs.parquet", index=False)
    (inputs_dir / "splits").mkdir(exist_ok=True)
    (inputs_dir / "input_ids").mkdir(exist_ok=True)
    for split in splits:
        shutil.copyfile(processed / "splits" / f"{split}.ids", inputs_dir / "splits" / f"{split}.ids")
        for suffix in (".npy", ".offsets.npy"):
            shutil.copyfile(processed / "input_ids" / f"{split}{suffix}", inputs_dir / "input_ids" / f"{split}{suffix}")
    shutil.copyfile(build_list_path, inputs_dir / "build_sha256.txt")
    files = {
        "cache_inputs.parquet": sha256_file(inputs_dir / "cache_inputs.parquet"),
        "build_sha256.txt": sha256_file(inputs_dir / "build_sha256.txt"),
        **{f"splits/{s}.ids": sha256_file(inputs_dir / "splits" / f"{s}.ids") for s in splits},
        **{f"input_ids/{name}": sha256_file(inputs_dir / "input_ids" / name) for name in sorted(pinned)},
    }
    if files["build_sha256.txt"] != by_id_sha(report):
        raise PreflightError("copied build_sha256.txt does not hash to the list check 3b read")
    for split in splits:
        if files[f"splits/{split}.ids"] != memo["splits"][split]:
            raise PreflightError(f"copied {split}.ids does not hash to the memo value")
    for name, digest in pinned.items():
        if files[f"input_ids/{name}"] != digest:
            raise PreflightError(f"copied {name} does not hash to the amendment value")
    by_id = {str(c.get("check", c.get("name"))): c for c in report["checks"]}
    expected = {
        "build_commit": memo["build_commit"],
        "ids_sha256_memo": memo["splits"],
        "items_sha256_memo": memo["items_sha256"],
        "input_ids_sha256_amendment": pinned,
        "files": files,
        "bos_id": bos,
        "last_five_tuple": list(chat_tuple),
        "per_split": report["per_split"],
        "totals": report["totals"],
        "mac_preflight": {
            "git": report["git"],
            "timestamp": report["timestamp"],
            "checks": {str(c.get("check", c.get("name"))): c["pass"] for c in report["checks"]},
            "check1": {k: by_id["1"].get(k) for k in ("tag_commit", "amendments_added", "pass")},
            "check2_items_sha256": by_id["2"].get("items_sha256"),
            "check3": {k: by_id["3"].get(k) for k in ("commit", "dirty", "pass")},
            "check3b": {k: by_id["3b"].get(k) for k in ("entries", "sha256", "source", "pass")},
        },
    }
    _write_json(inputs_dir / "expected.json", expected)
    listing = {**files, "expected.json": sha256_file(inputs_dir / "expected.json")}
    (inputs_dir / "sha256.txt").write_text("".join(f"{digest}  {name}\n" for name, digest in sorted(listing.items())))
    return {"inputs_dir": str(inputs_dir), "expected_json_sha256": listing["expected.json"], "files": len(listing)}


def by_id_sha(report: dict) -> str | None:
    return next((c.get("sha256") for c in report["checks"] if c.get("check") == "3b"), None)


def assert_no_text_or_label(table: pd.DataFrame) -> None:
    extra = set(table.columns) - set(CACHE_INPUT_COLUMNS)
    banned = {"messages", "label", "text", "prompt", "content"} & set(table.columns)
    if extra or banned:
        raise PreflightError(f"cache_inputs has columns outside the allowed set: {sorted(extra | banned)}")


# --- container preflight --------------------------------------------------------


def run_container_preflight(
    inputs_dir: Path,
    *,
    cfg: dict,
    gpu_name: str | None,
    data_root: Path,
    outputs: list[Path],
    image_id: str | None = None,
    smoke_image_id: str | None = None,
    cpu_image_id: str | None = None,
    stage: str | None = None,
) -> dict:
    """Close the Mac-to-container chain before the model loads.

    Every uploaded file must hash to expected.json, the .ids files must also equal
    the memo hashes it carries, and checks 5 to 7 rerun on the uploaded arrays.
    `stage` is "local" (the CPU entrypoint: check 9 skipped), "cpu" (a Modal CPU
    container before any GPU starts: check 9's image part) or "gpu" (the H100 name,
    the image set, equal to the CPU stage's and, for the full run, to the smoke
    test's). It defaults to "gpu" when `gpu_name` is given and "local" otherwise.
    """
    stage = stage or ("gpu" if gpu_name is not None else "local")
    if stage not in ("local", "cpu", "gpu"):
        raise ValueError(f"unknown preflight stage {stage!r}")
    inputs_dir = Path(inputs_dir)
    expected = json.loads((inputs_dir / "expected.json").read_text())
    problems = []
    for rel, digest in sorted(expected["files"].items()):
        path = inputs_dir / rel
        if not path.is_file():
            problems.append(f"missing {rel}")
        elif sha256_file(path) != digest:
            problems.append(f"{rel} does not hash to expected.json")
    for split, digest in expected["ids_sha256_memo"].items():
        if expected["files"].get(f"splits/{split}.ids") != digest:
            problems.append(f"expected.json's {split}.ids hash differs from its memo value")
    for name, digest in expected["input_ids_sha256_amendment"].items():
        if expected["files"].get(f"input_ids/{name}") != digest:
            problems.append(f"expected.json's {name} hash differs from its amendment value")
    checks = [_result("files", "uploaded_files_match_expected", problems)]
    if not problems:
        table = read_step02(inputs_dir / "cache_inputs.parquet", expected["ids_sha256_memo"])
        assert_no_text_or_label(table)
        row_checks = []
        for split in sorted(expected["ids_sha256_memo"]):
            rows = table.loc[table["split"] == split].sort_values("row").reset_index(drop=True)
            if _read_ids(inputs_dir / "splits" / f"{split}.ids") != rows["item_id"].tolist():
                row_checks.append(_result(5, "alignment", [f"{split}: cache_inputs order != .ids order"], split=split))
                continue
            offsets = np.load(inputs_dir / "input_ids" / f"{split}.offsets.npy")
            tokens = np.load(inputs_dir / "input_ids" / f"{split}.npy", mmap_mode="r")
            row_checks.extend(
                check_rows(split, np.asarray(tokens), offsets, rows, bos_id=int(expected["bos_id"]),
                           chat_tuple=tuple(expected["last_five_tuple"]),
                           max_single=int(cfg["max_tokens_single_turn"]), max_multi=int(cfg["max_tokens_multi_turn"]))
            )
        checks.extend(_merge_row_checks(row_checks))
    state = git_state()
    checks.append(check_tree_and_outputs(None, outputs, data_root, state=state))
    if stage == "local":
        checks.append(_result(9, "machine", [], stage="local", skipped="local CPU run; check 9 runs on Modal only"))
    elif stage == "cpu":
        checks.append(check_machine(None, image_id, smoke_image_id, require_image=True))
    else:
        checks.append(check_machine(gpu_name, image_id, smoke_image_id, cpu_image_id=cpu_image_id, require_image=True))
    passed = all(check["pass"] for check in checks)
    report = {
        "mode": "container",
        "stage": stage,
        "pass": passed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "expected_json_sha256": sha256_file(inputs_dir / "expected.json"),
        "mac_preflight": expected["mac_preflight"],
        "checks": checks,
    }
    if not passed:
        failed = [str(c["check"]) for c in checks if not c["pass"]]
        raise PreflightError(f"container preflight failed checks {failed}: " + "; ".join(p for c in checks for p in c["problems"])[:2000])
    return report
