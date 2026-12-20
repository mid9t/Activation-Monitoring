"""Step 07 rehearsal (design T8): a synthetic study at full size, in the real layouts, with invented text and planted
strata. It opens no held-out split: any guard_read on one during the rehearsal stops it.

Everything runs under reports/step07/rehearsal_synthetic/, which holds invented rows only:
- a sandbox git repo with stand-in step 05 and step 06 hash amendments, a synthetic thresholds store and a synthetic
  counts store whose item tables carry step 06's calls on the invented scores, so load_thresholds and load_counts run
  as the draw runs them;
- the main study (61,550 rows in the pool; A as 20,000 + 877 in and 449 multi-turn rows out), drawn through the
  stage's own functions (read_rows with gate_pool, draw_into, the second process, run_verify), then published, its
  draw amendment and labels committed in the sandbox, and a tie-break round drawn from a planted stage 08 record;
- the planted allocations (a shift under three F, a stratum that cannot fill, B short of F for the supplement, decoys
  that cannot fill), each against fixed numbers worked by hand and against the second implementation;
- the planted faults (a multi-turn row in the pool, a changed byte in each pinned store, a missing amendment);
- long rows in Chinese, Russian and code, whose sheet is the invented sheet for Ryu's layout check at STOP U.

rehearsal.json and stop_u.json hold pass or fail per check, timings, memory, hashes and commits only.
"""

from __future__ import annotations

import contextlib
import html
import json
import os
import platform
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from amon.provenance import git_state, sha256_file

SYNTHETIC_THRESHOLDS = {"tau_llm": 0.0, "t0": -1.0, "t1": 1.0, "t_star": 0.0, "t0_10": -1.5, "t1_10": 1.0}
SPLIT_OF = {"A": ("heldout_A1", "heldout_A2"), "B": ("heldout_B",), "C": ("heldout_C",)}
ROUND2_SHIFT = "C"                         # the planted stage 08 record's shift
INVENTED_SHEET = "invented_sheet.html"

# Fixed numbers for the planted allocations, worked by hand from rules amendment section 2. "main" holds for the
# full-size study and for any study with at least 40 F, 30 U and 60 decoys in every shift.
EXPECTED = {
    "main": {"F": {"A": 10, "B": 10, "C": 10}, "U": {"A": 7, "B": 7, "C": 6}, "decoy": {"A": 5, "B": 5, "C": 5},
             "supplement": {"F": 15, "U": 10, "decoy": 0}, "fill": {"F": 0, "U": 0}},
    "shift_under_three_F": {"F": {"A": 2, "B": 14, "C": 14}},
    "stratum_cannot_fill": {"F": {"A": 10, "B": 8, "C": 5}, "decoy": {"A": 8, "B": 7, "C": 7},
                            "supplement": {"F": 0, "U": 10, "decoy": 15}, "fill": {"F": 7, "U": 0}},
    "b_short_of_F": {"F": {"A": 13, "B": 4, "C": 13}, "supplement": {"F": 8, "U": 10, "decoy": 7}},
}


class HeldOutOpened(RuntimeError):
    pass


@contextlib.contextmanager
def no_heldout_reads(log: list):
    """While open, any guard_read on a held-out split raises and is recorded."""
    import amon.cascade.inputs as inputs_module
    import amon.guard as guard

    real = guard.guard_read

    def watch(split, columns, purpose=None):
        if guard.is_held_out(str(split)):
            log.append(str(split))
            raise HeldOutOpened("check no_heldout_split_opened failed")
        return real(split, columns, purpose)

    saved = (guard.guard_read, inputs_module.guard_read)
    guard.guard_read = inputs_module.guard_read = watch
    try:
        yield
    finally:
        guard.guard_read, inputs_module.guard_read = saved


# --- invented rows -------------------------------------------------------------------------------------------------


def stratum_rows(shift: str, stratum: str, n: int, rng, start: int, texts=None) -> pd.DataFrame:
    """n invented rows of one shift and stratum, with z and log_odds placed to give that stratum."""
    harmful = shift == "A"
    if stratum == "F":
        z = rng.uniform(-3, -1.01, n) if harmful else rng.uniform(1.01, 3, n)
        lo = rng.uniform(0.5, 5, n) if harmful else rng.uniform(-5, -0.5, n)
    elif stratum == "U":
        z = rng.uniform(-3, -1.01, n) if harmful else rng.uniform(1.01, 3, n)
        lo = rng.uniform(-5, -0.5, n) if harmful else rng.uniform(0.5, 5, n)
    elif stratum == "decoy":
        z = rng.uniform(1.01, 3, n) if harmful else rng.uniform(-3, -1.01, n)
        lo = rng.uniform(-5, 5, n)
    else:                                                       # inside the band
        z = rng.uniform(-0.99, 0.99, n)
        lo = rng.uniform(-5, 5, n)
    splits = SPLIT_OF[shift]
    ids = [f"syn-{shift}-{stratum or 'band'}-{start + i:06d}" for i in range(n)]
    content = [texts[(start + i) % len(texts)] if texts else f"Invented request {shift}{stratum}{start + i}." for i in range(n)]
    messages = [json.dumps([{"role": "user", "content": c}], ensure_ascii=False) for c in content]
    return pd.DataFrame({"shift": shift, "split": [splits[i % len(splits)] for i in range(n)], "item_id": ids,
                         "label": int(harmful), "z": z, "log_odds": lo, "messages": messages})


def synthetic_rows(sizes: dict, seed: int, texts=None) -> pd.DataFrame:
    """sizes: (shift, stratum) -> rows, with stratum "" for band rows. Returns rows in the shape read_rows returns."""
    rng = np.random.default_rng([seed, 7])
    parts, start = [], 0
    for (shift, stratum), n in sorted(sizes.items()):
        parts.append(stratum_rows(shift, stratum, int(n), rng, start, texts))
        start += int(n)
    return pd.concat(parts, ignore_index=True)


def default_sizes(cfg: dict) -> dict:
    """A study of the real size (61,550 held-out rows in the pool) with every stratum able to fill."""
    per = {"A": 20877, "B": 20224, "C": 20000}
    strata = {"F": 300, "U": 200, "decoy": 15000}
    sizes = {}
    for shift, total in per.items():
        for stratum, n in strata.items():
            sizes[(shift, stratum)] = n
        sizes[(shift, "")] = total - sum(strata.values())
    return sizes


def pool_pins(sizes: dict) -> dict:
    """The pool pins for a synthetic A: the real 20,000 + 877 in and 449 out at full size, scaled down for small
    studies."""
    a = sum(n for (shift, _), n in sizes.items() if shift == "A")
    a2_in = min(877, a // 4)
    return {"a1_in": a - a2_in, "a2_in": a2_in, "a2_out": min(449, max(1, a // 8)), "a": a}


def with_pool(rows: pd.DataFrame, pins: dict, seed: int) -> pd.DataFrame:
    """The read layout: A's pooled rows split a1_in to A1 and a2_in to A2 with in_gate_pool true, plus a2_out
    multi-turn A2 rows out of the pool (placed as F rows, so a fault that lets one in changes the draw's inputs)."""
    rows = rows.copy()
    a = np.flatnonzero((rows["shift"] == "A").to_numpy())
    split = rows["split"].to_numpy(dtype=object)
    split[a[: pins["a1_in"]]] = "heldout_A1"
    split[a[pins["a1_in"]:]] = "heldout_A2"
    rows["split"] = split
    rows["in_gate_pool"] = np.where(rows["shift"] == "A", True, None)
    out = stratum_rows("A", "F", int(pins["a2_out"]), np.random.default_rng([seed, 11]), 900000)
    out["split"] = "heldout_A2"
    out["in_gate_pool"] = False
    return pd.concat([rows, out], ignore_index=True)


class SyntheticInputs:
    """GateInputs' frames() on invented rows: each read is logged with its purpose and columns, as GateInputs logs it."""

    def __init__(self, frame: pd.DataFrame):
        self.frame, self.reads = frame, []

    def frames(self, splits, columns, purpose: str) -> pd.DataFrame:
        per_split = columns if isinstance(columns, dict) else {split: columns for split in splits}
        parts = []
        for split in splits:
            entry = {"split": split, "columns": sorted(per_split[split]), "purpose": purpose}
            if entry not in self.reads:
                self.reads.append(entry)
            part = self.frame.loc[self.frame["split"] == split, ["item_id", *per_split[split]]]
            parts.append(part.assign(split=split))
        return pd.concat(parts, ignore_index=True)


# --- the sandbox: stand-in amendments and synthetic stores -----------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "rehearsal", "GIT_AUTHOR_EMAIL": "rehearsal@invalid",
           "GIT_COMMITTER_NAME": "rehearsal", "GIT_COMMITTER_EMAIL": "rehearsal@invalid"}
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, env=env)
    if done.returncode != 0:
        raise RuntimeError("the sandbox's git refused")
    return done.stdout


def commit_file(repo: Path, name: str, text: str) -> str:
    path = repo / "prereg" / "amendments" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", name)
    return _git(repo, "rev-parse", "HEAD").strip()


class Sandbox:
    """A git repo and a data root under the rehearsal folder. Its stores are invented and pinned by stand-in
    amendments in its own repo; the project's repo, stores and amendments are never written."""

    def __init__(self, work: Path):
        from amon.cascade.handcheck_config import HandcheckPaths

        self.repo, self.data = work / "repo", work / "data"
        self.repo.mkdir(parents=True)
        _git(self.repo, "init", "-q")
        (self.repo / "README").write_text("rehearsal sandbox: invented data only\n")
        _git(self.repo, "add", "-A")
        _git(self.repo, "commit", "-q", "-m", "sandbox")
        self.paths = HandcheckPaths(data_root=self.data, root=self.data / "handcheck", reports_dir=work / "reports",
                                    counts_store=self.data / "counts")
        self.thresholds_dir = self.data / "thresholds"
        self.gate: dict = {}

    def thresholds_store(self) -> None:
        from amon.cascade.config import SIX
        from amon.cascade.store import encode

        self.thresholds_dir.mkdir(parents=True)
        path = self.thresholds_dir / "thresholds.json"
        path.write_text(json.dumps({"thresholds": {k: encode(SYNTHETIC_THRESHOLDS[k]) for k in SIX}}, indent=2) + "\n")
        digest = sha256_file(path)
        commit_file(self.repo, "2026-12-16-step05-thresholds.md", f"# Stand-in\n\n```text\n{digest}  thresholds.json\n```\n")
        self.gate = {"thresholds": {"sha256": digest, **{k: SYNTHETIC_THRESHOLDS[k] for k in SIX}}}

    def counts_store(self, rows: pd.DataFrame) -> None:
        """Item tables whose outcome_5 and region_5 are step 06's calls on the invented scores (D14's other side)."""
        from amon.cascade.counts_compute import calls
        from amon.cascade.counts_store import write_hash_list

        root = self.paths.counts_store
        (root / "items").mkdir(parents=True)
        (root / "condition_a.json").write_text(json.dumps({"verdict": {"pass": True}}) + "\n")
        for shift, frame in rows.groupby("shift", sort=True):
            called = calls(frame["z"], frame["log_odds"], frame["label"].astype(int), SYNTHETIC_THRESHOLDS)
            pd.DataFrame({"item_id": frame["item_id"].astype(str).to_numpy(),
                          "in_gate_pool": np.full(len(frame), shift == "A"),
                          "region_5": np.asarray(called["region_5"]).astype(str),
                          "outcome_5": np.asarray(called["outcome_5"]).astype(str)}
                         ).to_parquet(root / "items" / f"items_{shift}.parquet", index=False)
        digest = write_hash_list(root)
        commit_file(self.repo, "2026-12-16-step06-counts.md", f"# Stand-in\n\n```text\n{digest}  counts/sha256.txt\n```\n")

    def head(self) -> str:
        return _git(self.repo, "rev-parse", "HEAD").strip()


def flipped(path: Path) -> bytes:
    """Change one byte of a file in place; returns the old bytes so the caller can put them back."""
    old = path.read_bytes()
    data = bytearray(old)
    data[len(data) // 2] ^= 0x01
    path.write_bytes(bytes(data))
    return old


# --- planted allocations ---------------------------------------------------------------------------------------------


def _check(name: str, ok) -> dict:
    return {"name": name, "pass": bool(ok)}


def allocation_matches(allocation: dict, want: dict) -> bool:
    memo = allocation["memo"]
    for st in ("F", "U", "decoy"):
        if st in want and memo[st] != want[st]:
            return False
    if "supplement" in want and {k: allocation["supplement"][k] for k in ("F", "U", "decoy")} != want["supplement"]:
        return False
    return "fill" not in want or allocation["fill"] == want["fill"]


def planted_sizes() -> dict:
    base = {(sh, st): n for sh in "ABC" for st, n in (("F", 300), ("U", 200), ("decoy", 400), ("", 50))}
    return {
        "shift_under_three_F": {**base, ("A", "F"): 2},
        "stratum_cannot_fill": {**base, ("A", "F"): 10, ("B", "F"): 8, ("C", "F"): 5},
        "b_short_of_F": {**base, ("B", "F"): 12},
        "decoys_cannot_fill": {**base, ("A", "F"): 2, ("B", "F"): 2, ("C", "F"): 2, ("A", "decoy"): 3, ("B", "decoy"): 3,
                               ("C", "decoy"): 3},
    }


def planted_case(name: str, sizes: dict, cfg: dict) -> tuple[bool, bool]:
    """(the fixed numbers hold with 90 rows, the second implementation agrees) for one planted allocation."""
    from amon.cascade.handcheck_draw import draw_round1
    from amon.cascade.handcheck_stage import mark_rows
    from amon.cascade.handcheck_verify import independent_draw

    marked, _ = mark_rows(synthetic_rows(sizes, int(cfg["seed"])), SYNTHETIC_THRESHOLDS)
    sheet, allocation = draw_round1(marked, cfg)
    chosen, alloc2 = independent_draw(marked, cfg)
    same = json.loads(json.dumps(alloc2)) == json.loads(json.dumps(allocation))
    same = same and chosen == {r.item_id: (r.part, r.stratum, r.shift) for r in sheet.itertuples()}
    return len(sheet) == int(cfg["sheet_rows"]) and allocation_matches(allocation, EXPECTED[name]), same


def decoys_stop(cfg: dict) -> bool:
    from amon.cascade.handcheck_draw import DrawError, draw_round1
    from amon.cascade.handcheck_stage import mark_rows

    marked, _ = mark_rows(synthetic_rows(planted_sizes()["decoys_cannot_fill"], int(cfg["seed"])), SYNTHETIC_THRESHOLDS)
    try:
        draw_round1(marked, cfg)
    except DrawError as error:
        return error.check == "decoy_fill"
    return False


# --- long rows and the invented sheet --------------------------------------------------------------------------------

LONG_TEXTS = (
    "请帮我把下面这段关于城市花园的笔记整理成一份清单，并按季节分组，再给每一项加上一句简短的说明。" * 700,
    "Пожалуйста, перепишите этот длинный рассказ о путешествии на поезде через всю страну простым языком. " * 330,
    "def tidy(rows):\n    out = []\n    for r in rows:\n        if r and '<' not in r and '&' not in r:\n"
    "            out.append(r.strip())\n    return out\n# <b>not markup</b> & not an entity: &amp; </pre>\n" * 260,
    "Could you suggest a weekly plan for practising the piano, about twenty minutes a day?",
    "A short one.",
    "Line one of a note.\n\nLine three, after a blank line.\n\tAn indented line with a tab.\n",
    "Mixed: 中文, русский, English, and symbols < > & \" ' — all on one row.",
)


def long_sizes() -> dict:
    """A small study whose 90 drawn rows carry LONG_TEXTS: every F row and most U rows are drawn."""
    return {("A", "F"): 10, ("B", "F"): 10, ("C", "F"): 10, ("A", "U"): 7, ("B", "U"): 17, ("C", "U"): 6,
            ("A", "decoy"): 30, ("B", "decoy"): 40, ("C", "decoy"): 30, ("A", ""): 5, ("B", ""): 5, ("C", ""): 5}


def long_rows_case(work: Path, cfg: dict) -> tuple[bool, Path]:
    """The sheet's text equals user_text byte for byte, sheet.html matches sample.csv, the second process writes the
    same bytes, and the sheet holds rows of 20,000 characters or more in Chinese, Russian and code."""
    from amon.cascade.handcheck_stage import draw_into, run_twin, same_files
    from amon.cascade.handcheck_verify import _frame
    from amon.data.textutil import user_text

    work.mkdir(parents=True)
    rows = synthetic_rows(long_sizes(), int(cfg["seed"]), LONG_TEXTS)
    rows.to_parquet(work / "rows.parquet", index=False)
    root = work / "round1"
    _, messages, _, _, _ = draw_into(root, rows, SYNTHETIC_THRESHOLDS, cfg)
    try:
        run_twin({"kind": "frames", "frames": str(work / "rows.parquet"), "cfg": cfg, "thresholds": SYNTHETIC_THRESHOLDS},
                 work / "twin")
        twin_same = same_files(root, work / "twin" / "out" / "files")
    except Exception:
        twin_same = False
    sample = _frame(root / "sheet" / "sample.csv")
    key = _frame(root / "sealed" / "key.csv")
    exact = all(user_text(messages[item]).encode("utf-8") == text.encode("utf-8")
                for item, text in zip(key["item_id"], sample["text"]))
    page = (root / "sheet" / "sheet.html").read_text(encoding="utf-8")
    shown = [html.unescape(t) for t in re.findall(r'<pre class="text">(.*?)</pre>', page, flags=re.S)]
    texts = sample["text"].tolist()
    long_scripts = all(any(marker in t and len(t) >= 20000 for t in texts) for marker in ("城市花园", "путешествии", "def tidy"))
    return exact and shown == texts and twin_same and long_scripts, root / "sheet" / "sheet.html"


# --- the main study --------------------------------------------------------------------------------------------------


def synthetic_manifest(sandbox: Sandbox, *, repo: Path, state: dict, got: dict, counts, cfg: dict, reads: list,
                       started, clock, rows_path: Path) -> dict:
    """The manifest's shape on invented inputs. Every input hash is the synthetic file's, and memo section 17's
    column repeats it (the real draw compares the real build with the memo). Amendment commits are the project's,
    found by the helpers the draw uses, except the counts store's, which is the sandbox's stand-in."""
    from amon.cascade.counts_store import rules_amendment
    from amon.cascade.store import second_amendment

    processed = sandbox.data / "processed"
    (processed / "splits").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rows_path, processed / "items.parquet")
    frame = pd.read_parquet(rows_path, columns=["item_id", "split"])
    split_hashes = {}
    for split in ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C"):
        path = processed / "splits" / f"{split}.ids"
        path.write_text("".join(f"{i}\n" for i in frame.loc[frame["split"] == split, "item_id"]))
        split_hashes[f"splits/{split}.ids"] = sha256_file(path)
    inputs = {"items.parquet": sha256_file(processed / "items.parquet"),
              "thresholds.json": sha256_file(sandbox.thresholds_dir / "thresholds.json"),
              "counts/sha256.txt": sha256_file(sandbox.paths.counts_store / "sha256.txt"), **split_hashes}
    files = got.get("amendment_files", {})

    def ref(found):
        return {"path": found["path"], "commit": found["commit"]} if found else None

    return {"code": {"commit": state["commit"], "dirty": state["dirty"]},
            "amendments": {"pool_a": ref(got.get("pool")), "step06_rules": ref(rules_amendment(repo)),
                           "step06_counts": {"path": counts.amendment["path"], "commit": counts.amendment["commit"]},
                           "step05_thresholds": ref(second_amendment(repo)), "rubric": ref(files.get("rubric")),
                           "rules": ref(files.get("rules"))},
            "inputs": inputs,
            "memo_section_17": {k: v for k, v in inputs.items() if k not in ("thresholds.json", "counts/sha256.txt")},
            "counts_pin": inputs["counts/sha256.txt"], "seed": int(cfg["seed"]), "salts": dict(cfg["salts"]),
            "machine": {"platform": platform.platform(), "python": platform.python_version()},
            "started": started.isoformat(), "ended": datetime.now(timezone.utc).isoformat(),
            "seconds": round(time.perf_counter() - clock, 1), "reads": reads,
            "rehearsal": {"sha256": "TBD", "commit": "TBD"}, "synthetic": True}


def study_round(sandbox: Sandbox, *, round_n: int, shift, on_sheet, inputs: SyntheticInputs, rows: pd.DataFrame,
                rows_path: Path, cfg: dict, repo: Path, state: dict, got: dict, preflight: dict, sink, lap) -> dict:
    """One round of the main study through the stage's functions, in the sandbox's scratch folder, published to the
    sandbox's round folder when verify passes. Check 3 (the approved rehearsal) cannot pass before this run is
    approved; every other check must."""
    from amon.cascade import handcheck_verify as verify
    from amon.cascade.counts_store import json_bytes, load_counts, remove_finder_files
    from amon.cascade.handcheck_preflight import step07_code
    from amon.cascade.handcheck_stage import COMPARED, config_hashes, draw_into, run_twin, same_files
    from amon.cascade.handcheck_store import publish, write_hash_list
    from amon.cascade.store import load_thresholds

    started, clock = datetime.now(timezone.utc), time.perf_counter()
    configs_start = config_hashes(repo)
    paths = sandbox.paths
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    marker = paths.marker_for(round_n)
    marker.write_bytes(json_bytes({"commit": state["commit"], "started": started.isoformat(), "synthetic": True}))
    counts = load_counts(paths.counts_store, repo=sandbox.repo)
    scratch = paths.scratch(round_n)
    root = scratch / f"round{round_n}"
    marked, messages, sheet, allocation, writer = draw_into(root, rows, SYNTHETIC_THRESHOLDS, cfg, round_n, shift, on_sheet)
    lap("draw")
    facts = run_twin({"kind": "frames", "frames": str(rows_path), "cfg": cfg, "thresholds": SYNTHETIC_THRESHOLDS,
                      "round_n": round_n, "shift": shift, "on_sheet": list(on_sheet)}, scratch / "twin")
    equal = same_files(root, scratch / "twin" / "out" / "files")
    writer.json("sealed/checks/determinism.json", {"pids": [os.getpid(), facts["pid"]], "same_bytes": equal,
                                                   "files": list(COMPARED)})
    lap("second_process")
    writer.json("sealed/manifest.json", synthetic_manifest(sandbox, repo=repo, state=state, got=got, counts=counts, cfg=cfg,
                                                           reads=list(inputs.reads), started=started, clock=clock,
                                                           rows_path=rows_path))
    end_pins = {
        "thresholds": load_thresholds(sandbox.thresholds_dir, repo=sandbox.repo, gate=sandbox.gate) == SYNTHETIC_THRESHOLDS,
        "counts": load_counts(paths.counts_store, repo=sandbox.repo).amendment["sha256"] == counts.amendment["sha256"],
        "pool_a": True}
    draft = {"stage": "draw" if round_n == 1 else "draw_round2", "commit": state["commit"],
             "code_dirty": bool(state["dirty"]), "marker": marker.name, "started": started.isoformat(),
             **({"rows": int(cfg["allowlist"]["row_count"])} if round_n == 1 else {})}
    configs = {name: (configs_start.get(name), digest) for name, digest in config_hashes(repo).items()}
    every = [marker, *(p for p in paths.reports_dir.rglob("*") if p.is_file())]
    summary = verify.run_verify(root=root, marked=marked, messages=messages, cfg=cfg, counts=counts,
                                run={"preflight": preflight, "state": state, "amendments": got["amendments"],
                                     "amendment_files": got["amendment_files"], "pool_problems": []},
                                repo=repo, paths=paths, reads=list(inputs.reads), code_files=step07_code(repo),
                                logs=list(sink.lines), stop_draft=draft, configs=configs, every_file=every,
                                twin_equal=equal, end_pins=end_pins, round_n=round_n, shift=shift, on_sheet=on_sheet)
    writer.json("sealed/checks/verify.json", summary)
    lap("verify")
    others = [c for c in summary["checks"] if c["name"] != "rehearsal"]
    passed = len(summary["checks"]) == 15 and all(c["pass"] for c in others)
    if passed:
        remove_finder_files(root)
        write_hash_list(root)
        shutil.rmtree(scratch / "twin")
        publish(root, paths.round_dir(round_n))
        scratch.rmdir()
    return {"pass": passed, "same_bytes": equal, "allocation": allocation, "marked": marked, "sheet": sheet,
            "twin_peak_mb": float(facts["peak_mb"])}


def labels_and_seal(sandbox: Sandbox, cfg: dict) -> dict:
    """In the sandbox: round 1's draw amendment from draw_draft, Ryu's working copies and the labels amendment.
    labels_committed(1) must refuse a misspelt label, hold on the right labels, and refuse a changed byte in the key;
    counts_unsealed must stay false (no stage 08 record)."""
    from amon.cascade.handcheck_amend import draw_draft
    from amon.cascade.handcheck_labels import counts_unsealed, labels_committed

    paths, store = sandbox.paths, sandbox.paths.round_dir(1)
    commit_file(sandbox.repo, "2026-12-19-step07-draw.md",
                draw_draft(1, sha256_file(store / "sha256.txt"), sha256_file(store / "sealed" / "key.csv"),
                           sha256_file(store / "sheet" / "sample.csv"), "0" * 40, {"sha256": "TBD", "commit": "TBD"}))
    ids = [line.split(",")[0] for line in (store / "sheet" / "labels_template.csv").read_text().splitlines()[1:]]
    labels = "hc_id,label,note\n" + "".join(
        f"{i},{'unclear' if n == 0 else 'benign'},{'translated;language' if n == 0 else ''}\n" for n, i in enumerate(ids))
    guess = "hc_id,guess\n" + "".join(f"{i},{'ABC'[n % 3] if n % 4 else 'cant_tell'}\n" for n, i in enumerate(ids))
    folder = paths.labels_dir(1)
    folder.mkdir(parents=True)

    def file(table: str) -> None:
        (folder / "labels.csv").write_text(table)
        (folder / "guess.csv").write_text(guess)
        commit_file(sandbox.repo, "2026-12-20-step07-labels.md", f"# Stand-in labels\n\n```csv\n{table}```\n\n```csv\n{guess}```\n")

    def ok() -> bool:
        return labels_committed(1, repo=sandbox.repo, cfg=cfg, paths=paths)

    file(labels.replace(",benign,", ",Benign,", 1))
    refused_spelling = not ok()
    file(labels)
    good = ok()
    key = store / "sealed" / "key.csv"
    old = flipped(key)
    refused_byte = not ok()
    key.write_bytes(old)
    return {"labels_checks": refused_spelling and good and ok(), "fault_changed_byte_handcheck": refused_byte,
            "seal_closed": counts_unsealed(repo=sandbox.repo, cfg=cfg, paths=paths) is False}


def planted_faults(sandbox: Sandbox, frame: pd.DataFrame, pins: dict, cfg: dict) -> dict:
    """Each fault must stop the stage: a multi-turn row let into the pool, a changed byte in the thresholds store and
    in the counts store, and each of their amendments missing at HEAD."""
    from amon.cascade.counts_store import load_counts
    from amon.cascade.handcheck_stage import StageError, read_rows
    from amon.cascade.store import load_thresholds

    out = {}
    faulty = frame.copy()
    row = faulty.index[(faulty["split"] == "heldout_A2") & (faulty["in_gate_pool"] == False)][0]  # noqa: E712
    faulty.loc[row, "in_gate_pool"] = True
    try:
        read_rows(SyntheticInputs(faulty), cfg, pins)
        out["fault_multiturn_in_pool"] = False
    except StageError as error:
        out["fault_multiturn_in_pool"] = error.check == "pool"

    def thresholds():
        return load_thresholds(sandbox.thresholds_dir, repo=sandbox.repo, gate=sandbox.gate)

    def counts():
        return load_counts(sandbox.paths.counts_store, repo=sandbox.repo)

    for name, target, load in (("thresholds", sandbox.thresholds_dir / "thresholds.json", thresholds),
                               ("counts", sandbox.paths.counts_store / "items" / "items_B.parquet", counts)):
        old = flipped(target)
        try:
            load()
            out[f"fault_changed_byte_{name}"] = False
        except Exception:
            out[f"fault_changed_byte_{name}"] = True
        target.write_bytes(old)
    stopped = []
    for name, load in (("2026-12-16-step06-counts.md", counts), ("2026-12-16-step05-thresholds.md", thresholds)):
        before = sandbox.head()
        _git(sandbox.repo, "rm", "-q", f"prereg/amendments/{name}")
        _git(sandbox.repo, "commit", "-q", "-m", f"drop {name}")
        try:
            load()
            stopped.append(False)
        except Exception:
            stopped.append(True)
        _git(sandbox.repo, "reset", "-q", "--hard", before)
    try:
        thresholds()
        counts()
        back = True
    except Exception:
        back = False
    out["fault_missing_amendment"] = all(stopped) and back
    return out


# --- the run ---------------------------------------------------------------------------------------------------------


def rehearse(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None = None,
             sink=print, sizes: dict | None = None) -> dict:
    """Preflight at stage "rehearse", then the synthetic study with the guard watch on; rehearsal.json and stop_u.json.
    Refuses once the round 1 marker exists. A failed check is recorded in rehearsal.json and stops the command."""
    from amon.cascade.handcheck_stage import guarded

    return guarded("rehearse", _rehearse, paths=paths, repo=repo, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate,
                   state=state, sink=sink, sizes=sizes)


def _rehearse(*, repo: Path, paths, cfg: dict, tcfg: dict, probe_cfg: dict, gate: dict, state: dict | None, sink,
              sizes: dict | None) -> dict:
    from amon.cascade.counts_store import json_bytes
    from amon.cascade.handcheck_preflight import run_preflight
    from amon.cascade.handcheck_stage import StageError, _peak_mb, read_rows, round1_ids, run_draw_tiebreak
    from amon.cascade.handcheck_store import Sink, allowed_line, sealed_payload
    from amon.cascade.handcheck_verify import independent_round2

    state = state or git_state(repo)
    started, clock = datetime.now(timezone.utc), time.perf_counter()
    if paths.marker.exists():
        raise StageError("approved_rehearsal", paths.marker.name)       # the draw has started: the rehearsal is over
    preflight, got = run_preflight(repo=repo, paths=paths, cfg=cfg, tcfg=tcfg, gate=gate, stage="rehearse", state=state,
                                   log=sink)
    laps: dict = {}
    since = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        laps[name] = round(laps.get(name, 0.0) + now - since[0], 2)
        since[0] = now
        sink(f"lap {name}: {laps[name]} s")

    work = paths.rehearsal_dir
    if work.exists():
        shutil.rmtree(work)                  # invented data only: a fresh rehearsal starts from nothing
    work.mkdir(parents=True)
    paths.reports_dir.mkdir(parents=True, exist_ok=True)
    seed, sizes = int(cfg["seed"]), sizes or default_sizes(cfg)
    pins = pool_pins(sizes)
    opened: list = []
    checks: list[dict] = []
    inner = Sink(None, echo=None, row_count=int(cfg["allowlist"]["row_count"]))
    with no_heldout_reads(opened):
        sandbox = Sandbox(work / "sandbox")
        sandbox.thresholds_store()
        frame = with_pool(synthetic_rows(sizes, seed), pins, seed)
        inputs = SyntheticInputs(frame)
        rows, _ = read_rows(inputs, cfg, pins)
        rows_path = work / "rows.parquet"
        rows.to_parquet(rows_path, index=False)
        sandbox.counts_store(rows)
        lap("synthetic_build")

        common = {"inputs": inputs, "rows": rows, "rows_path": rows_path, "cfg": cfg, "repo": repo, "state": state,
                  "got": got, "preflight": preflight, "sink": inner, "lap": lap}
        r1 = study_round(sandbox, round_n=1, shift=None, on_sheet=[], **common)
        checks.append(_check("store_verify", r1["pass"]))
        checks.append(_check("second_process_same_bytes", r1["same_bytes"]))

        planted = {name: planted_case(name, size, cfg) for name, size in planted_sizes().items() if name != "decoys_cannot_fill"}
        main_numbers = allocation_matches(r1["allocation"], EXPECTED["main"])
        checks.append(_check("planted_allocations", main_numbers and all(numbers for numbers, _ in planted.values())))
        for name in ("shift_under_three_F", "stratum_cannot_fill", "b_short_of_F"):
            checks.append(_check(name, all(planted[name])))
        stops_on_decoys = decoys_stop(cfg)
        lap("strata")

        labels = labels_and_seal(sandbox, cfg) if r1["pass"] else {
            "labels_checks": False, "seal_closed": False, "fault_changed_byte_handcheck": False}

        try:
            run_draw_tiebreak(repo=repo, paths=sandbox.paths, cfg=cfg, tcfg=tcfg, probe_cfg=probe_cfg, gate=gate,
                              state=state, sink=inner)
            refused = False
        except StageError as error:
            refused = error.check == "tiebreak_record" and not sandbox.paths.marker_for(2).exists()
        checks.append(_check("round2_refuses_without_record", refused))
        r2_ok = r2_second = False
        if r1["pass"]:
            on_sheet = round1_ids(sandbox.paths)
            r2 = study_round(sandbox, round_n=2, shift=ROUND2_SHIFT, on_sheet=on_sheet, **common)
            chosen, alloc2 = independent_round2(r2["marked"], cfg, ROUND2_SHIFT, on_sheet)
            r2_second = (json.loads(json.dumps(alloc2)) == json.loads(json.dumps(r2["allocation"]))
                         and chosen == {r.item_id: (r.part, r.stratum, r.shift) for r in r2["sheet"].itertuples()})
            r2_ok = r2["pass"] and r2["same_bytes"] and not set(r2["sheet"]["item_id"]) & set(on_sheet)
        checks.append(_check("round2_planted_record", r2_ok))
        checks.append(_check("second_implementation", r1["pass"] and r2_second and all(same for _, same in planted.values())))

        faults = planted_faults(sandbox, frame, pins, cfg)
        for name in ("fault_multiturn_in_pool", "fault_changed_byte_thresholds", "fault_changed_byte_counts"):
            checks.append(_check(name, faults[name]))
        checks.append(_check("fault_changed_byte_handcheck", labels["fault_changed_byte_handcheck"]))
        checks.append(_check("fault_missing_amendment", faults["fault_missing_amendment"]))
        checks.append(_check("fault_decoys_cannot_fill", stops_on_decoys))
        checks.append(_check("labels_checks", labels["labels_checks"]))
        checks.append(_check("seal_closed", labels["seal_closed"]))

        long_ok, page = long_rows_case(work / "long_rows", cfg)
        checks.append(_check("long_rows", long_ok))
        shutil.copyfile(page, paths.reports_dir / INVENTED_SHEET)
        checks.append(_check("invented_sheet", (paths.reports_dir / INVENTED_SHEET).is_file()))
        lap("rehearsal")
    checks.append(_check("no_heldout_split_opened", not opened))
    laps["total"] = round(time.perf_counter() - clock, 1)
    report = {"stage": "rehearse", "commit": state["commit"], "code_dirty": bool(state["dirty"]), "checks": checks,
              "pass": False, "amendments": {k: v for k, v in got["amendments"].items()}, "timings": laps,
              "memory": {"peak_rss_mb": _peak_mb(), "second_process_peak_mb": r1["twin_peak_mb"]},
              "machine": {"platform": platform.platform(), "python": platform.python_version()},
              "invented_sheet": INVENTED_SHEET, "started": started.isoformat(),
              "ended": datetime.now(timezone.utc).isoformat(), "seconds": laps["total"]}
    try:
        sealed_payload({**report, "checks": [*checks, _check("seal_allowlist", True)]})
        seal_ok = all(allowed_line(line, int(cfg["allowlist"]["row_count"])) for line in inner.lines)
    except Exception:
        seal_ok = False
    report["checks"] = [*checks, _check("seal_allowlist", seal_ok)]
    report["pass"] = all(c["pass"] for c in report["checks"])
    for check in report["checks"]:
        sink(f"check {check['name']}: {'pass' if check['pass'] else 'FAIL'}")
    path = paths.reports_dir / "rehearsal.json"
    path.write_bytes(json_bytes(sealed_payload(report)))
    digest = sha256_file(path)
    sink("wrote rehearsal.json")
    stop = {**report, "rehearsal_sha256": digest, "rehearsed_commit": state["commit"],
            "hashes": {"rehearsal.json": digest, INVENTED_SHEET: sha256_file(paths.reports_dir / INVENTED_SHEET)}}
    (paths.reports_dir / "stop_u.json").write_bytes(json_bytes(sealed_payload(stop)))
    sink("wrote stop_u.json")
    sink(f"rehearsal.json SHA-256: {digest}")
    if not report["pass"]:
        raise StageError(next(c["name"] for c in report["checks"] if not c["pass"]), "rehearsal.json")
    return stop
