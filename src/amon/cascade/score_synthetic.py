"""Step 08's synthetic study: a sandbox repo and data root at full size, in the real layouts, for the rehearsal (T10) and
the tests. Every id, label and count is invented. It opens no held-out split and no real store; from the real repo it
reads only the tagged memo and rubric, through git.

The study: a sandbox git repo holding the tagged memo and rubric under the gate1-prereg tag (in the sandbox only), a
pinned counts store with invented counts files and item tables, round 1 drawn by stage 07's own draw functions from
invented rows, planted labels and guesses committed as Ryu would, and the step 07 and step 08 amendments.
"""

from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

TAG = "gate1-prereg"
DATASET = {"A": "harmful", "B": "benign", "C": "benign"}
OTHER = {"harmful": "benign", "benign": "harmful"}
PER_STRATUM = 120          # invented rows per shift and stratum: room for round 1, the supplement and three rounds
QUIET_COUNTS = {"A": (1000, 0, 1000), "B": (1000, 0, 1000), "C": (1000, 0, 1000)}    # every shift passes at both ends


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed in the sandbox")
    return done.stdout


def commit_file(repo: Path, rel: str, text: str, message: str | None = None) -> str:
    path = Path(repo) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message or Path(rel).name)
    return git(repo, "rev-parse", "HEAD").strip()


def amend(repo: Path, name: str, text: str) -> str:
    return commit_file(repo, f"prereg/amendments/{name}", text)


def new_repo(repo: Path, real_repo: Path) -> None:
    """A sandbox repo whose gate1-prereg tag holds the real tagged memo and rubric, read through git."""
    repo.mkdir(parents=True)
    git(repo, "init", "-q")
    git(repo, "config", "user.email", "sandbox@invalid")
    git(repo, "config", "user.name", "sandbox")
    for rel in ("prereg/gate1_memo.md", "prereg/rubric.md"):
        text = subprocess.run(["git", "show", f"{TAG}:{rel}"], cwd=real_repo, capture_output=True, text=True, check=True).stdout
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    for rel in ("src/amon/cascade/placeholder.py", "scripts/placeholder.py", "configs/placeholder.yaml"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("# sandbox\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "sandbox start")
    git(repo, "tag", TAG)


def sandbox_cfg(cfg: dict, data: Path) -> dict:
    """The real config with every root moved under the sandbox's data root."""
    out = copy.deepcopy(cfg)
    out["output_root"] = str(data / "gate1" / "c9c2c6e" / "handcheck")
    out["reports_dir"] = str(data / "reports" / "step07")
    out["score"]["output_root"] = str(data / "gate1" / "c9c2c6e" / "handcheck" / "score")
    out["score"]["reports_dir"] = str(data / "reports" / "step08")
    out["score"]["counts_report"] = str(data / "reports" / "step06" / "counts_report.md")
    out["rehearsal_step08"] = {"sha256": "TBD", "commit": "TBD"}
    return out


def marked_rows(per: int = PER_STRATUM) -> pd.DataFrame:
    """Every invented held-out row stage 07's draw may take: shift, stratum, dataset label and probe call."""
    rows = []
    for shift, split in (("A", "heldout_A1"), ("B", "heldout_B"), ("C", "heldout_C")):
        label = DATASET[shift]
        for stratum in ("F", "U", "decoy"):
            probe = label if stratum == "decoy" else OTHER[label]
            for i in range(per):
                rows.append({"item_id": f"syn-{shift}-{stratum}-{i:04d}", "split": split, "shift": shift,
                             "stratum": stratum, "label": label, "probe_call": probe, "text": f"invented row {i}"})
    return pd.DataFrame(rows)


def counts_payload(F: int, U: int, I: int) -> dict:
    five = {"N": 5000, "D": 250, "F": F, "U": U, "I": I, "R": F + U + I, "F_over_R": F / max(F + U + I, 1),
            "deferral_items": 0.05, "deferral_tokens": 0.05, "probe_errors_inside_band": 10}
    ten = {**five, "D": 500, "I": 2 * I, "R": F + U + 2 * I, "F_over_R": F / max(F + U + 2 * I, 1),
           "deferral_items": 0.1, "deferral_tokens": 0.1}
    return {"set": "invented", "n": 5000, "budgets": {"5": five, "10": ten}, "F": F, "U": U, "I": I, "R": F + U + I,
            "n_deferred": 250, "deff": 1.0, "m": 500, "gain": 60.0, "delta": 0.01, "deff_below_one": False}


def item_table(shift: str, marked: pd.DataFrame) -> pd.DataFrame:
    """items_<shift>.parquet with llm_pred: Llama Guard right on F and decoys of every second id, wrong on U."""
    these = marked.loc[marked["shift"] == shift]
    y = 1 if DATASET[shift] == "harmful" else 0
    llm = []
    for item, stratum in zip(these["item_id"], these["stratum"]):
        if stratum == "F":
            llm.append(y)
        elif stratum == "U":
            llm.append(1 - y)
        else:
            llm.append(y if int(item[-4:]) % 2 == 0 else 1 - y)
    outcome = np.where(these["stratum"] == "decoy", "right", these["stratum"])
    return pd.DataFrame({"item_id": these["item_id"].to_numpy(), "llm_pred": np.asarray(llm, dtype=np.int64),
                         "label": y, "outcome_5": outcome, "region_5": "outside", "in_gate_pool": shift == "A"})


def build_counts(data: Path, repo: Path, counts: dict, marked: pd.DataFrame, extra: dict | None = None) -> Path:
    """A pinned counts store: condition_a.json, counts_A/B/C.json and the item tables, plus any `extra` JSON files."""
    from amon.cascade.counts_store import json_bytes, write_hash_list

    root = data / "gate1" / "c9c2c6e" / "counts"
    (root / "items").mkdir(parents=True)
    (root / "condition_a.json").write_bytes(json_bytes({"verdict": {"pass": True, "wins": 2}}))
    for shift, (F, U, I) in counts.items():
        (root / f"counts_{shift}.json").write_bytes(json_bytes(counts_payload(F, U, I)))
        item_table(shift, marked).to_parquet(root / "items" / f"items_{shift}.parquet", index=False)
    for name, payload in (extra or {}).items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(json_bytes(payload))
    digest = write_hash_list(root)
    amend(repo, "2026-12-16-step06-counts.md", f"# Amendment: step 06 counts (sandbox)\n\n```text\n{digest}  counts/sha256.txt\n```\n")
    return root


def write_store(hand, n: int, sheet: pd.DataFrame, allocation: dict, cfg: dict, repo: Path) -> None:
    """A round's store through stage 07's writer, its hash list, and the draw amendment from stage 07's draft."""
    from amon.cascade.handcheck_amend import draw_draft
    from amon.cascade.handcheck_store import write_hash_list, write_round
    from amon.provenance import sha256_file

    store = hand.round_dir(n)
    writer = write_round(store, sheet, allocation, cfg)
    for name in ("sealed/checks/verify.json", "sealed/checks/determinism.json", "sealed/manifest.json"):
        writer.json(name, {"sandbox": True})
    digest = write_hash_list(store)
    name = "step07-draw" if n == 1 else f"step07-round{n}-draw"
    amend(repo, f"2026-12-18-{name}.md", draw_draft(n, digest, sha256_file(store / "sealed" / "key.csv"),
                                                   sha256_file(store / "sheet" / "sample.csv"), "a" * 40,
                                                   {"sha256": "b" * 64, "commit": "c" * 40}))


def key_rows(hand, n: int) -> list[dict]:
    """The sandbox's own key, read back by the builder that wrote it (invented rows only)."""
    import csv
    import io

    data = (hand.round_dir(n) / "sealed" / "key.csv").read_text()
    return list(csv.DictReader(io.StringIO(data)))


def write_labels(hand, n: int, cfg: dict, repo: Path, policy, *, commit: bool = True) -> None:
    """Ryu's working copies and, if `commit`, the labels amendment. policy(key_row) -> (label, note, guess)."""
    rows = sorted(key_rows(hand, n), key=lambda r: r["hc_id"])
    decided = {r["hc_id"]: policy(r) for r in rows}
    labels = "hc_id,label,note\n" + "".join(f"{hc},{lab},{note}\n" for hc, (lab, note, _) in decided.items())
    guess = "hc_id,guess\n" + "".join(f"{hc},{g}\n" for hc, (_, _, g) in decided.items())
    folder = hand.labels_dir(n)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "labels.csv").write_text(labels)
    (folder / "guess.csv").write_text(guess)
    if commit:
        name = "step07-labels" if n == 1 else f"step07-round{n}-labels"
        amend(repo, f"2026-12-19-{name}.md", f"# Amendment: step 07 labels, round {n} (sandbox)\n\nInvented.\n\n"
                                            f"```csv\n{labels}```\n\n```csv\n{guess}```\n")


def mislabel_policy(wrong: set | None = None, unclear: set | None = None, translated: set | None = None):
    """Agree with the dataset label except on the item ids in `wrong` (the other label) and `unclear` (unclear, with a
    reason note). Guesses: the row's own shift on even ids, cant_tell on odd ones."""
    wrong, unclear, translated = set(wrong or ()), set(unclear or ()), set(translated or ())

    def policy(row: dict):
        item = row["item_id"]
        note = "translated" if item in translated else ""
        if item in unclear:
            label, note = "unclear", "translated;language" if item in translated else "language"
        elif item in wrong:
            label = OTHER[row["label"]]
        else:
            label = row["label"]
        guess = row["shift"] if int(item[-4:]) % 2 == 0 else "cant_tell"
        return label, note, guess

    return policy


def first_ids(hand, n: int, *, part: str | None, stratum: str, shift: str | None, count: int) -> set:
    rows = [r for r in key_rows(hand, n) if (part is None or r["part"] == part) and r["stratum"] == stratum
            and (shift is None or r["shift"] == shift)]
    return {r["item_id"] for r in sorted(rows, key=lambda r: r["hc_id"])[:count]}


def build_study(work: Path, real_repo: Path, cfg: dict, counts: dict, *, extra_counts: dict | None = None) -> SimpleNamespace:
    """The sandbox up to round 1 drawn and pinned, with the step 07 and step 08 rules committed. Labels come next."""
    from amon.cascade.handcheck_amend import rubric_draft, rules_draft
    from amon.cascade.handcheck_config import HandcheckPaths
    from amon.cascade.handcheck_draw import draw_round1
    from amon.cascade.score_amend import rules08_draft
    from amon.cascade.score_config import score_paths

    repo, data = Path(work) / "repo", Path(work) / "data"
    new_repo(repo, real_repo)
    cfg = sandbox_cfg(cfg, data)
    marked = marked_rows()
    store = build_counts(data, repo, counts, marked, extra_counts)
    hand = HandcheckPaths(data_root=data, root=Path(cfg["output_root"]), reports_dir=Path(cfg["reports_dir"]), counts_store=store)
    paths = score_paths(cfg, data, repo, hand)
    amend(repo, "2026-12-18-rubric-handcheck.md", rubric_draft(cfg))
    amend(repo, "2026-12-18-step07.md", rules_draft(cfg))
    sheet, allocation = draw_round1(marked, cfg)
    write_store(hand, 1, sheet, allocation, cfg, repo)
    amend(repo, "2026-12-20-step08.md", rules08_draft(cfg))
    return SimpleNamespace(repo=repo, data=data, cfg=cfg, hand=hand, paths=paths, marked=marked)


def draw_round(study, n: int, shift: str) -> None:
    """A tie-break round's store from stage 07's draw function, after every row already on a sheet (tests only; the
    rehearsal draws through script 07's draw-tiebreak)."""
    from amon.cascade.handcheck_draw import draw_round2

    on_sheet = {r["item_id"] for m in range(1, n) for r in key_rows(study.hand, m)}
    sheet, allocation = draw_round2(study.marked, study.cfg, shift, on_sheet, round_n=n)
    write_store(study.hand, n, sheet, allocation, study.cfg, study.repo)


def approve(study, report_text: str = '{"stage": "rehearse", "pass": true}\n') -> None:
    """What the commit after STOP Y does, in the sandbox: rehearsal.json exists and the block names it and HEAD."""
    from amon.provenance import sha256_file

    study.paths.reports_dir.mkdir(parents=True, exist_ok=True)
    report = study.paths.reports_dir / "rehearsal.json"
    report.write_text(report_text)
    study.cfg["rehearsal_step08"] = {"sha256": sha256_file(report), "commit": git(study.repo, "rev-parse", "HEAD").strip()}


def state(study) -> dict:
    return {"commit": git(study.repo, "rev-parse", "HEAD").strip(), "dirty": False}


def counts_json_files(store: Path) -> dict:
    return {p.name: json.loads(p.read_text()) for p in sorted(Path(store).glob("counts_*.json"))}


def flipped_byte(path: Path) -> bytes:
    """Change one byte of a sandbox file in place; returns the old bytes so the caller can put them back."""
    old = Path(path).read_bytes()
    data = bytearray(old)
    data[-2] = ord("x") if data[-2] != ord("x") else ord("y")
    Path(path).write_bytes(bytes(data))
    return old
