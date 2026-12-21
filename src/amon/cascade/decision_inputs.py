"""Stage 09's inputs (design: Inputs and reads; D1, D2, D4, D5; T2).

load_results is the only reader of step 08's final store. It refuses unless the store's sha256.txt and results.json
hash to configs/gate1_decision.yaml, every file matches the list, all eight of step 08's checks passed, the manifest
says dirty: false, and the rates, kill criterion 2, verdicts, discounted F, flips and rounds equal the pinned blind
record's. load_inputs adds the pinned counts store, the hand-check keys' hashes and the prereg/ hashes.

Stage 09 opens no split, item table or text. (b)'s verdicts and discounted F are read, never recomputed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from amon.cascade.decision_config import CONFIG, SHIFTS
from amon.provenance import sha256_file

CONFIGS = ("gate1.yaml", "gate1_counts.yaml", "gate1_decision.yaml", "handcheck.yaml")
COUNTS_FILES = ("condition_a.json", "counts_A.json", "counts_B.json", "counts_C.json", "categories.json", "manifest.json")
FINAL_READ = ("results.json", "checks/verify.json", "manifest.json")
RECORD_READ = ("answer.json", "sealed/inputs.json", "sealed/score.json")


class InputsError(RuntimeError):
    """An input does not hold. The message names the file and, since the seal is open, may give the values."""


def _json(path: Path):
    return json.loads(Path(path).read_text())


# --- step 08's final store -----------------------------------------------------------------------------------------


def record_problems09(results: dict, record: dict) -> list[str]:
    """results.json against the pinned blind record: step 08's own comparison, then the parts it does not cover."""
    from amon.cascade.score_report import results_problems

    score = record["score"]
    problems = results_problems(results, score)
    if problems and any("lacks" in p for p in problems):
        return problems
    if results["rates"] != {"r_F": score["rate_sets"]["pooled"]["F"], "r_U": score["rate_sets"]["pooled"]["U"]}:
        problems.append("r_F or r_U differs from the record's pooled set")
    if results["bands"] != score["bands"]:
        problems.append("the bands differ from the record's")
    for shift in SHIFTS:
        got, want = results["shifts"][shift]["sets"], score["shifts"][shift]
        if set(got) != set(want["sets"]):
            problems.append(f"shift {shift}'s rate sets differ from the record's")
            continue
        for name, entry in got.items():
            if entry["rates"] != score["rate_sets"][name]:
                problems.append(f"shift {shift}'s {name} rates differ from the record's")
            if entry["bands"] != {band: data["by_set"][name] for band, data in want["bands"].items()}:
                problems.append(f"shift {shift}'s {name} discount differs from the record's")
    rounds = [{"round": n, "shift": score["round_shifts"].get(str(n)), "key_sha256": record["inputs"]["rounds"][str(n)]["key_sha256"],
               "labels_commit": record["inputs"]["rounds"][str(n)]["labels_commit"]} for n in record["inputs"]["rounds_covered"]]
    if results["rounds"] != rounds:
        problems.append("the rounds differ from the record's")
    last = results["blind_records"][-1] if results["blind_records"] else {}
    if (last.get("k"), last.get("pin_commit"), last.get("pin_path")) != (record["k"], record["pin_commit"], record["pin_path"]):
        problems.append("the latest blind record named is not the latest pinned one")
    return problems


def load_results(*, repo: Path, cfg: dict, hand_cfg: dict, paths) -> tuple[dict, dict]:
    """(results.json, the latest pinned blind record). Raises InputsError unless every condition above holds."""
    from amon.cascade.handcheck_labels import DOUBT, latest_pinned
    from amon.cascade.handcheck_store import hash_list_problems
    from amon.cascade.score_seal import FINAL_CHECKS

    final, want = Path(paths.final), cfg["step08_final"]
    if not (final / "results.json").is_file():
        raise InputsError("score/final/results.json is missing")
    found = sha256_file(final / "results.json")
    if found != want["results_json"]:
        raise InputsError(f"score/final/results.json hashes to {found}, {CONFIG} names {want['results_json']}")
    problems = hash_list_problems(final, want["sha256_txt"])
    if problems:
        raise InputsError("score/final: " + "; ".join(problems[:5]))
    verify = _json(final / "checks" / "verify.json")
    if [c["name"] for c in verify["checks"]] != list(FINAL_CHECKS) or not all(c["pass"] is True for c in verify["checks"]) \
            or verify["pass"] is not True:
        raise InputsError("score/final/checks/verify.json does not say that all eight checks passed")
    if _json(final / "manifest.json")["code"].get("dirty") is not False:
        raise InputsError("score/final/manifest.json does not say dirty: false")
    record = latest_pinned(repo=repo, cfg=hand_cfg, paths=paths.hand)
    if record is None or record is DOUBT:
        raise InputsError("the latest blind record is not pinned, or does not hold against its pin")
    results = _json(final / "results.json")
    problems = record_problems09(results, record)
    if problems:
        raise InputsError("results.json against the pinned blind record: " + "; ".join(problems[:5]))
    return results, record


# --- prereg/ -------------------------------------------------------------------------------------------------------


def git_bytes(repo: Path, *args: str) -> bytes:
    import subprocess

    done = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=False)
    if done.returncode != 0:
        raise InputsError(f"git {args[0]} failed: {done.stderr.decode(errors='replace').strip()[:200]}")
    return done.stdout


def prereg_block(repo: Path) -> dict:
    """The tag object, the commit it names, and every file under prereg/amendments/ at HEAD: path, last commit and
    SHA-256 of its bytes. The bytes are hashed only."""
    from amon.cache.config import TAG

    paths = git_bytes(repo, "ls-tree", "-r", "--name-only", "HEAD", "--", "prereg/amendments").decode().splitlines()
    return {"tag": TAG, "tag_object": git_bytes(repo, "rev-parse", f"refs/tags/{TAG}").decode().strip(),
            "tag_commit": git_bytes(repo, "rev-parse", f"refs/tags/{TAG}^{{commit}}").decode().strip(),
            "amendments": [{"path": path, "commit": git_bytes(repo, "log", "-1", "--format=%H", "HEAD", "--", path).decode().strip(),
                            "sha256": hashlib.sha256(git_bytes(repo, "show", f"HEAD:{path}")).hexdigest()}
                           for path in sorted(paths)]}


# --- everything the decision reads -----------------------------------------------------------------------------------


@dataclass
class Inputs:
    condition_a: dict
    counts: dict                 # shift -> counts_<shift>.json
    categories: dict
    counts_manifest: dict
    results: dict
    record: dict
    gate: dict
    cfg: dict
    prereg: dict
    files: dict = field(default_factory=dict)     # path -> {"sha256", "pin"}


def agreement_problems(counts: dict, condition_a: dict, results: dict, band: str) -> list[str]:
    """The two stores describe the same counts at the deciding band, and D is n_deferred in both."""
    problems = []
    if results["bands"]["deciding"] != band:
        problems.append("results.json's deciding band is not the config's")
    for shift in SHIFTS:
        c, r = counts[shift], results["shifts"][shift]["counts"]
        five, detail = c["budgets"][band], c["gain_detail"]
        if {k: r[k] for k in ("F", "U", "I", "R")} != {k: five[k] for k in ("F", "U", "I", "R")}:
            problems.append(f"shift {shift}: results.json's counts differ from the counts store's")
        if not five["D"] == c["n_deferred"] == r["n_deferred"] == detail["D"]:
            problems.append(f"shift {shift}: D, n_deferred and the gain's D are not one number")
        if (detail["F"], detail["N"]) != (five["F"], five["N"]):
            problems.append(f"shift {shift}: the gain's F or N differs from the band's")
        if (c["gain"], c["delta"], c["m"], c["deff"]) != tuple(detail[k] for k in ("gain", "delta", "m", "deff")):
            problems.append(f"shift {shift}: gain_detail differs from the file's own gain, delta, m or DEFF")
    if condition_a["pass"] is not condition_a["verdict"]["pass"]:
        problems.append("condition_a.json states two verdicts")
    return problems


def input_files(repo: Path, counts, record: dict, hand_cfg: dict, paths) -> dict:
    """Every file stage 09 opens, with its SHA-256 and what ties it to git. Data files are named under $AMON_DATA,
    configs under the repo."""
    from amon.cascade.handcheck_amend import committed

    root, hand, out = Path(paths.data_root), paths.hand, {}

    def add(path: Path, pin: str) -> None:
        out[Path(path).resolve().relative_to(root.resolve()).as_posix()] = {"sha256": sha256_file(path), "pin": pin}

    def at(found: dict) -> str:
        return f"{found['path']} at {found['commit']}"

    for name in ("sha256.txt", *COUNTS_FILES):
        add(Path(counts.root) / name, at(counts.amendment))
    for name in ("sha256.txt", *FINAL_READ):
        add(Path(paths.final) / name, CONFIG)
    blind_pin = f"{record['pin_path']} at {record['pin_commit']}"
    for name in ("sha256.txt", *RECORD_READ):
        add(Path(hand.root) / "score" / f"blind{record['k']}" / name, blind_pin)
    for n in record["inputs"]["rounds_covered"]:
        draw, labels = committed(repo, hand_cfg, "draw", n), committed(repo, hand_cfg, "labels", n)
        for name in ("sha256.txt", "sealed/key.csv", "sheet/labels_template.csv"):
            add(hand.round_dir(n) / name, at(draw))
        for name in ("labels.csv", "guess.csv"):
            add(hand.labels_dir(n) / name, at(labels))
    for name in CONFIGS:
        out[f"configs/{name}"] = {"sha256": sha256_file(Path(repo) / "configs" / name), "pin": "HEAD"}
    return dict(sorted(out.items()))


def key_problems(repo: Path, results: dict, hand_cfg: dict, paths) -> list[str]:
    """Each round's key.csv hashes to results.json's value and to its draw amendment. The file is hashed, not read."""
    from amon.cascade.handcheck_amend import committed, draw_pins

    problems = []
    for entry in results["rounds"]:
        n = entry["round"]
        found = sha256_file(paths.hand.round_dir(n) / "sealed" / "key.csv")
        draw = committed(repo, hand_cfg, "draw", n)
        if found != entry["key_sha256"] or draw is None or draw_pins(draw["text"], n)["key_sha256"] != found:
            problems.append(f"round {n}'s key.csv does not hash to results.json's value and its draw amendment's")
    return problems


def load_inputs(*, repo: Path, cfg: dict, gate: dict, hand_cfg: dict, paths) -> Inputs:
    from amon.cascade.counts_store import load_counts
    from amon.cascade.score_report import exit_amendment

    counts = load_counts(paths.hand.counts_store, repo=repo)
    results, record = load_results(repo=repo, cfg=cfg, hand_cfg=hand_cfg, paths=paths)
    if record["score"]["owed"]:
        raise InputsError(f"the pinned blind record still owes a tie-break round ({', '.join(record['score']['owed'])})")
    loaded = Inputs(condition_a=counts.json("condition_a.json"), counts={s: counts.json(f"counts_{s}.json") for s in SHIFTS},
                    categories=counts.json("categories.json"), counts_manifest=counts.json("manifest.json"),
                    results=results, record=record, gate=gate, cfg=cfg, prereg=prereg_block(repo),
                    files=input_files(repo, counts, record, hand_cfg, paths))
    problems = agreement_problems(loaded.counts, loaded.condition_a, results, str(cfg["deciding_band"]))
    problems += key_problems(repo, results, hand_cfg, paths)
    if loaded.counts_manifest["commits"].get("code_dirty") is not False:
        problems.append("the counts manifest does not say code_dirty: false")
    kill = results["kill_criterion_2"]
    if kill["exit"] != (exit_amendment(repo, hand_cfg) if kill["fires"] else None):
        problems.append("results.json's kill criterion 2 exit is not the committed one")
    if problems:
        raise InputsError("; ".join(problems[:5]))
    return loaded
