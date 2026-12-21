"""Step 09's synthetic study: a sandbox repo and data root in the real layouts, for the rehearsal (T8) and the tests.
Every count, label and id is invented. From the real repo it reads the tagged memo and rubric through git, and the
configs. It opens no real store.

It builds on step 08's sandbox (score_synthetic): the real draw, labels and amendments. The blind record comes from step
08's compute_record and the final store from its results_payload, written here directly, since step 08's own run refuses
a study whose (a) failed and stage 09 must be tried on one.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from types import SimpleNamespace

from amon.cascade import score_synthetic as syn
from amon.cascade.counts_store import json_bytes, write_hash_list
from amon.cascade.decision_config import CONFIG, SHIFTS, decision_paths, load_decision_config

WEIGHTS = {"A": 5.0, "B": 2.0, "C": 50.0}
PASS_ALL = {"A": (3000, 200, 40), "B": (2000, 50, 10), "C": (1000, 40, 5)}      # every shift passes; A is largest
FLIP = (240, 10, 500)             # with r_F = 3/30 and r_U = 0: passes at the point, fails at the upper end
FAIL = (6, 3, 1)
RIGHT_ON = {"tune_adversarial": False, "A": True, "B": True, "C": False}         # where Llama Guard is lower


def spread(value: float) -> list[float]:
    return [value * 0.9, value * 1.1]


def counts_file(shift: str, F: int, U: int, I: int, D: int = 100, N: int | None = None, deff: float | None = None,
                inside: int | None = None) -> dict:
    """counts_<shift>.json with every key stage 09 reads, in stage 06's layout."""
    from amon.cascade.counts_compute import gain

    N = N or max(20000, 2 * (F + U + D))
    deff = deff if deff is not None else (7.3 if shift == "A" else 1.0)
    scheme = "templates" if shift == "A" else "items"
    inside = inside if inside is not None else (D if shift == "A" else 0)
    budgets, counted, intervals = {}, {}, {}
    for band, d, i in (("5", D, I), ("10", 2 * D, 2 * I)):
        R = F + U + i
        budgets[band] = {"N": N, "D": d, "F": F, "U": U, "I": i, "R": R, "F_over_R": F / R if R else 0.0, "deferral_items": d / N,
                         "deferral_tokens": d / N * 0.8, "probe_errors_inside_band": inside if band == "5" else 0}
        for key, value in (("F", F), ("U", U), ("I", i), ("R", R)):
            counted[f"{key}_{band}"] = spread(float(value))
        for key in ("F_over_R", "deferral_items", "deferral_tokens"):
            intervals[f"{key}_{band}"] = spread(budgets[band][key])
    detail = gain(D, F, deff, WEIGHTS[shift], N)
    five = budgets["5"]
    return {"set": shift, "n": N, "budgets": budgets, **{k: five[k] for k in ("F", "U", "I", "R")}, "n_deferred": D,
            "decides_scheme": scheme, "count_intervals": {scheme: counted}, "intervals": {scheme: intervals},
            "deff": detail["deff"], "deff_below_one": deff < 1, "deff_detail": {"deff": deff, "below_one": deff < 1},
            "m": detail["m"], "gain": detail["gain"], "delta": detail["delta"], "gain_detail": detail}


def condition_a_file(lower: dict, min_wins: int = 2) -> dict:
    sets = {}
    for name, llm_lower in lower.items():
        probe, llm = (3000, 1000) if llm_lower else (1000, 1000)          # equal is not lower
        errors = {"probe_error": probe / 20000, "llm_error": llm / 20000, "difference_probe_minus_llm": (probe - llm) / 20000}
        scheme = "templates" if name == "A" else "items"
        sets[name] = {**errors, "metric": "weighted" if name == "tune_adversarial" else "rate", "n": 20000,
                      "decides_scheme": scheme, "intervals": {scheme: {k: spread(v) for k, v in errors.items()}},
                      "llm_lower": llm_lower, "whole_numbers": {"probe": probe, "llm": llm, "denominator": 20000, "llm_lower": llm_lower}}
    wins = sorted(name for name, value in lower.items() if value)
    passed = len(wins) >= min_wins
    return {"pass": passed, "sets": sets, "verdict": {"wins": wins, "n_wins": len(wins), "min_wins": min_wins, "pass": passed}}


def counts_manifest(dirty: bool = False) -> dict:
    digest = "ab" * 32
    return {"commits": {"code": "c" * 40, "code_dirty": dirty},
            "inputs": {"cache": {"sha256_txt": digest}, "guard_store": {"root": "invented", "sha256_txt": digest},
                       "probe_store": {"root": "invented", "sha256_txt": digest}, "thresholds": {"pin": digest, "sha256": digest},
                       "items_parquet": {"memo": digest, "sha256": digest}, "language_groups": {"file": "invented", "sha256": digest},
                       "ids": {name: {"memo": digest, "sha256": digest} for name in ("tune", "heldout_B")},
                       "configs": {"gate1.yaml": {"start": digest, "end": digest}}}}


def build_decision_study(work: Path, real_repo: Path, *, counts: dict | None = None, lower: dict | None = None, wrong=(),
                         rounds=(), exit_name: str | None = None, files: dict | None = None, counts_dirty: bool = False,
                         final_dirty: bool = False, rules: bool = True) -> SimpleNamespace:
    """A study up to stage 09's door. `counts`: shift -> (F, U, I) or counts_file's keywords. `wrong`: first_ids keyword
    dicts naming round 1's mislabelled rows. `rounds`: the shift of each tie-break round that ran. `exit_name`: the kill
    criterion 2 exit committed after the pin. `files`: counts-store JSON files that replace the invented ones."""
    from amon.cascade.handcheck_config import load_handcheck_config
    from amon.config import load_yaml

    real_repo = Path(real_repo)
    spec = {s: (v if isinstance(v, dict) else dict(zip("FUI", v))) for s, v in (counts or PASS_ALL).items()}
    made = {s: counts_file(s, **spec[s]) for s in SHIFTS}
    extra = {"condition_a.json": condition_a_file(lower or RIGHT_ON), **{f"counts_{s}.json": made[s] for s in SHIFTS},
             "categories.json": {"label": "invented; descriptive", "llm_miss_share_low_recall_strata": 0.25},
             "manifest.json": counts_manifest(counts_dirty), **(files or {})}
    base = syn.build_study(work, real_repo, load_handcheck_config(real_repo / "configs" / "handcheck.yaml"),
                           {s: tuple(made[s][k] for k in "FUI") for s in SHIFTS}, extra_counts=extra)
    repo = base.repo
    syn.amend(repo, "2026-12-16-step06-pool-a.md", "# Sandbox pool A\n\nA1 in pool = 20000\nA2 in pool = 877\nA2 out of pool = 449\nA = 20877\n")
    syn.amend(repo, "2026-12-16-step06.md", "# Sandbox step 06 rules\n")
    study = SimpleNamespace(repo=repo, data=base.data, hand=base.hand, hand_cfg=base.cfg, base=base,
                            gate=load_yaml(real_repo / "configs" / "gate1.yaml"))
    ids = set()
    for spec_ids in wrong:
        ids |= syn.first_ids(base.hand, 1, **{"part": "memo", "stratum": "F", "shift": None, **spec_ids})
    syn.write_labels(base.hand, 1, base.cfg, repo, syn.mislabel_policy(wrong=ids))
    facts = pin_blind(base, 1)
    for n, shift in enumerate(rounds, start=2):
        syn.draw_round(base, n, shift)
        syn.write_labels(base.hand, n, base.cfg, repo, syn.mislabel_policy())
        facts = pin_blind(base, n)
    if exit_name:
        syn.amend(repo, f"2026-12-22-{exit_name}.md", f"# Sandbox {exit_name}\n")
    hashes = write_final(base, facts, 1 + len(rounds), dirty=final_dirty)
    for name in ("gate1.yaml", "gate1_counts.yaml", "handcheck.yaml"):
        shutil.copy(real_repo / "configs" / name, repo / "configs" / name)
    set_config(study, (real_repo / CONFIG).read_text(), {**hashes, "sha256": "TBD", "commit": "TBD"})
    if rules:
        from amon.cascade.decision_amend import rules09_draft

        syn.amend(repo, "2026-12-22-step09.md", rules09_draft(study.cfg, "2026-12-22"))
    return study


def set_config(study, text: str, values: dict) -> None:
    """Commit the sandbox's own copy of gate1_decision.yaml with `values` in place, and load it."""
    for key, value in values.items():
        text, n = re.subn(rf"^(  {key}: ).*$", rf"\g<1>{value}", text, flags=re.M)
        if n != 1:
            raise ValueError(f"{key} is on {n} lines of the sandbox config")
    syn.commit_file(study.repo, CONFIG, text)
    study.cfg = load_decision_config(study.repo / CONFIG)
    study.paths = decision_paths(study.cfg, study.data, study.repo, study.hand)


def approve09(study, text: str = '{"stage": "rehearse", "pass": true}\n') -> None:
    """What the commit after STOP CC does, in the sandbox."""
    from amon.provenance import sha256_file

    report = study.paths.reports_dir / "rehearsal.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text)
    head = syn.git(study.repo, "rev-parse", "HEAD").strip()
    set_config(study, (study.repo / CONFIG).read_text(), {"sha256": sha256_file(report), "commit": head})


def pin_blind(base, k: int) -> dict:
    """blind<k> from step 08's compute_record, its hash list, and the pin from step 08's draft."""
    from amon.cascade.counts_store import load_counts
    from amon.cascade.score_amend import blind_draft
    from amon.cascade.score_stage import compute_record

    files, facts = compute_record(repo=base.repo, cfg=base.cfg, paths=base.paths, k=k,
                                  counts=load_counts(base.hand.counts_store, repo=base.repo))
    root = base.paths.blind_dir(k)
    for name, data in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(data)
    digest = write_hash_list(root)
    syn.amend(base.repo, f"2026-12-21-step08-blind{k}.md", blind_draft(k, digest, facts["result"]["answer"], "d" * 40, facts["inputs"]))
    return facts


def write_final(base, facts: dict, k: int, *, dirty: bool = False) -> dict:
    """Step 08's final store from its own results_payload. Returns the two hashes gate1_decision.yaml names."""
    from amon.cascade.handcheck_labels import pinned_record
    from amon.cascade.score_report import exit_amendment, results_payload
    from amon.cascade.score_seal import FINAL_CHECKS
    from amon.provenance import sha256_file

    pins = []
    for j in range(1, k + 1):
        found = pinned_record(j, repo=base.repo, cfg=base.cfg, paths=base.hand)
        pins.append({"k": j, "pin_path": found["pin_path"], "pin_commit": found["pin_commit"],
                     "sha256_txt": sha256_file(base.paths.blind_dir(j) / "sha256.txt")})
    fires = facts["result"]["kill_criterion_2"]["fires"]
    payload = results_payload(facts["result"], facts["counts_json"], facts["inputs"], pins,
                              exit_amendment(base.repo, base.cfg) if fires else None)
    final = base.paths.final
    (final / "checks").mkdir(parents=True)
    (final / "results.json").write_bytes(json_bytes(payload))
    (final / "checks" / "verify.json").write_bytes(json_bytes(
        {"pass": True, "checks": [{"check": i, "name": n, "pass": True, "problems": []} for i, n in enumerate(FINAL_CHECKS, 1)]}))
    (final / "manifest.json").write_bytes(json_bytes({"code": {"commit": "e" * 40, "dirty": dirty}}))
    return {"sha256_txt": write_hash_list(final), "results_json": sha256_file(final / "results.json")}


def rewrite_final(study, name: str, change) -> None:
    """Edit one JSON file of the final store, rewrite its hash list and name the new hashes in the sandbox's config: a
    store that is whole on its own terms and differs from the pinned record."""
    import json

    from amon.provenance import sha256_file

    path = study.paths.final / name
    payload = json.loads(path.read_text())
    change(payload)
    path.write_bytes(json_bytes(payload))
    digest = write_hash_list(study.paths.final)
    set_config(study, (study.repo / CONFIG).read_text(),
               {"sha256_txt": digest, "results_json": sha256_file(study.paths.final / "results.json")})
