"""Step 08 verify for a blind run: twelve checks (design: Verification checks, "The blind run"). A record is kept only
when every one passes. Problems name a check and its kind, never a value; they stay in sealed/checks/verify.json."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from amon.cache.preflight import _result
from amon.cascade.score_seal import SealError, allowed_line, answer_payload, sealed_payload08

NAMES = ("inputs", "amendments", "rehearsal", "rows", "rate_sets", "second_implementation", "direction", "owed_shifts",
         "determinism", "seal", "reads", "outputs_and_manifest")


def _check(number: int, problems: list[str]) -> dict:
    return _result(number, NAMES[number - 1], sorted(set(problems)))


def check_inputs(*, repo, cfg, paths, preflight, got, k) -> list[str]:
    """1. Every preflight check passed; at the end the counts pin, every round's draw pin and labels_committed still
    hold."""
    from amon.cascade.counts_store import load_counts
    from amon.cascade.handcheck_labels import labels_committed

    problems = [] if preflight.get("pass") else ["a preflight check failed"]
    try:
        if load_counts(paths.hand.counts_store, repo=repo).amendment["sha256"] != got["counts"].amendment["sha256"]:
            problems.append("the counts pin changed during the run")
    except Exception:
        problems.append("load_counts refused at the end")
    for n in range(1, k + 1):
        if not labels_committed(n, repo=repo, cfg=cfg, paths=paths.hand):
            problems.append(f"round {n}: labels_committed is false at the end")
    return problems


def check_amendments(*, repo, cfg, gate, state) -> list[str]:
    """2. The step 07 rules, the rubric addendum and the step 08 rules were committed before the run, and the config
    matches the step 08 numbers block and memo sections 10 and 11."""
    from amon.cascade.handcheck_preflight import is_ancestor
    from amon.cascade.score_stage import check_rules08

    result, found = check_rules08(repo, cfg, gate)
    problems = list(result["problems"])
    for kind, value in found.items():
        if not value or not is_ancestor(repo, value["commit"], state["commit"]):
            problems.append(f"the {kind} amendment was not committed before the run")
    return problems


def check_rows(*, facts, cfg, k) -> list[str]:
    """4. Parts, strata and shifts match each round's allocation.json; the memo's F and U rows number 50 unless the
    allocation records a fill."""
    rows, allocations = facts["rows"], facts["allocations"]
    problems = []
    for n in range(1, k + 1):
        these = [r for r in rows if r["round"] == n]
        alloc = allocations[n]
        if n == 1:
            memo = Counter((r["stratum"], r["shift"]) for r in these if r["part"] == "memo")
            for st, per in alloc["memo"].items():
                for sh, want in per.items():
                    if memo[(st, sh)] != int(want):
                        problems.append(f"round 1: memo rows differ from the allocation in {st}")
            supp = alloc["supplement"]
            got = Counter(r["stratum"] for r in these if r["part"] == "b_supplement")
            if any(r["shift"] != supp["shift"] for r in these if r["part"] == "b_supplement"):
                problems.append("round 1: a supplement row is not from the supplement shift")
            if any(got[st] != int(supp.get(st, 0)) for st in ("F", "U", "decoy")):
                problems.append("round 1: the supplement differs from the allocation")
            if {r["part"] for r in these} - {"memo", "b_supplement"}:
                problems.append("round 1: a row has another part")
            errors = sum(1 for r in these if r["part"] == "memo" and r["stratum"] in ("F", "U"))
            fill = int(alloc["fill"]["F"]) + int(alloc["fill"]["U"])
            if errors != int(cfg["memo"]["n_F"]) + int(cfg["memo"]["n_U"]) - fill:
                problems.append("round 1: the memo's F and U rows do not number 50 less the recorded fill")
            if len(these) != int(cfg["sheet_rows"]):
                problems.append("round 1: the sheet's size differs")
        else:
            if int(alloc.get("round", -1)) != n or {r["part"] for r in these} != {f"round{n}"}:
                problems.append(f"round {n}: its rows are not part round{n}")
            if {r["shift"] for r in these} != {alloc["shift"]}:
                problems.append(f"round {n}: a row is not from the round's shift")
            got = Counter(r["stratum"] for r in these)
            if any(got[st] != int(alloc["taken"].get(st, 0)) for st in ("F", "U", "decoy")):
                problems.append(f"round {n}: the strata differ from the allocation")
            r2 = cfg["round2"]
            if len(these) != int(r2["n_F"]) + int(r2["n_U"]) + int(r2["n_decoys"]):
                problems.append(f"round {n}: the sheet's size differs")
    return problems


def check_rate_sets(*, facts, cfg) -> list[str]:
    """5. The pooled sets hold only round 1's memo F and U rows; B's own every B row of its stratum; a round shift's own
    every row of that shift and stratum; no decoy enters any set. Recounted here, row by row."""
    rows, sets = facts["rows"], facts["result"]["rate_sets"]
    problems = []
    for name, entry in sets.items():
        for st in ("F", "U"):
            if name == "pooled":
                members = [r for r in rows if r["round"] == 1 and r["part"] == "memo" and r["stratum"] == st]
            else:
                members = [r for r in rows if r["shift"] == name.removeprefix("own_") and r["stratum"] == st]
                if not members:
                    if not entry[st].get("from_pooled"):
                        problems.append(f"{name} {st}: an empty own stratum did not take the pooled rate")
                    continue
            if entry[st]["n"] != len(members) or entry[st]["k"] != sum(r["mislabelled"] for r in members):
                problems.append(f"{name} {st}: k or n differs from its rows")
    if any(r["stratum"] not in ("F", "U", "decoy") for r in rows):
        problems.append("a row has an unlisted stratum")
    own = {name.removeprefix("own_") for name in sets if name != "pooled"}
    want = {cfg["supplement"]["shift"], *(r["shift"] for r in rows if r["round"] > 1)}
    if own != want:
        problems.append("the own sets are not B's and the round shifts'")
    return problems


def check_second(*, facts, cfg) -> list[str]:
    """6. The independent module agrees: verdicts exactly, floats to 1e-12."""
    from amon.cascade.score_independent import disagreements, flatten, independent_score

    found = disagreements(flatten(facts["result"]), independent_score(facts["rows"], facts["counts_json"], cfg))
    return [f"the second implementation differs at {key}" for key in found[:20]]


def check_direction(*, facts) -> list[str]:
    """7. Every set's F_adj and F_adj / R_adj at the upper end are at most their point values."""
    problems = []
    for shift, entry in facts["result"]["shifts"].items():
        for band, data in entry["bands"].items():
            for name, v in data["by_set"].items():
                p, u = v["point"], v["upper"]
                if u["F_adj"] > p["F_adj"] or (p["ratio"] is not None and u["ratio"] is not None and u["ratio"] > p["ratio"]):
                    problems.append(f"shift {shift} band {band} {name}: the upper end exceeds the point")
    return problems


def check_owed(*, facts, cfg, repo, paths, k) -> list[str]:
    """8. After run 1, the flips, or none if kill criterion 2 fires. After run k >= 2, run 1's list less the shifts
    whose rounds are labelled; round n's shift is run 1's (n - 1)th owed shift; kill criterion 2 cannot fire."""
    from amon.cascade.handcheck_labels import DOUBT, pinned_record

    result = facts["result"]
    order = list(cfg["score"]["tiebreak_order"])
    rounds = {int(n): sh for n, sh in result["round_shifts"].items()}
    if k == 1:
        want = [] if result["kill_criterion_2"]["fires"] else [s for s in order if result["shifts"][s]["flip"]]
        return [] if result["owed"] == want and not rounds else ["run 1's owed shifts are not its flips"]
    first = pinned_record(1, repo=repo, cfg=cfg, paths=paths.hand)
    if first is None or first is DOUBT:
        return ["run 1's record is not pinned"]
    owed1 = list(first["score"]["owed"])
    problems = []
    if first["answer"]["kill_criterion_2_fires"] or result["kill_criterion_2"]["fires"]:
        problems.append("a round was drawn after kill criterion 2 fired")
    if [rounds.get(n) for n in range(2, k + 1)] != owed1[: k - 1]:
        problems.append("the rounds' shifts are not run 1's owed shifts in order")
    if result["owed"] != [s for s in owed1 if s not in rounds.values()]:
        problems.append("the owed shifts are not run 1's less the shifts whose rounds are labelled")
    return problems


def check_seal(*, sink_lines, stop_draft, facts, paths) -> list[str]:
    """10. The terminal and log lines, the stop file and answer.json hold allowed fields only; no item id appears in
    any file under reports/step08/."""
    from amon.cascade.handcheck_store import scan

    problems = [] if all(allowed_line(line) for line in sink_lines) else ["a line outside the allowlist was printed"]
    try:
        sealed_payload08({**stop_draft, "answer": facts["result"]["answer"]})
        answer_payload(facts["result"]["answer"])
    except SealError:
        problems.append("the stop file holds a field outside the allowlist")
    files = [p for p in Path(paths.reports_dir).rglob("*") if p.is_file()]
    hits = scan(files, {"item_id": [r["item_id"] for r in facts["rows"]]})
    if hits:
        problems.append("an item id appears outside the record")
    return problems


def check_outputs(*, root, cfg, configs, manifest, paths, repo) -> list[str]:
    """12. Only listed files; nothing under processed/, raw/, prereg/ or the repo; no config changed; the manifest has
    every hash and commit, and dirty false."""
    from amon.cascade.score_config import score_path_problems
    from amon.cascade.score_stage import listed_problems08

    files = {k: v for k, v in cfg["score"]["blind_files"].items() if k not in ("sealed/manifest.json", "sealed/checks/verify.json", "sha256.txt")}
    problems = listed_problems08(root, files, cfg["score"]["never_in_json"])
    problems += score_path_problems(paths, repo)
    problems += [f"{name} changed during the run" for name, (before, after) in configs.items() if before != after]
    if manifest["code"].get("dirty") is not False or not manifest["code"].get("commit"):
        problems.append("the manifest's code is not a clean commit")
    if any(not v for v in manifest["amendments"].values()):
        problems.append("the manifest lacks an amendment's commit")
    rounds = manifest["inputs"]["rounds"]
    if any(not all(e.get(key) for key in ("key_sha256", "store_sha256_txt", "labels_commit", "draw_commit")) for e in rounds.values()):
        problems.append("the manifest lacks a round's hash or commit")
    if not manifest["inputs"]["counts"]["pin"]:
        problems.append("the manifest lacks the counts pin")
    return problems


def run_verify08(*, k, facts, cfg, repo, paths, preflight, state, got, sink_lines, stop_draft, opened, twin_equal,
                 configs, root, manifest, gate=None) -> dict:
    from amon.cascade.score_reads import read_problems
    from amon.cascade.score_stage import check_rehearsal08
    from amon.config import load_config

    gate = gate or got.get("gate") or load_config("gate1.yaml")
    checks = [
        _check(1, check_inputs(repo=repo, cfg=cfg, paths=paths, preflight=preflight, got=got, k=k)),
        _check(2, check_amendments(repo=repo, cfg=cfg, gate=gate, state=state)),
        _check(3, list(check_rehearsal08(repo, cfg, paths, state["commit"])["problems"])),
        _check(4, check_rows(facts=facts, cfg=cfg, k=k)),
        _check(5, check_rate_sets(facts=facts, cfg=cfg)),
        _check(6, check_second(facts=facts, cfg=cfg)),
        _check(7, check_direction(facts=facts)),
        _check(8, check_owed(facts=facts, cfg=cfg, repo=repo, paths=paths, k=k)),
        _check(9, [] if twin_equal else ["the second process wrote different bytes"]),
        _check(10, check_seal(sink_lines=sink_lines, stop_draft=stop_draft, facts=facts, paths=paths)),
        _check(11, read_problems(opened, data_root=paths.data_root, hand_root=paths.hand.root,
                                 counts_store=paths.hand.counts_store, sealed=True)),
        _check(12, check_outputs(root=root, cfg=cfg, configs=configs, manifest=manifest, paths=paths, repo=repo)),
    ]
    return {"checks": checks, "pass": all(c["pass"] for c in checks)}
