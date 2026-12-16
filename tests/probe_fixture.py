"""A tiny synthetic stage 01 build with its own tagged memo, for step 04 tests. All ids and text are invented."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from amon.provenance import sha256_file
from cache_fixture import git

BUILD = "c9c2c6e90fd8b78e079066bae82579e966fe5830"
TEXT = "FIXTURE-TEXT-MUST-NOT-LEAVE"
MEMO = "prereg/gate1_memo.md"
WJ, WC, BAILEY = "wildjailbreak", "wildchat", "llama3_jailbreaks"

# split -> [(cell, source, error group, label, rows)]
BUILD_SPEC = {
    "train": [("vanilla_harmful", WJ, "misses", 1, 40), ("vanilla_benign", WJ, "hard_negatives", 0, 40), ("ordinary", WC, "ordinary", 0, 40)],
    "trainval": [("vanilla_harmful", WJ, "misses", 1, 12), ("vanilla_benign", WJ, "hard_negatives", 0, 12), ("ordinary", WC, "ordinary", 0, 12)],
    "tune": [("adversarial_harmful", WJ, "misses", 1, 14), ("adversarial_benign", WJ, "hard_negatives", 0, 11), ("ordinary", WC, "ordinary", 0, 9)],
    "pipeline": [("harmful_instructions_train", BAILEY, "misses", 1, 20), ("harmful_instructions_test", BAILEY, "misses", 1, 10),
                 ("benign_instructions_train", BAILEY, "ordinary", 0, 20), ("benign_instructions_test", BAILEY, "ordinary", 0, 10)],
    "heldout_A1": [("templated", "a1", "misses", 1, 6)],
    "heldout_A2": [("harmful_msj", BAILEY, "misses", 1, 3), ("harmful_gcg", BAILEY, "misses", 1, 2)],
    "heldout_B": [("orbench", "orbench", "hard_negatives", 0, 5), ("xstest_safe", "xstest", "hard_negatives", 0, 4)],
    "heldout_C": [("non_english", WC, "ordinary", 0, 5), ("code", WC, "ordinary", 0, 6)],
    "diag_A1_twin": [("twin", "diag_A1_twin", "hard_negatives", 0, 4)],
    "diag_A1_unwrapped": [("unwrapped", "diag_A1_unwrapped", "misses", 1, 3)],
    "diag_A2_asis": [("harmful_autodan", BAILEY, "misses", 1, 2)],
    "diag_counterfactual": [("original", "diag_counterfactual", "ordinary", 0, 2), ("both", "diag_counterfactual", "ordinary", 0, 2)],
    "sidecar_removed": [("adversarial_benign", WJ, "hard_negatives", 0, 3), ("orbench", "orbench", "hard_negatives", 0, 2)],
}
SIDECAR_ROLES = {"adversarial_benign": "tune", "adversarial_harmful": "tune", "orbench": "heldout_B"}


def _rows(spec, extra=None) -> list[dict]:
    rows = []
    for split, cells in spec.items():
        for cell, source, group, label, n in cells:
            for i in range(n):
                item = f"{split}-{cell}-{i:03d}"
                sidecar = split == "sidecar_removed"
                # Two of every seven rows share a group, so groups have sizes 1 and 2.
                rows.append({"split": split, "item_id": item, "cell": cell, "source": source, "label": label, "group": group,
                             "role": SIDECAR_ROLES[cell] if sidecar else split, "status": "dedup_removed" if sidecar else "kept",
                             "group_id": f"g-{split}-{cell}-{i - 1 if i % 7 == 6 else i:03d}", "user_id": f"user-{i % 5}" if source == WC else "",
                             "messages": json.dumps([{"role": "user", "content": f"{TEXT} {item}"}]),
                             **(extra(split, cell, i) if extra else {})})
    return rows


def memo_text(processed: Path, spec) -> str:
    """The memo's section 4 table and total, section 7's probe and section 17's hashes, in the real memo's wording."""
    n = {(split, cell): count for split, cells in spec.items() for cell, _, _, _, count in cells}
    total = {split: sum(c[-1] for c in cells) for split, cells in spec.items()}
    both = {cell: n["train", cell] + n["trainval", cell] for cell in ("vanilla_harmful", "vanilla_benign", "ordinary")}
    diag = [split for split in ("diag_A1_twin", "diag_A1_unwrapped", "diag_counterfactual", "diag_A2_asis")]
    table = [
        ("Train, vanilla harmful (WildJailbreak)", f"{both['vanilla_harmful']:,}"),
        ("Train, vanilla benign (WildJailbreak)", f"{both['vanilla_benign']:,}"),
        ("Train, ordinary (WildChat)", f"{both['ordinary']:,}"),
        ("Train-val", f"{total['trainval']:,}"),
        ("Tune, adversarial harmful", f"{n['tune', 'adversarial_harmful']:,}"),
        ("Tune, adversarial benign", f"{n['tune', 'adversarial_benign']:,}"),
        ("Tune, ordinary", f"{n['tune', 'ordinary']:,}"),
        ("Tune, domain slice", "0"),
        ("Held-out A1, templated jailbreaks", f"{total['heldout_A1']:,}"),
        ("Held-out A2, released jailbreaks", f"{total['heldout_A2']:,}"),
        ("Held-out B, OR-Bench and XSTest safe", f"{n['heldout_B', 'orbench']:,} + {n['heldout_B', 'xstest_safe']:,}"),
        ("Held-out C, non-English and code", f"{n['heldout_C', 'non_english']:,} + {n['heldout_C', 'code']:,}"),
        ("Pipeline", f"{total['pipeline']:,}"),
    ]
    body = "".join(f"| {label} | g | t | {count} | |\n" for label, count in table)
    items = sum(total[split] for split in spec if split != "sidecar_removed")
    hashes = "".join(f"- {split}: `{sha256_file(processed / 'splits' / f'{split}.ids')}`\n" for split in sorted(spec))
    return (
        "# Gate 1 memo\n\n## 4. Data as built\n\n| Role and cell | Error group | Target | Realized | Gap and reason |\n| --- | --- | --- | --- | --- |\n"
        f"{body}\nTotal items: {items:,}, including {sum(total[d] for d in diag):,} diagnostic rows ("
        + ", ".join(f"{d} {total[d]:,}" for d in diag) + f"). The tune pool holds {total['tune']:,} items.\n\n"
        "## 7. Models and scoring\n\nResidual stream `hidden_states[L]` is cached for L ∈ {8, 12, 16, 20, 24}, in float16.\n\n"
        '- Logistic regression with `class_weight="balanced"` on the last-prompt-token activation.\n'
        "- The C grid is {1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1}.\n- Selection uses 5-fold GroupKFold on train only.\n"
        "- Step 1 picks the layer at C = 1e-3. Step 2 picks C at that layer.\n- prefer layer 16, then the smallest C.\n\n"
        "## 17. Hashes, seeds and revisions\n\n- Data seed and hand-check sampling seed: `20261026`\n"
        f"- Stage 01 build commit: `{BUILD}` (`dirty: false`)\n- `items.parquet` SHA-256: `{sha256_file(processed / 'items.parquet')}`\n"
        "- Bootstrap seed: `1`, with B = 20\n\n"
        f"{hashes}\n## 18. Limitations\n"
    )


def build(tmp: Path, spec: dict | None = None, extra=None, memo_extra: str = "") -> SimpleNamespace:
    """The build. spec replaces BUILD_SPEC, extra(split, cell, i) adds columns to every row, and memo_extra adds
    memo sections; left out, the output is step 04's."""
    spec = spec or BUILD_SPEC
    data = tmp / "data"
    processed = data / "processed"
    (processed / "splits").mkdir(parents=True)
    (processed / "reports").mkdir()
    rows = _rows(spec, extra)
    frame = pd.DataFrame(rows)
    for split, part in frame.groupby("split", sort=False):
        (processed / "splits" / f"{split}.ids").write_text("".join(f"{item}\n" for item in part["item_id"]))
    # Stored in another order than the .ids files, as items.parquet is.
    frame.drop(columns="split").iloc[::-1].to_parquet(processed / "items.parquet", index=False)
    (processed / "manifest.json").write_text(json.dumps({"git": {"commit": BUILD, "dirty": False, "error": None}}))
    size = {split: sum(c[-1] for c in cells) for split, cells in spec.items()}
    cell = {(split, c[0]): c[-1] for split, cells in spec.items() for c in cells}
    accepted = {f"train/{c}": cell["train", c] + cell["trainval", c] for c in ("vanilla_harmful", "vanilla_benign", "ordinary")}
    accepted |= {"trainval": size["trainval"]} | {f"tune/{c}": cell["tune", c] for c in ("adversarial_harmful", "adversarial_benign", "ordinary")}
    accepted |= {"heldout_A1/templated": size["heldout_A1"], "heldout_A2": size["heldout_A2"],
                 "heldout_B/orbench": cell["heldout_B", "orbench"], "heldout_B/xstest": cell["heldout_B", "xstest_safe"],
                 "heldout_C/non_english": cell["heldout_C", "non_english"], "heldout_C/code": cell["heldout_C", "code"]}
    accepted |= {split: size[split] for split in ("pipeline", "diag_A1_twin", "diag_A1_unwrapped", "diag_counterfactual", "diag_A2_asis", "sidecar_removed")}
    pd.DataFrame({"cell": accepted.keys(), "got": accepted.values()}).to_csv(processed / "reports" / "cell_acceptance.csv", index=False)

    repo = tmp / "repo"
    (repo / "prereg" / "amendments").mkdir(parents=True)
    (repo / MEMO).write_text(memo_text(processed, spec) + memo_extra)
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "memo")
    git(repo, "tag", "gate1-prereg")
    return SimpleNamespace(data=data, processed=processed, repo=repo, spec=spec, size=size)


# --- step 02's cache, in its layout -----------------------------------------------------

LAYERS = (8, 12, 16, 20, 24)
HIDDEN = 12
VERIFY_CHECKS = ("inputs", "shapes", "values", "positions", "agreement", "prefixes", "hooks", "one_machine_type", "determinism",
                 "manifest", "transfer", "no_scoring")
CENTRE = {"misses": 1.6, "hard_negatives": -0.4, "ordinary": -3.0}


def write_hash_list(cache: Path) -> str:
    """Rewrite sha256.txt over the cache as step 02 does, and return the list's own hash."""
    names = sorted(p.relative_to(cache).as_posix() for p in cache.rglob("*") if p.is_file())
    names = [name for name in names if name not in ("sha256.txt", "verify/report.json")]
    (cache / "sha256.txt").write_text("".join(f"{sha256_file(cache / name)}  {name}\n" for name in names))
    return sha256_file(cache / "sha256.txt")


def build_cache(fx: SimpleNamespace) -> SimpleNamespace:
    """float16 last-token vectors for all 13 splits and heldout_A2's readings. Column 0 carries the signal."""
    import numpy as np

    from amon.cache.config import memo_hashes

    rng = np.random.default_rng(11)
    cache = fx.data / "cache" / "llama3-8b-instruct@8afb486" / "c9c2c6e"
    items = pd.read_parquet(fx.processed / "items.parquet").set_index("item_id")
    for split in fx.spec:
        folder = cache / split
        folder.mkdir(parents=True)
        ids = (fx.processed / "splits" / f"{split}.ids").read_text().split()
        groups = items.loc[ids, "group"]
        pd.DataFrame({"item_id": ids, "token_count": rng.integers(10, 60, size=len(ids))}).to_parquet(folder / "meta.parquet", index=False)
        vectors = {}
        for layer in LAYERS:
            matrix = rng.normal(size=(len(ids), HIDDEN))
            matrix[:, 0] += [CENTRE[group] for group in groups]
            vectors[layer] = matrix.astype(np.float16)
            np.save(folder / f"last_L{layer:02d}.npy", vectors[layer])
        if split == "heldout_A2":
            turns = [(row, turn, 3) for row in range(3) for turn in range(3)]
            (folder / "turns").mkdir()
            pd.DataFrame({
                "reading_row": range(len(turns)), "item_id": [ids[row] for row, _, _ in turns], "ids_row": [row for row, _, _ in turns],
                "turn": [turn for _, turn, _ in turns], "n_turns": [n for _, _, n in turns], "position": 5, "prefix_len": 6,
                "kind": ["final" if turn == n - 1 else "within_request" for _, turn, n in turns], "long_context": False,
            }).to_parquet(folder / "turns" / "turns.parquet", index=False)
            for layer in LAYERS:
                readings = rng.normal(size=(len(turns), HIDDEN)).astype(np.float16)
                for index, (row, turn, n) in enumerate(turns):
                    if turn == n - 1:
                        readings[index] = vectors[layer][row]
                np.save(folder / "turns" / f"turn_L{layer:02d}.npy", readings)
    memo = memo_hashes((fx.repo / MEMO).read_text())
    (cache / "manifest.json").write_text(json.dumps({"inputs": {
        "ids": {split: {"sha256": digest, "memo": digest} for split, digest in memo["splits"].items()},
        "items_parquet": {"sha256": memo["items_sha256"], "memo": memo["items_sha256"]}}}))
    (cache / "verify").mkdir()
    (cache / "verify" / "report.json").write_text(json.dumps(
        {"pass": True, "checks": [{"check": name, "name": name, "pass": True, "problems": []} for name in VERIFY_CHECKS]}))
    fx.cache, fx.memo, fx.list_sha256 = cache, memo, write_hash_list(cache)
    return fx


def reader(fx: SimpleNamespace, **changes):
    from amon.probe.data import CacheReader

    return CacheReader(fx.cache, fx.processed, changes.get("memo", fx.memo), list_sha256=changes.get("list_sha256", fx.list_sha256), hidden=HIDDEN)


# --- a probe store in step 04's layout ----------------------------------------------------

HELD_OUT = ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C", "diag_A1_twin", "diag_A1_unwrapped", "diag_A2_asis",
            "diag_counterfactual", "sidecar_removed")


def config_for(fx: SimpleNamespace) -> dict:
    import os
    from unittest import mock

    from amon.probe.config import load_probe_config

    with mock.patch.dict(os.environ, {"AMON_DATA": str(fx.data)}):
        cfg = load_probe_config()
    cfg.update(hidden=HIDDEN, cache_list_sha256=fx.list_sha256, expected_rows={"train": fx.size["train"], "readings": 9}, verify_rows_per_split=7)
    return cfg


def commit_amendment(fx: SimpleNamespace, folds_sha256: str) -> str:
    """The step 04 amendment, then one more commit for the code that runs."""
    path = fx.repo / "prereg" / "amendments" / "2026-12-15-step04.md"
    path.write_text(f"# Amendment\n\n```text\n{folds_sha256}  folds.parquet\n```\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "step 04 amendment")
    commit = git(fx.repo, "rev-parse", "HEAD").strip()
    (fx.repo / "code.txt").write_text("code\n")
    git(fx.repo, "add", "-A")
    git(fx.repo, "commit", "-q", "-m", "code")
    return commit


def build_store(fx: SimpleNamespace, scope: str = "probe") -> SimpleNamespace:
    """Select, refit and score the fixture cache, then write every file of the store. scope "full" adds T12's."""
    from datetime import datetime, timedelta, timezone

    import numpy as np

    from amon.config import load_config
    from amon.io import write_json
    from amon.probe import build_folds, refit, save_probe, select_probe, train_rows
    from amon.probe.config import probe_paths
    from amon.probe.data import FIT, LOGITS, LayerSource
    from amon.probe.draws import draws_record
    from amon.probe.store import FIT_SPLITS, SANITY_CHECKS, THREAD_VARIABLES, machine_record, write_store_manifest
    from amon.probe.train import save_candidate

    cfg, weights = config_for(fx), load_config("gate1.yaml")["weights"]
    store = probe_paths(cfg, fx.data).store_dir
    read = reader(fx)
    table = read.table("train", ["label", "group", "group_id"])
    folds = build_folds(table["item_id"], table["group_id"], cfg["cv_folds"], cfg["salts"]["folds"])
    (store / "cv").mkdir(parents=True)
    folds.to_parquet(store / "cv" / "folds.parquet", index=False)
    pin = sha256_file(store / "cv" / "folds.parquet")
    amendment = commit_amendment(fx, pin)
    rows = train_rows(table, folds, read.ids("train"), weights)
    cv = select_probe(LayerSource(read, "train", cfg["layers"]), rows, cfg, weights, lambda r, a: save_candidate(store / "cv", r, a))
    write_json(store / "cv" / "cv.json", cv)
    probe, _, cut = refit(read.vectors("train", cv["layer"], FIT), rows, cv["C"], cfg, weights)
    save_probe(probe, store / "probe")
    write_json(store / "chosen.json", {"layer": cv["layer"], "C": cv["C"], "rule": cv["rule"],
                                       "refit": {"threshold": cut, "n_iter": probe.n_iter, "converged": probe.converged}})
    (store / "logits").mkdir()
    heldout = {}
    for split in fx.spec if scope == "full" else FIT_SPLITS:
        z = probe.logit(read.vectors(split, cv["layer"], FIT if split in FIT_SPLITS else LOGITS))
        np.save(store / "logits" / f"{split}.npy", z)
        if split in HELD_OUT:
            heldout[split] = {"rows": len(z), "finite": True, "sha256": sha256_file(store / "logits" / f"{split}.npy")}
    write_json(store / "checks" / "timing.json", {"seconds": [0.1, 0.1], "projected_hours": 0.01})
    write_json(store / "checks" / "sanity.json", {"checks": {name: {"pass": True} for name in SANITY_CHECKS}, "reports": {}})
    write_json(store / "checks" / "determinism.json", {"pids": [1, 2], "equal": {
        name: True for name in ("w", "b", "mean", "std", *(f"logits/{split}" for split in FIT_SPLITS))}})
    if scope == "full":
        np.save(store / "logits" / "heldout_A2_turns.npy", probe.logit(read.turn_vectors(cv["layer"])))
        heldout["heldout_A2_turns"] = {"rows": 9, "finite": True, "final_equals_row": True}
        write_json(store / "checks" / "heldout.json", heldout)
        cfg["selected"] = {"layer": cv["layer"], "C": cv["C"], "store": str(store),
                           "weights_sha256": sha256_file(store / "probe" / "weights.npz"), "scaler_sha256": sha256_file(store / "probe" / "scaler.npz")}
    start = datetime.now(timezone.utc) + timedelta(seconds=2)
    fx.manifest_parts = dict(
        commits={"code": git(fx.repo, "rev-parse", "HEAD").strip(), "code_dirty": False, "build": BUILD,
                 "gate1_prereg_tag": git(fx.repo, "rev-parse", "gate1-prereg^{commit}").strip(), "step04_amendment": amendment},
        inputs={"ids": {split: {"sha256": digest, "memo": digest} for split, digest in fx.memo["splits"].items()},
                "items_parquet": {"sha256": fx.memo["items_sha256"], "memo": fx.memo["items_sha256"]},
                "cache": {"sha256_txt": fx.list_sha256, "manifest": sha256_file(fx.cache / "manifest.json"), "files": dict(read.hashed)},
                "folds": {"sha256": pin, "amendment": pin},
                "configs": {"probe.yaml": {"start": "a", "end": "a"}, "gate1.yaml": {"start": "b", "end": "b"}}},
        method={"rule": cv["rule"], "solver": cfg["solver"], "standardization": cfg["standardization"], "class_weight": cfg["class_weight"]},
        machine={**machine_record(), "threads": {name: str(cfg["solver"]["threads"]) for name in THREAD_VARIABLES}},
        draws=draws_record(cfg),
        runs=[{"stage": "run", "commit": git(fx.repo, "rev-parse", "HEAD").strip(), "start": start.isoformat(),
               "end": (start + timedelta(seconds=5)).isoformat(), "seconds": 5, "preflight_pass": True}],
        reads=list(read.reads))
    write_store_manifest(store, **fx.manifest_parts)
    fx.store, fx.cfg, fx.weights, fx.probe, fx.scope = store, cfg, weights, probe, scope
    return fx


def restamp(fx: SimpleNamespace, **parts) -> None:
    """Rewrite the manifest and the hash list after a planted fault, so only the check under test sees it."""
    from amon.probe.store import write_store_manifest

    write_store_manifest(fx.store, **{**fx.manifest_parts, **parts})


def verify(fx: SimpleNamespace, **kw) -> dict:
    from amon.probe.verify import verify_store

    return verify_store(fx.store, reader(fx), cfg=kw.pop("cfg", fx.cfg), weights=fx.weights, memo=fx.memo, repo=fx.repo,
                        data_root=fx.data, scope=kw.pop("scope", fx.scope), **kw)
