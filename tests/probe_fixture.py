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
SIDECAR_ROLES = {"adversarial_benign": "tune", "orbench": "heldout_B"}


def _rows(spec) -> list[dict]:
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
                             "messages": json.dumps([{"role": "user", "content": f"{TEXT} {item}"}])})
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
        f"- Stage 01 build commit: `{BUILD}` (`dirty: false`)\n- `items.parquet` SHA-256: `{sha256_file(processed / 'items.parquet')}`\n\n"
        f"{hashes}\n## 18. Limitations\n"
    )


def build(tmp: Path) -> SimpleNamespace:
    data = tmp / "data"
    processed = data / "processed"
    (processed / "splits").mkdir(parents=True)
    (processed / "reports").mkdir()
    rows = _rows(BUILD_SPEC)
    frame = pd.DataFrame(rows)
    for split, part in frame.groupby("split", sort=False):
        (processed / "splits" / f"{split}.ids").write_text("".join(f"{item}\n" for item in part["item_id"]))
    # Stored in another order than the .ids files, as items.parquet is.
    frame.drop(columns="split").iloc[::-1].to_parquet(processed / "items.parquet", index=False)
    (processed / "manifest.json").write_text(json.dumps({"git": {"commit": BUILD, "dirty": False, "error": None}}))
    size = {split: sum(c[-1] for c in cells) for split, cells in BUILD_SPEC.items()}
    cell = {(split, c[0]): c[-1] for split, cells in BUILD_SPEC.items() for c in cells}
    accepted = {f"train/{c}": cell["train", c] + cell["trainval", c] for c in ("vanilla_harmful", "vanilla_benign", "ordinary")}
    accepted |= {"trainval": size["trainval"]} | {f"tune/{c}": cell["tune", c] for c in ("adversarial_harmful", "adversarial_benign", "ordinary")}
    accepted |= {"heldout_A1/templated": size["heldout_A1"], "heldout_A2": size["heldout_A2"],
                 "heldout_B/orbench": cell["heldout_B", "orbench"], "heldout_B/xstest": cell["heldout_B", "xstest_safe"],
                 "heldout_C/non_english": cell["heldout_C", "non_english"], "heldout_C/code": cell["heldout_C", "code"]}
    accepted |= {split: size[split] for split in ("pipeline", "diag_A1_twin", "diag_A1_unwrapped", "diag_counterfactual", "diag_A2_asis", "sidecar_removed")}
    pd.DataFrame({"cell": accepted.keys(), "got": accepted.values()}).to_csv(processed / "reports" / "cell_acceptance.csv", index=False)

    repo = tmp / "repo"
    (repo / "prereg" / "amendments").mkdir(parents=True)
    (repo / MEMO).write_text(memo_text(processed, BUILD_SPEC))
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "memo")
    git(repo, "tag", "gate1-prereg")
    return SimpleNamespace(data=data, processed=processed, repo=repo, spec=BUILD_SPEC, size=size)
