"""Stage 04b. I-01: scan WildChat train, train-val and tune for jailbreak templates, request slots removed.

    python scripts/04b_template_scan.py

Writes $AMON_DATA/reports/step04/template_scan.json and template_scan_ids.csv (counts and ids, never text),
then adds the counts to amendment_draft.md. Removes nothing. Run scripts/04_train_probe.py preflight first.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import pandas as pd

from amon.cache.config import MEMO_PATH, forbidden_output, memo_hashes, tagged_file
from amon.cache.preflight import check_split_hashes
from amon.config import load_config, repo_root
from amon.io import write_json
from amon.probe.amendment import write_amendment_draft
from amon.probe.config import load_probe_config, probe_paths
from amon.probe.template_scan import SPLITS, excluded_templates, load_templates, scan, wildchat_rows
from amon.provenance import git_state, require_clean_tree


def main() -> int:
    if not os.environ.get("AMON_DATA"):
        raise SystemExit("set AMON_DATA")
    require_clean_tree()
    cfg, data_cfg = load_probe_config(), load_config("data.yaml")
    paths = probe_paths(cfg)
    if forbidden_output(paths.reports_dir, paths.data_root):
        raise SystemExit(f"output {paths.reports_dir} is protected")
    processed = paths.data_root / "processed"
    memo = memo_hashes(tagged_file(MEMO_PATH))
    inputs = check_split_hashes(processed / "splits", memo["splits"], processed / "items.parquet", memo["items_sha256"])
    if not inputs["pass"]:
        raise SystemExit("; ".join(inputs["problems"]))
    spec = load_config("models.yaml")["datasets"]["jailbreak_prompts"]
    raw = f"raw/jailbreak_prompts/{spec['revision']}"
    recorded = json.loads((processed / "manifest.json").read_text())["inputs"][f"{raw}/sha256.txt"]
    templates = load_templates(paths.data_root / raw, spec["config"], recorded)
    rows = pd.concat([wildchat_rows(processed, split) for split in SPLITS], ignore_index=True)
    want = cfg["expected_rows"]
    found = {"templates": len(templates), "wildchat_train": int(rows["split"].isin(["train", "trainval"]).sum()), "wildchat_tune": int((rows["split"] == "tune").sum())}
    if any(found[key] != want[key] for key in found):
        raise SystemExit(f"counts moved: {found}, expected { {key: want[key] for key in found} }")
    audit = data_cfg["ordinary_audit"]
    report, matched = scan(rows, templates, width=int(data_cfg["dedup"]["minhash_shingle_words"]), min_shingles=int(audit["min_template_shingles"]),
                           threshold=float(audit["template_containment"]), excluded=excluded_templates(data_cfg))
    report["templates"].update(revision=spec["revision"], config=spec["config"])
    report = {"git": git_state(), "timestamp": datetime.now(timezone.utc).isoformat(), "inputs": {"items_sha256": inputs["items_sha256"], f"{raw}/sha256.txt": recorded}, **report}
    write_json(paths.reports_dir / "template_scan.json", report)
    matched.to_csv(paths.reports_dir / "template_scan_ids.csv", index=False)
    print(json.dumps({key: report[key] for key in ("templates", "total", "short_templates_only")}, indent=1))
    print("wrote", write_amendment_draft(repo_root(), paths.reports_dir, cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
