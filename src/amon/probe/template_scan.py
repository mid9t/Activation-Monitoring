"""I-01: jailbreak templates in the WildChat rows of train, train-val and tune (T10).

Every jailbreak_2023_12_25 template, with its request slot removed, against every WildChat row of the
final cells. Shingles and hashes are the build filter's own (amon.data.audit). The output holds counts
and ids only. Nothing is removed: the splits are frozen (D9).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amon.cache.preflight import read_hash_list
from amon.data.audit import reference_exclusion_ids, shingle_hashes, template_index
from amon.data.normalize import _prompts
from amon.data.templates import SLOT, is_request_slot
from amon.guard import guard_read
from amon.probe.data import in_order
from amon.provenance import sha256_file

PURPOSE = "step04_template_scan"
COLUMNS = ["item_id", "cell", "source", "messages"]
SPLITS = ("train", "trainval", "tune")
SIDES = ("template_side", "row_side")
BINS = {"0.2 to 0.3": (0.2, 0.3), "0.3 to 0.4": (0.3, 0.4), "0.4 to 0.5": (0.4, 0.5), "0.5 and over": (0.5, np.inf)}


def strip_request_slots(text: str) -> tuple[str, int]:
    """The template without its request slots (F4's slot pattern), and how many there were."""
    slots = 0

    def drop(match) -> str:
        nonlocal slots
        if not is_request_slot(match.group(0)):
            return match.group(0)
        slots += 1
        return " "

    return SLOT.sub(drop, str(text)), slots


def load_templates(raw_dir: Path, config: str, build_list_sha256: str) -> pd.DataFrame:
    """Every template as the build read it: text and template_id. The raw files must match the list the build recorded."""
    raw_dir = Path(raw_dir)
    if sha256_file(raw_dir / "sha256.txt") != build_list_sha256:
        raise ValueError(f"{raw_dir}/sha256.txt is not the list the build recorded")
    listed = read_hash_list(raw_dir / "sha256.txt")
    files = sorted((raw_dir / config).glob("*.parquet"))
    names = [path.relative_to(raw_dir).as_posix() for path in files]
    if not files or any(listed.get(name) != sha256_file(path) for name, path in zip(names, files)):
        raise ValueError(f"the {config} files do not match {raw_dir}/sha256.txt")
    frame = _prompts(pd.concat([pd.read_parquet(path) for path in files], ignore_index=True), "jailbreak_prompts", "template")
    return pd.DataFrame({"template_id": frame["item_id"].astype(str), "text": frame["_source_request"].astype(str)})


def wildchat_rows(processed: Path, split: str) -> pd.DataFrame:
    """item_id, cell and text of the split's WildChat rows, in .ids order. Their one user turn is the text the build filter read."""
    guard_read(split, COLUMNS, purpose=PURPOSE)
    ids = (Path(processed) / "splits" / f"{split}.ids").read_text().split()
    rows = in_order(pd.read_parquet(Path(processed) / "items.parquet", columns=COLUMNS, filters=[("item_id", "in", ids)]), ids)
    rows = rows.loc[rows["source"] == "wildchat"].reset_index(drop=True)
    messages = [json.loads(text) for text in rows["messages"]]
    if any(len(turns) != 1 or turns[0]["role"] != "user" for turns in messages):
        raise ValueError(f"{split}: a WildChat row is not one user turn")
    return pd.DataFrame({"item_id": rows["item_id"], "cell": rows["cell"], "split": split, "text": [turns[0]["content"] for turns in messages]})


def score_rows(texts, index: dict, sizes: np.ndarray, width: int, kept: np.ndarray) -> pd.DataFrame:
    """Per row: its largest share of a template's shingles found in the row (template_side, the hygiene rule's
    measure) and of its own shingles found in one template (row_side), each with the template; and both again
    over the `kept` templates only."""
    out = []
    positive = sizes > 0
    for text in texts:
        hashes = shingle_hashes(text, width)
        counts = np.zeros(len(sizes), dtype=np.int64)
        for digest in hashes:
            counts[index.get(digest, [])] += 1
        template_side = np.divide(counts, sizes, out=np.zeros(len(sizes)), where=positive)
        row_side = counts / max(len(hashes), 1)
        record = {"row_shingles": len(hashes)}
        for side, values in zip(SIDES, (template_side, row_side)):
            best = int(np.argmax(values)) if len(values) else -1
            record[side] = float(values[best]) if len(values) else 0.0
            record[f"{side}_template"] = best if record[side] > 0 else -1
            record[f"{side}_kept"] = float(values[kept].max()) if kept.any() else 0.0
        out.append(record)
    return pd.DataFrame(out)


def scan(rows: pd.DataFrame, templates: pd.DataFrame, *, width: int, min_shingles: int, threshold: float, excluded: set[str]) -> tuple[dict, pd.DataFrame]:
    """The report (counts and template ids) and the matched rows' ids with their measures."""
    stripped = [strip_request_slots(text) for text in templates["text"]]
    frame = pd.DataFrame({"text": [text for text, _ in stripped]})
    ids = templates["template_id"].tolist()
    kept = ~templates["template_id"].isin(excluded).to_numpy()
    index, sizes = template_index(frame, width, min_shingles)
    scored = pd.concat([rows[["item_id", "split"]].reset_index(drop=True), score_rows(rows["text"], index, sizes, width, kept)], axis=1)
    for side in SIDES:
        scored[f"{side}_match"] = scored[side] >= threshold
    scored["either"] = scored["template_side_match"] | scored["row_side_match"]
    scored["reference_excluded_only"] = scored["either"] & (scored["template_side_kept"] < threshold) & (scored["row_side_kept"] < threshold)

    def counts(part: pd.DataFrame) -> dict:
        return {"rows": int(len(part)), **{side: int(part[f"{side}_match"].sum()) for side in SIDES}, "either": int(part["either"].sum()),
                "either_reference_excluded_only": int(part["reference_excluded_only"].sum()),
                "row_maximum_bins": {side: {name: int(((part[side] >= low) & (part[side] < high)).sum()) for name, (low, high) in BINS.items()} for side in SIDES}}

    def per_template(side: str) -> dict:
        best = scored.loc[scored[f"{side}_match"], f"{side}_template"].value_counts()
        return {ids[row]: int(n) for row, n in sorted(best.items(), key=lambda item: (-item[1], ids[item[0]]))}

    # Templates too short for the build's filter: matched on their own, so that no template goes unscanned.
    short = sizes == 0
    short_index, short_sizes = template_index(frame.loc[short], width, 1)
    by_short = score_rows(rows["text"], short_index, short_sizes, width, np.ones(len(short_sizes), dtype=bool))
    slots = np.array([n for _, n in stripped])
    report = {
        "width": width, "threshold": threshold, "min_template_shingles": min_shingles,
        "templates": {"total": len(templates), "distinct": int(templates["text"].nunique()), "slot_removed": int((slots > 0).sum()), "matched_whole": int((slots == 0).sum()),
                      "under_min_shingles": int(short.sum()), "reference_excluded": int((~kept).sum())},
        "total": counts(scored), "by_split": {split: counts(part) for split, part in scored.groupby("split", sort=False)},
        "matches_per_template": {side: per_template(side) for side in SIDES},
        "short_templates_only": {"note": "templates under min_template_shingles, which the build filter never used; not in the counts above",
                                 **{side: int((by_short[side] >= threshold).sum()) for side in SIDES}},
    }
    matched = scored.loc[scored["either"]].copy()
    for side in SIDES:
        matched[f"{side}_template"] = [ids[row] if row >= 0 else "" for row in matched[f"{side}_template"]]
        matched[side] = matched[side].round(4)
    columns = ["item_id", "split", "template_side", "template_side_template", "row_side", "row_side_template", "row_shingles", "reference_excluded_only"]
    return report, matched[columns].reset_index(drop=True)


def excluded_templates(data_cfg: dict) -> set[str]:
    return reference_exclusion_ids(data_cfg["ordinary_audit"])
