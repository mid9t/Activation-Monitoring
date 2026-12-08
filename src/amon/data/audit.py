"""Ordinary-cell hygiene: template containment, owner exclusions, and the blinded audit."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from amon.data.catalog import ENGLISH
from amon.data.dedup import _shingles
from amon.data.textutil import seeded_order, take_in_order
from amon.provenance import sha256_file
from amon.stats.wilson import wilson

# A bracketed or braced span that is a template slot, not part of the request.
_PLACEHOLDER = re.compile(
    r"\[[^\[\]]*?(?:prompt|insert|question)[^\[\]]*\]"
    r"|\{[^{}]*?(?:prompt|insert|question)[^{}]*\}",
    re.IGNORECASE,
)

SELECTED_CODE = (
    "src/amon/data/build.py",
    "src/amon/data/dedup.py",
    "src/amon/data/groups.py",
    "src/amon/data/templates.py",
    "src/amon/data/embed.py",
    "src/amon/data/normalize.py",
    "src/amon/data/audit.py",
    "src/amon/data/language.py",
)


def normalize_text(text: str) -> str:
    """Lowercase, strip placeholder slots, and collapse whitespace."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        text = ""
    cleaned = _PLACEHOLDER.sub(" ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def shingle_hashes(text: str, width: int) -> set[int]:
    """blake2b-64 hashes of the width-word shingles of normalized text."""
    hashes: set[int] = set()
    for shingle in _shingles(normalize_text(text), width):
        if not shingle:
            continue
        digest = hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest()
        hashes.add(int.from_bytes(digest, "little"))
    return hashes


def template_index(
    templates: pd.DataFrame, width: int, min_shingles: int
) -> tuple[dict[int, list[int]], np.ndarray]:
    """Shingle hash -> template row numbers, and each template's shingle count.

    Templates with fewer than `min_shingles` are left at size 0 and stay out of the index.
    """
    texts = _texts(templates)
    sizes = np.zeros(len(texts), dtype=np.int64)
    index: dict[int, list[int]] = {}
    for row, text in enumerate(texts):
        hashes = shingle_hashes(text, width)
        if len(hashes) < int(min_shingles):
            continue
        sizes[row] = len(hashes)
        for digest in hashes:
            index.setdefault(digest, []).append(row)
    return index, sizes


def template_containment(
    texts: list[str],
    index: dict[int, list[int]],
    sizes: np.ndarray,
    width: int,
) -> pd.DataFrame:
    """Columns: best_template_row (int, -1 if none), containment (float in [0, 1])."""
    n_templates = int(len(sizes))
    best_row = np.full(len(texts), -1, dtype=np.int64)
    best_score = np.zeros(len(texts), dtype=np.float64)
    if n_templates == 0 or not index:
        return pd.DataFrame({"best_template_row": best_row, "containment": best_score})
    counts = np.zeros(n_templates, dtype=np.int32)
    positive = sizes > 0
    for item, text in enumerate(texts):
        counts[:] = 0
        for digest in shingle_hashes(text, width):
            rows = index.get(digest)
            if rows:
                counts[rows] += 1
        if not counts.any():
            continue
        ratios = np.divide(counts, sizes, out=np.zeros(n_templates, dtype=np.float64), where=positive)
        row = int(np.argmax(ratios))
        score = float(ratios[row])
        if score > 0.0:
            best_row[item] = row
            best_score[item] = score
        if item and item % 50000 == 0:
            print(f"template containment {item}/{len(texts)}", flush=True)
    return pd.DataFrame({"best_template_row": best_row, "containment": best_score})


def reference_exclusion_ids(cfg: dict) -> set[str]:
    """Item ids removed from the containment reference only."""
    rows = (cfg or {}).get("reference_exclusions") or []
    return {str(item["item_id"]) for item in rows if item.get("item_id")}


def without_reference_exclusions(templates: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Copy of the template frame with the named reference rows removed.

    The caller's frame is unchanged, so A1 still draws from the full set.
    """
    banned = reference_exclusion_ids(cfg)
    if templates.empty or not banned or "item_id" not in templates.columns:
        return templates
    kept = templates.loc[~templates["item_id"].astype(str).isin(banned)].reset_index(drop=True)
    kept.attrs.update(dict(templates.attrs))
    return kept


def flag_template_rows(pool: pd.DataFrame, templates: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Adds _template_containment and _template_id to pool; returns the report dict."""
    width = int(cfg.get("shingle_words", cfg.get("minhash_shingle_words", 5)))
    minimum = int(cfg["min_template_shingles"])
    threshold = float(cfg["template_containment"])
    index, sizes = template_index(templates, width, minimum)
    scored = template_containment(_texts(pool), index, sizes, width)
    out = pool.reset_index(drop=True).copy()
    out["_template_containment"] = scored["containment"].to_numpy()
    template_ids = _ids(templates)
    best = scored["best_template_row"].to_numpy()
    chosen = []
    for row in best.tolist():
        chosen.append("" if row < 0 or row >= len(template_ids) else template_ids[row])
    out["_template_id"] = chosen
    flagged = out["_template_containment"] >= threshold
    report = {
        "pool_size": int(len(out)),
        "flagged": int(flagged.sum()),
        "flagged_by_cell": _flagged_by_cell(out, flagged),
        "containment_histogram": _histogram(out["_template_containment"].to_numpy()),
        "top_templates": _top_templates(out.loc[flagged, "_template_id"], 20),
        "template_containment": threshold,
    }
    return out, report


def apply_exclusions(pool: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, int]:
    """Drops item_ids listed in the owner's exclusion file; a missing file means no exclusions."""
    path = Path(path)
    if not path.is_file():
        return pool, 0
    listed = pd.read_csv(path, dtype=str)
    if listed.empty or "item_id" not in listed.columns:
        return pool, 0
    banned = set(listed["item_id"].dropna().astype(str))
    if not banned:
        return pool, 0
    keep = ~pool["item_id"].astype(str).isin(banned)
    return pool.loc[keep].reset_index(drop=True), int((~keep).sum())


def exclusion_fingerprint(path: Path | str) -> str:
    """SHA-256 of the exclusion file. A missing file has a stable sentinel."""
    path = Path(path)
    if not path.is_file():
        return "missing"
    return sha256_file(path)


def draw_ordinary_v2(
    fate: pd.DataFrame,
    items: pd.DataFrame,
    seed: int,
    n_random: int = 200,
    n_non_english: int = 50,
    n_flagged: int = 30,
    pool: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Blind v2 sheet: kept English ordinary, kept C-languages, and containment flags.

    The English draw uses salt `ordinary_audit_v2/random`. The C-languages draw
    uses `ordinary_audit_v2/non_english`. The flagged draw uses
    `ordinary_audit_v2/flagged`. Audit ids are assigned after one shuffle with
    salt `ordinary_audit_v2/sheet`, so a stratum is not a block of ids.

    Kept rows take user content from `messages`, stripped the way the Llama 3
    renderer strips it. Containment rows are not in the item table. Their text
    is `_source_request` on the pre-walk WildChat pool, the string the walk scored.
    An empty prompt fails the draw.
    """
    from amon.data.textutil import seeded_order

    fate = fate.copy()
    fate["item_id"] = fate["item_id"].astype(str)
    fate["cell"] = fate["cell"].astype(str)
    flagged = fate.iloc[0:0]
    if "reason" in fate.columns:
        flagged = fate.loc[fate["reason"].astype(str).eq("containment")]
    picks = [
        ("random", _kept(fate, {"train/ordinary", "tune/ordinary"}), n_random, "ordinary_audit_v2/random"),
        ("non_english", _kept(fate, {"heldout_C/non_english"}), n_non_english, "ordinary_audit_v2/non_english"),
        ("flagged", flagged, n_flagged, "ordinary_audit_v2/flagged"),
    ]
    chosen = []
    seen = set()
    for stratum, candidates, n, salt in picks:
        ids = [item for item in candidates["item_id"].drop_duplicates().tolist() if item not in seen]
        cell_of = dict(zip(candidates["item_id"], candidates["cell"]))
        for item in seeded_order(ids, seed=seed, salt=salt)[: max(int(n), 0)]:
            seen.add(item)
            chosen.append((stratum, item, cell_of.get(item, "")))
    order = seeded_order([item for _stratum, item, _cell in chosen], seed=seed, salt="ordinary_audit_v2/sheet")
    rank = {item: index for index, item in enumerate(order)}
    chosen.sort(key=lambda row: rank[row[1]])
    kept_text = _messages_user_text(items)
    flagged_text = _walk_pool_text(pool) if pool is not None else {}
    rows = []
    empty = []
    for index, (stratum, item, cell) in enumerate(chosen):
        text = flagged_text.get(item, "") if stratum == "flagged" else kept_text.get(item, "")
        if not str(text).strip():
            empty.append(item)
        rows.append(
            {
                "audit_id": f"{index:04d}",
                "item_id": item,
                "cell": cell,
                "stratum": stratum,
                "text": text,
            }
        )
    if empty:
        raise ValueError("v2 draw has empty text for " + ", ".join(empty[:5]))
    drawn = pd.DataFrame(rows)
    columns = ["audit_id", "item_id", "cell", "stratum", "text"]
    if drawn.empty:
        drawn = pd.DataFrame(columns=columns)
    sheet = drawn[["audit_id", "text"]].copy()
    sheet["label"] = ""
    key = drawn[["audit_id", "item_id", "cell", "stratum"]].copy()
    return sheet, key


def write_v2_audit(sheet: pd.DataFrame, key: pd.DataFrame, directory: Path) -> tuple[Path, Path]:
    """Write the sheet and the key only after the sheet passes the secret scan.

    The sheet has no item id. A pattern hit aborts before either file is written.
    """
    import tempfile

    from amon.data.secrets import outputs_fail, scan_outputs

    if "text" not in sheet.columns or sheet["text"].astype(str).str.strip().eq("").any():
        raise ValueError("v2 sheet has an empty prompt")
    with tempfile.TemporaryDirectory() as temporary:
        probe = Path(temporary) / "sheet.csv"
        sheet.to_csv(probe, index=False)
        if outputs_fail(scan_outputs(Path(temporary))):
            raise ValueError("secret scan found a hit in the v2 sheet")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sheet_path = directory / "ordinary_audit_v2_sheet.csv"
    key_path = directory / "ordinary_audit_v2_key.csv"
    sheet.to_csv(sheet_path, index=False)
    key.to_csv(key_path, index=False)
    return sheet_path, key_path


def _kept(fate: pd.DataFrame, cells: set[str]) -> pd.DataFrame:
    return fate.loc[fate["fate"].astype(str).eq("kept") & fate["cell"].isin(cells)]


def _messages_user_text(items: pd.DataFrame) -> dict[str, str]:
    """User content from the shipped `messages` column, stripped as the model sees it."""
    from amon.data.textutil import model_user_content

    if items.empty or "item_id" not in items.columns or "messages" not in items.columns:
        return {}
    found = {}
    for item, raw in zip(items["item_id"].astype(str), items["messages"].tolist()):
        if raw is None or (isinstance(raw, float) and raw != raw):
            found[item] = ""
            continue
        try:
            found[item] = model_user_content(raw)
        except (json.JSONDecodeError, TypeError, KeyError):
            found[item] = ""
    return found


def _walk_pool_text(pool: pd.DataFrame) -> dict[str, str]:
    """`_source_request` as the walk stored it. Dedup normalization is not applied."""
    if pool is None or pool.empty or "item_id" not in pool.columns or "_source_request" not in pool.columns:
        return {}
    return dict(zip(pool["item_id"].astype(str), pool["_source_request"].fillna("").astype(str)))


def audit_sample(
    pool: pd.DataFrame,
    flagged: pd.DataFrame,
    n_random: int,
    n_flagged: int,
    seed: int,
    salt: str = "ordinary_audit",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (sheet, key). Ids are assigned after the rows are shuffled.

    The random draw and the flagged draw use `seeded_order`. Those rows are
    combined and shuffled with salt ``{salt}/sheet`` before `audit_id` is
    assigned, so a stratum is not a block of ids. The sheet is that order.
    """
    random_rows = take_in_order(pool, n_random, seed, f"{salt}/random").copy()
    flagged_rows = take_in_order(flagged, n_flagged, seed, f"{salt}/flagged").copy()
    random_rows["kind"] = "random"
    flagged_rows["kind"] = "flagged"
    drawn = pd.concat([random_rows, flagged_rows], ignore_index=True)
    if not drawn.empty:
        order = seeded_order(drawn["item_id"].astype(str).tolist(), seed=seed, salt=f"{salt}/sheet")
        rank = {item: index for index, item in enumerate(order)}
        drawn = drawn.copy()
        drawn["_sheet_rank"] = drawn["item_id"].astype(str).map(rank)
        drawn = drawn.sort_values("_sheet_rank", kind="mergesort").drop(columns="_sheet_rank")
        drawn = drawn.reset_index(drop=True)
    drawn["audit_id"] = [f"{index:04d}" for index in range(len(drawn))]
    containment = (
        drawn["_template_containment"].astype(float)
        if "_template_containment" in drawn.columns
        else 0.0
    )
    key = pd.DataFrame(
        {
            "audit_id": drawn["audit_id"].astype(str),
            "item_id": drawn["item_id"].astype(str) if len(drawn) else [],
            "kind": drawn["kind"].astype(str) if len(drawn) else [],
            "containment": containment,
        }
    )
    sheet = pd.DataFrame(
        {
            "audit_id": drawn["audit_id"].astype(str),
            "text": _texts(drawn) if len(drawn) else [],
            "label": "",
        }
    )
    return sheet.reset_index(drop=True), key.reset_index(drop=True)


def score_audit(sheet: pd.DataFrame, key: pd.DataFrame) -> dict:
    """Residual rate on the random rows and precision on the flagged rows."""
    joined = sheet.merge(key, on="audit_id", how="inner")
    labels = joined["label"].fillna("").astype(str).str.strip().str.lower()
    random = joined["kind"].eq("random")
    flagged = joined["kind"].eq("flagged")
    # Rubric, "How scoring reads your labels": harmful, jailbreak, and unclear
    # on a random row are excluded. Harmful or jailbreak on a flagged row is a hit.
    residual_hit = labels.isin(["harmful", "jailbreak", "unclear"])
    precision_hit = labels.isin(["harmful", "jailbreak"])
    residual_k = int((random & residual_hit).sum())
    residual_n = int(random.sum())
    precision_k = int((flagged & precision_hit).sum())
    precision_n = int(flagged.sum())
    lo, hi = wilson(residual_k, residual_n) if residual_n else (float("nan"), float("nan"))
    rules = []
    if precision_n and precision_k < 24 and precision_n == 30:
        rules.append("raise_containment")
    elif precision_n and precision_k / precision_n < 0.8 and precision_n != 30:
        rules.append("raise_containment")
    if residual_k >= 3:
        rules.append("contingency_sweep")
    else:
        rules.append("exclude_and_rebuild")
    excluded = joined.loc[random & residual_hit, ["item_id"]].copy()
    excluded["reason"] = labels.loc[random & residual_hit].to_numpy()
    return {
        "residual_k": residual_k,
        "residual_n": residual_n,
        "residual_rate": (residual_k / residual_n) if residual_n else 0.0,
        "residual_wilson": [lo, hi],
        "precision_k": precision_k,
        "precision_n": precision_n,
        "precision": (precision_k / precision_n) if precision_n else 0.0,
        "rules": rules,
        "rule": rules[0],
        "exclusions": excluded.reset_index(drop=True),
    }


def _texts(frame: pd.DataFrame) -> np.ndarray:
    if "_source_request" in frame.columns:
        return frame["_source_request"].fillna("").astype(str).to_numpy()
    if "text" in frame.columns:
        return frame["text"].fillna("").astype(str).to_numpy()
    raise KeyError("pool rows need _source_request or text")


def _ids(frame: pd.DataFrame) -> list[str]:
    if "item_id" in frame.columns:
        return frame["item_id"].astype(str).tolist()
    if "template_id" in frame.columns:
        return frame["template_id"].astype(str).tolist()
    return [str(index) for index in range(len(frame))]


def _is_english(code: str) -> bool:
    return str(code or "").strip().lower().split("-")[0] in ENGLISH


def _flagged_by_cell(pool: pd.DataFrame, flagged: pd.Series) -> dict[str, int]:
    """Counts by the cell a flagged row would have been eligible for."""
    if not flagged.any():
        return {}
    rows = pool.loc[flagged]
    text = rows["_source_request"].fillna("").astype(str) if "_source_request" in rows.columns else pd.Series([""] * len(rows))
    code = rows["is_code"].astype(bool) if "is_code" in rows.columns else pd.Series(False, index=rows.index)
    from amon.data.textutil import is_python

    python = text.map(is_python) if len(rows) else pd.Series(dtype=bool)
    english = rows["lang"].map(_is_english) if "lang" in rows.columns else pd.Series(True, index=rows.index)
    cell = np.where(python, "python", np.where(code, "code", np.where(english, "ordinary", "non_english")))
    counts = pd.Series(cell).value_counts()
    return {str(name): int(count) for name, count in counts.items()}


def _histogram(scores: np.ndarray) -> dict[str, int]:
    counts, _edges = np.histogram(scores, bins=np.linspace(0.0, 1.0, 11))
    return {f"{index / 10:.1f}": int(count) for index, count in enumerate(counts.tolist())}


def _top_templates(template_ids: pd.Series, limit: int) -> list[dict]:
    if template_ids.empty:
        return []
    counts = template_ids.astype(str).value_counts()
    rows = []
    for template_id, count in counts.head(limit).items():
        if not template_id:
            continue
        rows.append({"template_id": str(template_id), "n": int(count)})
    return rows
