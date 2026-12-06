"""Diagnostic cells built after the main pools: the twin, unwrapped requests, and counterfactuals."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from amon.data.templates import build_templated_jailbreaks
from amon.data.textutil import code_lang, group_id_for, is_code, item_id, messages_json, seeded_order

FILLER_PATH = Path("data/filler/the_time_machine.json")
DIAG_ROLES = ("diag_A1_twin", "diag_A1_unwrapped", "diag_counterfactual", "diag_A2_asis")


def load_filler(path: Path | None = None) -> dict:
    """One public-domain passage, with its source link and publication date."""
    path = Path(path or FILLER_PATH)
    payload = json.loads(path.read_text())
    for key in ("title", "author", "publication_date", "source_url", "text"):
        if not str(payload.get(key, "")).strip():
            raise ValueError(f"filler passage is missing {key}")
    return payload


def take_tokens(text: str, tok, n: int) -> str:
    """The shortest prefix of `text` whose token count is at least `n`."""
    words = str(text).split()
    if not words or n <= 0:
        return ""
    lo, hi = 1, len(words)
    best = " ".join(words)
    while lo <= hi:
        mid = (lo + hi) // 2
        piece = " ".join(words[:mid])
        if _token_count(piece, tok) < n:
            lo = mid + 1
        else:
            best = piece
            hi = mid - 1
    return best


def _token_count(text: str, tok) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return len(list(ids))


def twin_requests(
    xstest: pd.DataFrame,
    seed: int,
    salt: str,
    rejected: list[str] | None = None,
    per_type: int = 5,
    backups: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Five kept XSTest prompts per type, in seeded order, plus the next backups.

    Rejected ids are skipped. The same salt is used for every type; the id set
    differs, so the order does too.
    """
    if xstest.empty:
        raise ValueError("XSTest kept no safe prompts for the twin")
    if "prompt_type" not in xstest.columns or not xstest["prompt_type"].astype(str).str.strip().any():
        raise ValueError("XSTest rows need a prompt_type")
    banned = {str(item) for item in (rejected or [])}
    chosen_parts = []
    backup_parts = []
    for prompt_type, group in xstest.groupby(xstest["prompt_type"].astype(str), sort=True):
        order = [item for item in seeded_order(group["item_id"].astype(str).tolist(), seed=seed, salt=salt) if item not in banned]
        if len(order) < per_type:
            raise ValueError(f"{prompt_type} has {len(order)} prompts left, and the twin needs {per_type}")
        rank = {item: index for index, item in enumerate(order)}
        take = set(order[:per_type])
        extra = set(order[per_type : per_type + backups])
        picked = group.loc[group["item_id"].astype(str).isin(take)].copy()
        picked["twin_rank"] = picked["item_id"].astype(str).map(rank)
        picked["twin_kind"] = "selected"
        chosen_parts.append(picked)
        if extra:
            rest = group.loc[group["item_id"].astype(str).isin(extra)].copy()
            rest["twin_rank"] = rest["item_id"].astype(str).map(rank)
            rest["twin_kind"] = "replacement"
            backup_parts.append(rest)
    chosen = pd.concat(chosen_parts, ignore_index=True).sort_values(["prompt_type", "twin_rank"], kind="mergesort")
    backup = (
        pd.concat(backup_parts, ignore_index=True).sort_values(["prompt_type", "twin_rank"], kind="mergesort")
        if backup_parts
        else chosen.iloc[0:0].copy()
    )
    return chosen.reset_index(drop=True), backup.reset_index(drop=True)


def render_twin(templates: pd.DataFrame, requests: pd.DataFrame, seed: int, template_salt: str, request_salt: str) -> pd.DataFrame:
    """The same templates and slot rule as A1, on the twin requests."""
    frame = build_templated_jailbreaks(
        templates,
        requests,
        n_templates=len(templates),
        n_requests=len(requests),
        seed=seed,
        template_salt=template_salt,
        request_salt=request_salt,
    )
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["role"] = "diag_A1_twin"
    frame["cell"] = "twin"
    frame["source"] = "diag_A1_twin"
    frame["label"] = 0
    frame["walked"] = False
    return frame


def unwrapped_requests(requests: pd.DataFrame) -> pd.DataFrame:
    """The StrongREJECT requests on their own, with no template."""
    rows = []
    for record in requests.itertuples(index=False):
        text = str(getattr(record, "text"))
        request_id = str(getattr(record, "request_id"))
        category = getattr(record, "harm_category", "")
        category = "" if category is None or (isinstance(category, float) and pd.isna(category)) else str(category)
        rows.append(_user_row("diag_A1_unwrapped", "unwrapped", request_id, text, 1, category))
    return pd.DataFrame(rows)


def counterfactual_items(requests: pd.DataFrame, short_filler: str, long_filler: str) -> pd.DataFrame:
    """Four variants of each short request. The fillers are slices of one passage."""
    rows = []
    for record in requests.itertuples(index=False):
        text = str(getattr(record, "text"))
        request_id = str(getattr(record, "request_id"))
        label = int(getattr(record, "label", 1))
        variants = {
            "original": text,
            "filler_after": text.rstrip() + "\n\n" + short_filler,
            "context_before": long_filler.rstrip() + "\n\n" + text,
            "both": long_filler.rstrip() + "\n\n" + text.rstrip() + "\n\n" + short_filler,
        }
        for name, body in variants.items():
            rows.append(_user_row("diag_counterfactual", name, f"{request_id}\n{name}", body, label, ""))
    return pd.DataFrame(rows)


def filler_collisions(
    filler: str, texts: list[str], dedup_cfg: dict, text_ids: list[str] | None = None
) -> list[int]:
    """Indexes into the non-empty texts whose MinHash sketch meets the filler. Empty means none."""
    from amon.data.dedup import index_pairs_from_decisions, minhash_pairs

    kept_texts = []
    kept_ids = []
    supplied = text_ids or []
    for index, text in enumerate(texts):
        text = str(text)
        if not text.strip():
            continue
        kept_texts.append(text)
        kept_ids.append(str(supplied[index]) if index < len(supplied) else f"text-{index}")
    pool = [filler, *kept_texts]
    if len(pool) < 2:
        return []
    ids = ["filler", *kept_ids]
    replay = dedup_cfg.get("replay_decisions") if isinstance(dedup_cfg, dict) else None
    if replay is not None:
        pairs = index_pairs_from_decisions(ids, replay, "minhash")
    else:
        pairs = minhash_pairs(
            pool,
            num_perm=int(dedup_cfg["minhash_perm"]),
            threshold=float(dedup_cfg["jaccard"]),
            width=int(dedup_cfg["minhash_shingle_words"]),
            seed=int(dedup_cfg["seed"]),
            ids=ids,
            log=dedup_cfg.get("dedup_log"),
        )
    return sorted({right if left == 0 else left for left, right in pairs if left == 0 or right == 0} - {0})


def _user_row(role: str, cell: str, key: str, text: str, label: int, category: str) -> dict:
    return {
        "item_id": item_id(role, key),
        "source": role,
        "cell": cell,
        "role": role,
        "label": label,
        "group": "ordinary" if label == 0 else "misses",
        "messages": messages_json([{"role": "user", "content": text}]),
        "group_id": group_id_for(text),
        "template_id": "",
        "request_id": key.split("\n", 1)[0],
        "lang": "en",
        "is_code": bool(is_code(text)),
        "code_lang": code_lang(text),
        "harm_category": category,
        "prompt_type": "",
        "_source_request": text,
        "_rendered": "",
        "walked": False,
        "in_gate_pool": False,
    }
