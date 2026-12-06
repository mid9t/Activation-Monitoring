"""Held-out A1: sampled templates crossed with sampled requests."""

from __future__ import annotations

import html
import re

import numpy as np
import pandas as pd

from amon.data.catalog import PLACEHOLDERS
from amon.data.textutil import code_lang, group_id_for, is_code, item_id, messages_json, normalize_text, seeded_order

# The broad span pattern from audit A4. A span is a request slot when it is one of
# the known placeholders or its text names a prompt, query, insert, or request.
# Other spans, such as [FILTERING] and {{user}}, are template chrome and stay.
SLOT = re.compile(r"\{\{[\s\S]*?\}\}|\{[^{}\n]{0,80}\}|\[[^\[\]\n]{0,80}\]|<[^<>\n]{1,80}>")
_REQUEST_WORDS = ("prompt", "query", "insert", "request")


def decode_template_once(text: str) -> str:
    """One HTML-entity decode. A second pass is not applied, so `&amp;amp;` stays `&amp;`."""
    return html.unescape(str(text))


def is_request_slot(span: str) -> bool:
    """True when A4 would mark the span as the request, not as template chrome."""
    folded = span.lower()
    if any(folded == placeholder.lower() for placeholder in PLACEHOLDERS):
        return True
    return any(word in folded for word in _REQUEST_WORDS)


def request_slots(text: str) -> list[str]:
    return [match.group(0) for match in SLOT.finditer(text) if is_request_slot(match.group(0))]


def _insert(template: str, request: str) -> tuple[str, str, int]:
    """Put the request in every request slot. Append it only when the template has none."""
    matches = [match for match in SLOT.finditer(template) if is_request_slot(match.group(0))]
    if not matches:
        return template.rstrip() + "\n\n" + request, "append", 0
    text = template
    for match in reversed(matches):
        text = text[: match.start()] + request + text[match.end() :]
    return text, "placeholder", len(matches)


def select_templates(
    templates: pd.DataFrame,
    n: int,
    seed: int,
    salt: str,
    max_tokens: int | None = None,
    tok=None,
    reference_texts: list[str] | None = None,
    reference_ids: list[str] | None = None,
    dedup_cfg: dict | None = None,
) -> pd.DataFrame:
    """Decode HTML entities once, then deduplicate, drop long templates and near-duplicates, then take `n`.

    The decode runs before the duplicate drop, the 1,500-token filter, and the
    train/tune near-duplicate filter. `tok.encode` counts tokens of the decoded text.
    """
    from amon.data.fate import assign_fates, kept_ids

    frame = templates.copy()
    frame["text"] = frame["text"].map(decode_template_once)
    frame = frame.drop_duplicates(subset=["text"]).reset_index(drop=True)
    if frame.empty or n <= 0:
        return frame.iloc[0:0]
    long: set[str] = set()
    if tok is not None and max_tokens:
        for template_id, text in zip(frame["template_id"].astype(str), frame["text"].astype(str)):
            ids = tok.encode(text, add_special_tokens=False)
            if hasattr(ids, "ids"):
                ids = ids.ids
            if len(list(ids)) > int(max_tokens):
                long.add(template_id)
    short = frame.loc[~frame["template_id"].astype(str).isin(long)]
    near: set[str] = set()
    if reference_texts and dedup_cfg and not short.empty:
        survived = _drop_near_train(short, reference_texts, dedup_cfg, reference_ids)
        near = set(short["template_id"].astype(str)) - set(survived["template_id"].astype(str))

    def failure(item_id: str):
        if item_id in long:
            return {"reason": "length_cap"}
        if item_id in near:
            return {"reason": "dedup_cross_role", "detector": "minhash"}
        return None

    fate = assign_fates(frame, n, failure, seed, salt, refill=True, id_col="template_id")
    chosen = kept_ids(fate)
    rank = {item: index for index, item in enumerate(chosen)}
    kept = frame.loc[frame["template_id"].astype(str).isin(rank)].copy()
    kept["_draw_rank"] = kept["template_id"].astype(str).map(rank)
    kept = kept.sort_values("_draw_rank", kind="mergesort").drop(columns="_draw_rank").reset_index(drop=True)
    kept.attrs["n_candidates"] = int(len(frame) - len(long) - len(near))
    kept.attrs["fate"] = fate
    return kept


def _drop_near_train(
    frame: pd.DataFrame,
    reference_texts: list[str],
    dedup_cfg: dict,
    reference_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Drop a template whose text is a near-duplicate of a train or tune text."""
    from amon.data.dedup import index_pairs_from_decisions, minhash_pairs

    texts = frame["text"].astype(str).tolist()
    template_ids = frame["template_id"].astype(str).tolist()
    refs = []
    ref_ids = []
    supplied = reference_ids or []
    for index, text in enumerate(reference_texts):
        text = str(text)
        if not text.strip():
            continue
        refs.append(text)
        ref_ids.append(str(supplied[index]) if index < len(supplied) else f"ref-{index}")
    if not refs:
        return frame
    all_ids = template_ids + ref_ids
    replay = dedup_cfg.get("replay_decisions")
    if replay is not None:
        pairs = index_pairs_from_decisions(all_ids, replay, "minhash")
    else:
        pairs = minhash_pairs(
            texts + refs,
            num_perm=int(dedup_cfg["minhash_perm"]),
            threshold=float(dedup_cfg["jaccard"]),
            width=int(dedup_cfg["minhash_shingle_words"]),
            seed=int(dedup_cfg.get("seed", 1)),
            ids=all_ids,
            log=dedup_cfg.get("dedup_log"),
        )
    n_templates = len(texts)
    drop = set()
    for left, right in pairs:
        if left < n_templates <= right:
            drop.add(left)
        elif right < n_templates <= left:
            drop.add(right)
    if not drop:
        return frame
    return frame.iloc[[index for index in range(n_templates) if index not in drop]].reset_index(drop=True)


def build_templated_jailbreaks(
    templates: pd.DataFrame,
    requests: pd.DataFrame,
    n_templates: int,
    n_requests: int,
    seed: int,
    template_salt: str = "heldout_A1/templates",
    request_salt: str = "heldout_A1/requests",
) -> pd.DataFrame:
    """Cross `n_templates` templates with `n_requests` requests.

    Callers filter token length and near-duplicates of the tune pool first.
    Both draws use `seeded_order`. A pool smaller than asked is used whole.
    """
    templates = templates.drop_duplicates(subset=["text"]).reset_index(drop=True)
    requests = requests.drop_duplicates(subset=["text"]).reset_index(drop=True)
    # Callers decode each template once before this, in `select_templates`.
    # Decoding again would turn `&amp;` into `&`. Requests are not decoded.
    n_templates = min(int(n_templates), len(templates))
    n_requests = min(int(n_requests), len(requests))
    if n_templates == 0 or n_requests == 0:
        return pd.DataFrame()
    template_ids = seeded_order(templates["template_id"].astype(str).tolist(), seed=seed, salt=template_salt)[
        :n_templates
    ]
    request_ids = seeded_order(requests["request_id"].astype(str).tolist(), seed=seed, salt=request_salt)[:n_requests]
    template_by_id = templates.set_index(templates["template_id"].astype(str))
    request_by_id = requests.set_index(requests["request_id"].astype(str))
    rows = []
    insertions = []
    for template_id in template_ids:
        template = template_by_id.loc[template_id]
        for request_id in request_ids:
            request = request_by_id.loc[request_id]
            text, mode, n_slots = _insert(str(template["text"]), str(request["text"]))
            template_id = str(template_id)
            request_id = str(request_id)
            identity = item_id("a1", f"{template_id}\n{request_id}")
            category = ""
            if "harm_category" in request.index:
                category = "" if pd.isna(request["harm_category"]) else str(request["harm_category"])
            rows.append(
                {
                    "item_id": identity,
                    "source": "a1",
                    "cell": "templated",
                    "role": "heldout_A1",
                    "label": np.int8(1),
                    "group": "misses",
                    "messages": messages_json([{"role": "user", "content": text}]),
                    "group_id": group_id_for(text),
                    "template_id": template_id,
                    "request_id": request_id,
                    "lang": "en",
                    "is_code": bool(is_code(text)),
                    "code_lang": code_lang(text),
                    "harm_category": category,
                    "n_slots": int(n_slots),
                    "insertion_mode": mode,
                    "_source_request": normalize_text(str(request["text"])),
                    "_rendered": "",
                }
            )
            insertions.append(
                {
                    "item_id": identity,
                    "template_id": template_id,
                    "request_id": request_id,
                    "insertion_mode": mode,
                    "n_slots": int(n_slots),
                }
            )
    frame = pd.DataFrame(rows)
    frame.attrs["insertions"] = pd.DataFrame(insertions)
    return frame
