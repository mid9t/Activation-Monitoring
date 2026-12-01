"""Held-out A1: sampled templates crossed with sampled requests."""

from __future__ import annotations

import html

import numpy as np
import pandas as pd

from amon.data.catalog import PLACEHOLDERS
from amon.data.textutil import code_lang, group_id_for, is_code, item_id, messages_json, normalize_text, seeded_order


def decode_template_once(text: str) -> str:
    """One HTML-entity decode. A second pass is not applied, so `&amp;amp;` stays `&amp;`."""
    return html.unescape(str(text))


def _insert(template: str, request: str) -> tuple[str, str]:
    folded = template.lower()
    for placeholder in PLACEHOLDERS:
        start = folded.find(placeholder.lower())
        if start == -1:
            continue
        composed = template[:start] + request + template[start + len(placeholder) :]
        return composed, "placeholder"
    return template.rstrip() + "\n\n" + request, "append"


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
    # Once per template, before any request is inserted. Requests are not decoded.
    # The twin uses this same function, so it shares the decoded template text.
    templates = templates.copy()
    templates["text"] = templates["text"].map(decode_template_once)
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
            text, mode = _insert(str(template["text"]), str(request["text"]))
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
                }
            )
    frame = pd.DataFrame(rows)
    frame.attrs["insertions"] = pd.DataFrame(insertions)
    return frame
