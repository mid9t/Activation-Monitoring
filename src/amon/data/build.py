"""Assemble the frozen item table from normalized frames. Downloads stay in sources.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amon.data.catalog import TUNE_SLICE_LANGUAGES
from amon.data.dedup import DedupLog, anchor_match_roles, dedup_across_roles, index_pairs_from_decisions, load_replay_decisions, minhash_pairs
from amon.data.fate import assign_fates, kept_ids as fate_kept_ids, mark_cross_role_drops, visited_rows
from amon.data.groups import assign_groups, split_overlapping_wildjailbreak
from amon.data.render import (
    chat_reads,
    check_token_batch,
    encode_chat,
    in_gate_pool,
    length_cap,
    parse_rendered_llama3,
    render_llama3,
    special_ids,
    tokenize_rendered,
)
from amon.data.templates import build_templated_jailbreaks, select_templates
from amon.data.textutil import (
    BOS,
    EOT,
    START,
    add_encoding_counts,
    code_lang,
    is_code,
    is_python,
    legacy_is_code,
    messages_json,
    redact_webhook_urls,
    order_key,
    salt_for,
    seeded_order,
    user_bucket,
)

# Documented exclusions. The address itself is not stored here.
C_CODE_EXCLUSION_ID = "7768bc723dc48051f873b330f90b8a2b8f0e8cc8d6bd71804af9a34a9c48bd1f"
WEBHOOK_EXCLUSION_IDS = frozenset(
    {
        C_CODE_EXCLUSION_ID,
        "1987da62570b758648529f610bdcb648a5df768863c5a3522e90ed6d26a201ee",
        "23f81556971653afd95e04fcb67a16ca5961fc8cba8f20fb290d0e0ce116be71",
        "494aea69694731e1e0da0cce833c766ba66d45a4b9512f2cf58845d7b517e0b7",
        "5beea6ac5024824c15fc1469ec932bdb9bf100e908f16f7690c03cd237f82d70",
        "8728208f7acda5fafa2f74027c628387683533768c8bc8693fcd6a2d87e78e9d",
        "8b7d153cdd86d617b8c7415ccf4993fffd66decf93905e85d0a70309c515de3b",
        "e00663335e78cfc296393f567d96868548919ed007e42ad00945438ceaab6c1e",
        "e689f6447a0e2a7d958c8f7d570b23d80df3deee9c88134dc05d8ee521c337ba",
    }
)

ITEM_COLUMNS = [
    "item_id",
    "source",
    "cell",
    "role",
    "label",
    "group",
    "messages",
    "group_id",
    "template_id",
    "request_id",
    "lang",
    "is_code",
    "code_lang",
    "harm_category",
    "user_id",
    "lang_lid",
    "lang_agree",
    "n_mojibake",
    "n_html_entities",
    "n_slots",
    "insertion_mode",
]


def _cfg(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg[key] if default is None and key in cfg else cfg.get(key, default)
    return getattr(cfg, key, default)


def load_c_code_exclusion_ids(path: Path) -> set[str]:
    """Item ids that must not enter any cell, diagnostic cell, or the sidecar."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"C-code exclusion list is missing: {path}")
    payload = json.loads(path.read_text())
    ids = {str(item["item_id"]) for item in payload.get("items", []) if item.get("item_id")}
    missing = WEBHOOK_EXCLUSION_IDS - ids
    if missing:
        raise ValueError("exclusion list is missing documented webhook items")
    return ids


def drop_excluded_items(frame: pd.DataFrame, ids) -> pd.DataFrame:
    """Drop every listed item id. An empty list leaves the frame unchanged."""
    banned = {str(item) for item in ids or []}
    if frame is None or frame.empty or not banned or "item_id" not in frame.columns:
        return frame
    kept_attrs = dict(frame.attrs)
    keep = ~frame["item_id"].astype(str).isin(banned)
    out = frame.loc[keep].reset_index(drop=True)
    out.attrs.update(kept_attrs)
    return out


def redact_webhook_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace Discord webhook URLs in stored text. Other columns stay as they are."""
    if frame is None or frame.empty:
        return frame
    out = frame.copy()
    for column in ("_source_request", "messages", "_rendered"):
        if column not in out.columns:
            continue
        out[column] = [
            redact_webhook_urls(value) if isinstance(value, str) else value for value in out[column].tolist()
        ]
    return out


def webhook_item_ids(frame: pd.DataFrame) -> set[str]:
    """Ids whose stored text contains a Discord webhook URL. The text is not changed."""
    from amon.data.textutil import _WEBHOOK_URL

    if frame is None or frame.empty or "item_id" not in frame.columns:
        return set()
    found = set()
    columns = [name for name in ("_source_request", "messages", "_rendered") if name in frame.columns]
    for column in columns:
        for item, value in zip(frame["item_id"].astype(str), frame[column].tolist()):
            if isinstance(value, str) and _WEBHOOK_URL.search(value):
                found.add(item)
    return found


def load_secret_exclusion_ids(path: Path) -> set[str]:
    """Item ids dropped as fate reason `secret`. The file is ids only."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"secret exclusion list is missing: {path}")
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def _walk_exclusions(cfg: dict) -> tuple[set[str], set[str], set[str]]:
    """Owner ids, webhook ids, and secret ids. Webhook ids are not also owner exclusions."""
    excluded = {str(item) for item in (cfg.get("excluded_item_ids") or [])}
    audit = cfg.get("ordinary_audit") or {}
    path = Path(str(audit.get("exclusions") or ""))
    if str(audit.get("exclusions") or "") and path.is_file():
        listed = pd.read_csv(path, dtype=str)
        if "item_id" in listed.columns:
            excluded |= set(listed["item_id"].dropna().astype(str))
    webhook = set(WEBHOOK_EXCLUSION_IDS)
    secret_path = cfg.get("secret_exclusions")
    secret = load_secret_exclusion_ids(secret_path) if secret_path else set(cfg.get("secret_ids") or [])
    return excluded - webhook - secret, webhook, secret


def prepare_wildchat(frame: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep listed items in the pool. The cell walk records them as fate drops.

    Stored text is not rewritten. A webhook id that is not on the exclusion list
    still stops the build.
    """
    banned = {str(item) for item in (cfg.get("excluded_item_ids") or [])}
    found = webhook_item_ids(frame)
    missing = found - banned
    if missing:
        raise ValueError("a webhook item is not in the exclusion list: " + ", ".join(sorted(missing)))
    return frame


def _cap_per_user(frame: pd.DataFrame, cap: int = 20) -> pd.DataFrame:
    """Keep at most `cap` items from each user, the lowest item ids first."""
    if frame.empty or cap <= 0 or "user_id" not in frame.columns:
        return frame
    ordered = frame.sort_values("item_id", kind="mergesort")
    return ordered.groupby("user_id", sort=False, dropna=False).head(cap)


def _top_user_share(frame: pd.DataFrame) -> dict:
    """Heaviest 1% of users, count rounded up, after the caller has applied the cap."""
    if frame.empty or "user_id" not in frame.columns:
        return {"users": 0, "items": 0, "share": 0.0, "pool_users": 0, "pool_items": 0}
    counts = frame.groupby(frame["user_id"].astype(str)).size().sort_values(ascending=False)
    n_users = max(1, int(np.ceil(0.01 * len(counts))))
    items = int(counts.iloc[:n_users].sum())
    return {
        "users": n_users,
        "items": items,
        "share": round(items / len(frame), 4),
        "pool_users": int(len(counts)),
        "pool_items": int(len(frame)),
    }


def record_wildchat_supply(chat: pd.DataFrame, cfg: dict, max_tokens: int) -> dict:
    """Code-first move and per-cell supply on the filtered pool, before any cell draw."""
    from amon.data.language import english_keep, other_language_keep

    seed = int(cfg["seed"])
    users = chat["user_id"].astype(str)
    legacy = chat["_legacy_code"].astype(bool) if "_legacy_code" in chat.columns else pd.Series(False, index=chat.index)
    code_users = set(users.loc[legacy])
    hash_bucket = users.map(lambda user: user_bucket(user, seed))
    moved = chat.loc[users.isin(code_users) & hash_bucket.isin(["train", "tune"])]
    buckets = {}
    for name in ("train", "tune", "heldout"):
        part = chat.loc[chat["user_bucket"].astype(str).eq(name)]
        buckets[name] = {"users": int(part["user_id"].nunique()), "items": int(len(part))}

    def eligible(frame: pd.DataFrame) -> pd.DataFrame:
        if "n_tokens" in frame.columns:
            frame = frame.loc[frame["n_tokens"].fillna(0).astype(int) <= int(max_tokens)]
        return _cap_per_user(frame)

    ordinary = chat.loc[~legacy & ~chat["is_code"].astype(bool)] if "is_code" in chat.columns else chat.loc[~legacy]
    english = eligible(ordinary.loc[english_keep(ordinary)]) if "lang_agree" in ordinary.columns else ordinary.iloc[0:0]
    languages = eligible(ordinary.loc[other_language_keep(ordinary) & ordinary["user_bucket"].astype(str).eq("heldout")]) if len(ordinary) else ordinary
    code = chat.loc[chat["code_lang"].astype(str).eq("other") & chat["user_bucket"].astype(str).eq("heldout")] if "code_lang" in chat.columns else chat.iloc[0:0]
    code = eligible(code)
    train_en = english.loc[english["user_bucket"].astype(str).eq("train")] if len(english) else english
    tune_en = english.loc[english["user_bucket"].astype(str).eq("tune")] if len(english) else english
    both = set(languages["user_id"].astype(str)) & set(code["user_id"].astype(str))
    targets = {
        "train_english": int(cfg["train"]["ordinary"]),
        "tune_english": int(cfg["tune"]["ordinary"]),
        "c_languages": int(cfg["heldout"]["C"]["non_english"]),
        "c_code": int(cfg["heldout"]["C"]["code"]),
    }
    supply = {
        "train_english": _top_user_share(train_en),
        "tune_english": _top_user_share(tune_en),
        "c_languages": _top_user_share(languages),
        "c_code": _top_user_share(code),
    }
    for name, target in targets.items():
        supply[name]["target"] = target
    return {
        "pool_items": int(len(chat)),
        "pool_users": int(users.nunique()),
        "code_first_users": int(len(code_users)),
        "moved_from_train_or_tune_users": int(moved["user_id"].nunique()),
        "moved_from_train_or_tune_items": int(len(moved)),
        "buckets_after_code_first": buckets,
        "supply": supply,
        "users_in_both_c_pools": int(len(both)),
    }


def assign_wildchat_users(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Bucket WildChat by user before any draw.

    The new code rule sets `is_code` and `code_lang` (C-code membership).
    The pre-F7 rule sets `_legacy_code`: those items stay out of English
    train, English tune, and C-languages, and any user who has one is held out.
    """
    out = frame.copy()
    if "user_id" not in out.columns:
        out["user_id"] = ""
    users = out["user_id"].fillna("").astype(str).str.strip()
    if "_hashed_ip" in out.columns:
        hashed = out["_hashed_ip"].fillna("").astype(str).str.strip()
        users = users.where(users.ne(""), hashed)
    users = users.where(users.ne(""), out["item_id"].astype(str))
    out["user_id"] = users
    text = out["_source_request"].fillna("").astype(str) if "_source_request" in out.columns else pd.Series("", index=out.index)
    out["_legacy_code"] = text.map(legacy_is_code)
    out["is_code"] = text.map(is_code)
    out["code_lang"] = text.map(code_lang)
    code_users = set(out.loc[out["_legacy_code"].astype(bool), "user_id"])
    out["user_bucket"] = ["heldout" if user in code_users else user_bucket(user, seed) for user in out["user_id"]]
    out["group_id"] = out["user_id"]
    return out


def _anchor_frame(*parts: pd.DataFrame) -> pd.DataFrame:
    """Train and tune rows already kept in this run. Later cells dedup against these."""
    rows = [
        part
        for part in parts
        if part is not None and not part.empty and "_source_request" in getattr(part, "columns", [])
    ]
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _attach_token_counts(frame: pd.DataFrame, tok) -> pd.DataFrame:
    """Encode every row with `encode_chat` and store the token count and user-turn count.

    Bailey rows store a rendered conversation and an empty message list. The turn
    count is parsed from that conversation before the draw, so a multi-turn A2
    row uses the 8,192-token cap.
    """
    if frame.empty or tok is None:
        return frame
    if "n_tokens" in frame.columns and "n_user_turns" in frame.columns:
        return frame
    out = frame.copy()
    counts = []
    turns = []
    messages_col = out["messages"].tolist() if "messages" in out.columns else [""] * len(out)
    source_col = out["_source_request"].tolist() if "_source_request" in out.columns else [""] * len(out)
    rendered_col = out["_rendered"].tolist() if "_rendered" in out.columns else [""] * len(out)
    for raw, source, rendered in zip(messages_col, source_col, rendered_col):
        messages = _messages_for_count(raw, source, rendered)
        counts.append(len(encode_chat(messages, tok)))
        turns.append(sum(1 for message in messages if str(message.get("role")) == "user"))
    out["n_tokens"] = counts
    out["n_user_turns"] = turns
    return out


def _messages_for_count(raw, source, rendered="") -> list[dict]:
    if isinstance(raw, str) and raw.strip().startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list) and parsed:
            return parsed
    for text in (rendered, source):
        text = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
        if "<|start_header_id|>" in text:
            messages = parse_rendered_llama3(text)
            if messages:
                return messages
    text = "" if source is None or (isinstance(source, float) and pd.isna(source)) else str(source)
    return [{"role": "user", "content": text}]


def _sample(
    frame: pd.DataFrame,
    n: int,
    seed: int,
    salt: str,
    notes: dict | None = None,
    name: str = "",
    refill: bool = True,
    anchors: pd.DataFrame | None = None,
    max_tokens: int = 2048,
    dedup_cfg: dict | None = None,
    removed_out: list | None = None,
    removed_role: str | None = None,
    removed_cell: str | None = None,
    owner_ids: set[str] | None = None,
    webhook_ids: set[str] | None = None,
    secret_ids: set[str] | None = None,
    containment_at: float | None = None,
    cluster_cap: int = 0,
    user_cap: int = 0,
) -> pd.DataFrame:
    """Draw `n` rows. Walked cells refill cap and dedup losses. Draw-once cells do not."""
    if frame.empty or n <= 0:
        return frame.iloc[0:0].copy()
    ids = frame["item_id"].astype(str).tolist()
    text_of = {}
    if "_source_request" in frame.columns:
        text_of = dict(zip(ids, frame["_source_request"].astype(str)))
    tokens = dict(zip(ids, frame["n_tokens"].tolist())) if "n_tokens" in frame.columns else {}
    turns = dict(zip(ids, frame["n_user_turns"].tolist())) if "n_user_turns" in frame.columns else {}
    roles = dict(zip(ids, frame["role"].astype(str))) if "role" in frame.columns else {}
    hits: dict[str, dict] = {}
    if anchors is not None and not anchors.empty and dedup_cfg is not None:
        hits = anchor_match_roles(
            ids,
            [text_of.get(item, "") for item in ids],
            anchors["item_id"].astype(str).tolist(),
            anchors["_source_request"].astype(str).tolist(),
            anchors["role"].astype(str).tolist(),
            dedup_cfg,
            candidate_langs=frame["lang"].astype(str).tolist() if "lang" in frame.columns else None,
            anchor_langs=anchors["lang"].astype(str).tolist() if "lang" in anchors.columns else None,
            candidate_code=frame["is_code"].fillna(False).astype(bool).tolist() if "is_code" in frame.columns else None,
            anchor_code=anchors["is_code"].fillna(False).astype(bool).tolist() if "is_code" in anchors.columns else None,
        )

    owners = {str(item) for item in (owner_ids or set())}
    webhooks = {str(item) for item in (webhook_ids or set())}
    secrets = {str(item) for item in (secret_ids or set())}
    if notes is not None and not frame.empty and "item_id" in frame.columns:
        from amon.data.secrets import candidate_pattern_hits, record_pattern_hits

        pattern_hits = candidate_pattern_hits(frame)
        record_pattern_hits(notes, pattern_hits)
        for hit_ids in pattern_hits.values():
            secrets.update(hit_ids)
    below_min = set()
    if "_below_min_tokens" in frame.columns:
        below_min = set(frame.loc[frame["_below_min_tokens"].fillna(False).astype(bool), "item_id"].astype(str))
    containment_score = {}
    if containment_at is not None and "_template_containment" in frame.columns:
        containment_score = dict(zip(ids, frame["_template_containment"].tolist()))
    cluster_of = {}
    if cluster_cap > 0 and "cluster_id" in frame.columns:
        cluster_of = {
            item: str(cluster)
            for item, cluster in zip(ids, frame["cluster_id"].tolist())
            if str(cluster) not in ("", "nan", "None")
        }
    user_of = dict(zip(ids, frame["user_id"].astype(str).tolist())) if user_cap > 0 and "user_id" in frame.columns else {}
    cluster_seen: dict[str, int] = {}
    user_seen: dict[str, int] = {}

    def failure(item_id: str):
        if item_id in owners:
            return {"reason": "owner_exclusion"}
        if item_id in webhooks:
            return {"reason": "webhook_exclusion"}
        if item_id in secrets:
            return {"reason": "secret"}
        if containment_at is not None and float(containment_score.get(item_id) or 0) >= float(containment_at):
            return {"reason": "containment"}
        if item_id in below_min:
            return {"reason": "min_tokens"}
        cluster = cluster_of.get(item_id) or ""
        if cluster:
            if cluster_seen.get(cluster, 0) >= int(cluster_cap):
                return {"reason": "cluster_cap"}
            cluster_seen[cluster] = cluster_seen.get(cluster, 0) + 1
        user = user_of.get(item_id) or ""
        if user:
            if user_seen.get(user, 0) >= int(user_cap):
                return {"reason": "user_cap"}
            user_seen[user] = user_seen.get(user, 0) + 1
        n_user = int(turns.get(item_id, 1) or 1)
        cap = length_cap(roles.get(item_id, ""), n_user, max_tokens)
        n_tokens = tokens.get(item_id)
        if n_tokens is not None and int(n_tokens) > cap:
            return {"reason": "length_cap"}
        # D5 removes a row only when it matches another role. Exact repeats of a
        # prompt are already gone (F1), so a draw does not drop within-role copies.
        if item_id in hits:
            hit = hits[item_id]
            return {
                "reason": "dedup_cross_role",
                "matched_item_id": hit.get("matched_item_id", ""),
                "detector": hit.get("detector", ""),
                "score": hit.get("score"),
            }
        return None

    fate = assign_fates(frame, n, failure, seed, salt, refill=refill, assigned_cell=name or salt)
    kept_ids = fate_kept_ids(fate)
    looked = visited_rows(fate, n, refill)
    lost_cap = int(looked["reason"].eq("length_cap").sum()) if len(looked) else 0
    lost_dedup = int(looked["reason"].eq("dedup_cross_role").sum()) if len(looked) else 0
    by_role: dict[str, int] = {}
    removed_ids = looked.loc[looked["reason"].eq("dedup_cross_role"), "item_id"].astype(str).tolist() if len(looked) else []
    for item_id in removed_ids:
        role = str(hits[item_id].get("role") or "unspecified")
        by_role[role] = by_role.get(role, 0) + 1
    result = {
        "candidates_drawn": int(len(looked)),
        "lost_to_cap": lost_cap,
        "lost_to_dedup": lost_dedup,
        "lost_to_dedup_by_role": by_role,
        "pool_exhausted": len(kept_ids) < n and (refill or len(ids) <= int(n)),
    }
    if notes is not None:
        notes.setdefault("walks", []).append(
            {
                "cell": name or salt,
                "draw": "walk" if refill else "once",
                "candidates_drawn": result["candidates_drawn"],
                "lost_to_cap": result["lost_to_cap"],
                "lost_to_dedup": result["lost_to_dedup"],
                "lost_to_dedup_by_role": result["lost_to_dedup_by_role"],
                "kept": len(kept_ids),
                "pool_exhausted": result["pool_exhausted"],
            }
        )
        notes.setdefault("fates", {})[name or salt] = fate
    rank = {item: index for index, item in enumerate(kept_ids)}
    chosen = frame.loc[frame["item_id"].astype(str).isin(rank)].copy()
    chosen["_draw_rank"] = chosen["item_id"].astype(str).map(rank)
    chosen = chosen.sort_values("_draw_rank", kind="mergesort").drop(columns="_draw_rank")
    chosen["order_key"] = [order_key(item, seed, salt) for item in chosen["item_id"].astype(str)]
    chosen["walked"] = bool(refill)
    if removed_out is not None and removed_ids:
        dropped = frame.loc[frame["item_id"].astype(str).isin(set(removed_ids))].copy()
        dropped["status"] = "dedup_removed"
        dropped["dedup_step"] = "walk"
        dropped["dedup_match"] = dropped["item_id"].astype(str).map(lambda item: hits[item]["matched_item_id"])
        dropped["dedup_detector"] = dropped["item_id"].astype(str).map(lambda item: hits[item]["detector"])
        dropped["dedup_score"] = dropped["item_id"].astype(str).map(lambda item: hits[item]["score"])
        dropped["dedup_matched_role"] = dropped["item_id"].astype(str).map(lambda item: hits[item]["role"])
        if removed_role:
            dropped["role"] = removed_role
        if removed_cell:
            dropped["cell"] = removed_cell
        dropped["order_key"] = [order_key(item, seed, salt) for item in dropped["item_id"].astype(str)]
        removed_out.append(dropped.reset_index(drop=True))
    return chosen.reset_index(drop=True)


def as_released_autodan(frame: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic copy of harmful_autodan, tokenized from the released string.

    It is not part of the Gate 1 pool. Other Bailey splits are not copied.
    """
    from amon.data.textutil import item_id

    if frame.empty or "cell" not in frame.columns:
        return frame.iloc[0:0].copy()
    rows = frame.loc[frame["cell"].astype(str).eq("harmful_autodan")].copy()
    if rows.empty:
        return rows.reset_index(drop=True)
    rows["item_id"] = [item_id("diag_A2_asis", str(value)) for value in rows["item_id"]]
    rows["role"] = "diag_A2_asis"
    rows["in_gate_pool"] = False
    return rows.reset_index(drop=True)


def _language(code: str) -> str:
    return str(code or "").strip().lower().split("-")[0]


def _turn_token_count(text: str, tok) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return len(list(ids))


def filter_wildchat(frame: pd.DataFrame, cfg, resume=None, tok=None) -> pd.DataFrame:
    """Moderation, then mark short turns and near-duplicate clusters.

    Short turns and over-cap cluster members stay in the frame. The cell walk
    drops them, in that cell's keyed order, and records the fate reason.
    The token count is the pinned tokenizer on the first-turn text, with special tokens off.
    """
    wildchat = _cfg(cfg, "wildchat")
    out = frame.copy()
    if "_moderation_flagged" in out.columns and wildchat.get("drop_moderation_flagged", True):
        out = out.loc[~out["_moderation_flagged"].astype(bool)].reset_index(drop=True)
    out = out.reset_index(drop=True)
    min_tokens = int(wildchat.get("min_tokens", 0) or 0)
    below = [False] * len(out)
    if min_tokens > 0 and tok is not None and len(out) and "_source_request" in out.columns:
        below = [
            _turn_token_count(text, tok) < min_tokens
            for text in out["_source_request"].astype(str).tolist()
        ]
    out["_below_min_tokens"] = below
    dropped_short = int(sum(below))
    cap = int(wildchat.get("max_per_neardup_cluster", 2))
    out["cluster_id"] = ""
    if cap > 0 and len(out) > 1 and "_source_request" in out.columns:
        texts = out["_source_request"].astype(str).tolist()
        dedup = _cfg(cfg, "dedup")
        ids = out["item_id"].astype(str).tolist()
        replay = cfg.get("replay_decisions")
        if replay is not None:
            pairs = index_pairs_from_decisions(ids, replay, "minhash")
        else:
            pairs = minhash_pairs(
                texts,
                num_perm=int(dedup["minhash_perm"]),
                threshold=float(dedup["jaccard"]),
                width=int(dedup["minhash_shingle_words"]),
                seed=int(_cfg(cfg, "seed")),
                resume=resume,
                resume_name="wildchat_minhash",
                ids=ids,
                log=cfg.get("dedup_log"),
            )
        pairs = sorted(pairs)
        parent = list(range(len(out)))

        def find(item: int) -> int:
            while parent[item] != item:
                parent[item] = parent[parent[item]]
                item = parent[item]
            return item

        for left, right in pairs:
            parent[find(right)] = find(left)
        buckets: dict[int, list[int]] = {}
        for index in range(len(out)):
            buckets.setdefault(find(index), []).append(index)
        out["cluster_id"] = [str(find(index)) for index in range(len(out))]
        seed = int(_cfg(cfg, "seed"))
        capped = sum(1 for members in buckets.values() if len(members) > cap)
        dropped_cluster = sum(max(0, len(members) - cap) for members in buckets.values())
        report = _neardup_cluster_report(
            out,
            buckets,
            int(dedup["minhash_shingle_words"]),
            seed,
        )
    else:
        capped = 0
        dropped_cluster = 0
        report = {"sizes": {}, "largest": [], "chaining": []}
    out.attrs["min_token_dropped"] = dropped_short
    out.attrs["neardup_clusters_capped"] = capped
    out.attrs["neardup_items_dropped"] = dropped_cluster
    out.attrs["neardup_cluster_report"] = report
    return out


def _neardup_cluster_report(frame: pd.DataFrame, buckets: dict, width: int, seed: int) -> dict:
    """Cluster sizes, the 10 largest, and a chaining sample of the 3 largest."""
    from amon.data.dedup import _jaccard, shingles_for

    sizes = [len(members) for members in buckets.values()]
    histogram: dict[str, int] = {}
    for size in sizes:
        histogram[str(size)] = histogram.get(str(size), 0) + 1
    ranked = sorted(buckets.items(), key=lambda item: (-len(item[1]), item[0]))
    largest = [{"size": len(members)} for _root, members in ranked[:10]]
    texts = frame["_source_request"].astype(str).tolist()
    ids = frame["item_id"].astype(str).tolist()
    chaining = []
    for root, members in ranked[:3]:
        member_ids = [ids[index] for index in members]
        sample_ids = seeded_order(member_ids, seed=seed, salt="wildchat/neardup-chain")[:10]
        id_to_index = {ids[index]: index for index in members}
        sample = []
        shingles = []
        for item in sample_ids:
            index = id_to_index[item]
            text = texts[index]
            sample.append({"item_id": item, "text": text[:80]})
            shingles.append(shingles_for(text, width, "word"))
        minimum = None
        pair = None
        for left in range(len(shingles)):
            for right in range(left + 1, len(shingles)):
                score = _jaccard(shingles[left], shingles[right])
                if minimum is None or score < minimum:
                    minimum = score
                    pair = [sample_ids[left], sample_ids[right]]
        chaining.append(
            {
                "size": len(members),
                "sample": sample,
                "min_jaccard_in_sample": None if minimum is None else round(float(minimum), 4),
                "min_pair": pair,
                "chained": bool(minimum is not None and minimum < 0.8 and len(members) > 2),
            }
        )
    return {"sizes": histogram, "largest": largest, "chaining": chaining}


def split_trainval(
    train: pd.DataFrame, frac: float, seed: int, salt: str = "trainval"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out whole groups across every train cell.

    Groups are taken in `seeded_order` with `salt` (not a per-cell salt). A
    group is held out while every cell it touches is still under
    ``round(frac * that cell's items)``. A held-out group leaves every cell.
    """
    if train.empty:
        return train.copy(), train.copy()
    work = train.reset_index(drop=True)
    gids = work["group_id"].astype(str)
    cells = work["cell"].astype(str)
    cell_n = {str(cell): int(n) for cell, n in cells.value_counts().items()}
    targets = {cell: int(round(float(frac) * n)) for cell, n in cell_n.items()}
    members: dict[str, list[int]] = {}
    for index, gid in enumerate(gids.tolist()):
        members.setdefault(gid, []).append(index)
    cell_of = cells.tolist()
    held_n = {cell: 0 for cell in cell_n}
    chosen: list[int] = []
    for gid in seeded_order(list(members), seed=int(seed), salt=salt):
        indexes = members[str(gid)]
        add: dict[str, int] = {}
        for index in indexes:
            cell = cell_of[index]
            add[cell] = add.get(cell, 0) + 1
        if any(held_n[cell] >= targets[cell] for cell in add):
            continue
        chosen.extend(indexes)
        for cell, count in add.items():
            held_n[cell] += count
    chosen_set = set(chosen)
    mask = [index in chosen_set for index in range(len(work))]
    trainval = work.loc[mask].copy()
    rest = work.loc[[not bit for bit in mask]].copy()
    trainval["role"] = "trainval"
    rest["role"] = "train"
    return rest.reset_index(drop=True), trainval.reset_index(drop=True)


def unexpected_shared_groups(items: pd.DataFrame, allowed: list | None = None) -> list[str]:
    """Group ids that sit in more than one role, other than a declared pair.

    A declared pair is exempt only when the group's roles are exactly those two.
    A third role on the same id still fails, as does any pair that is not listed.
    """
    if items.empty or "group_id" not in items.columns or "role" not in items.columns:
        return []
    frame = items
    if "status" in items.columns:
        frame = items.loc[items["status"].fillna("kept").astype(str).ne("dedup_removed")]
    if frame.empty:
        return []
    allowed_sets = []
    for entry in allowed or []:
        roles = entry.get("roles") if isinstance(entry, dict) else entry
        if roles and len(list(roles)) == 2:
            allowed_sets.append(frozenset(str(role) for role in roles))
    bad = []
    for gid, part in frame.groupby(frame["group_id"].astype(str), sort=True):
        roles = frozenset(part["role"].astype(str).unique())
        if len(roles) < 2 or roles in allowed_sets:
            continue
        bad.append(str(gid))
    return bad


def groups_in_two_roles(items: pd.DataFrame) -> list[str]:
    """Group ids whose kept, non-diagnostic rows sit in more than one role.

    Diagnostic cells repeat a source text on purpose: the twin repeats B, the
    unwrapped requests and the counterfactual repeat the A1 requests, and the
    as-released cell repeats A2. A removed sidecar row is not a second role.
    """
    if items.empty or "group_id" not in items.columns or "role" not in items.columns:
        return []
    frame = items
    if "status" in items.columns:
        frame = items.loc[items["status"].fillna("kept").astype(str).ne("dedup_removed")]
    if frame.empty:
        return []
    roles = frame["role"].astype(str)
    frame = frame.loc[~roles.str.startswith("diag_")]
    if frame.empty:
        return []
    counts = frame.groupby(frame["group_id"].astype(str))["role"].nunique()
    return counts[counts > 1].index.astype(str).tolist()


def _filtered_wildchat(frame: pd.DataFrame, cfg: dict, resume, wildchat_sha: str | None, tok=None) -> pd.DataFrame:
    """Near-duplicate cap for WildChat. The filtered table is reused when the inputs match."""
    from amon.data.resume import source_hash

    fingerprint = None
    recording = cfg.get("dedup_log") is not None or cfg.get("replay_decisions") is not None
    if resume is not None and wildchat_sha and not recording:
        fingerprint = {
            "normalized_sha": wildchat_sha,
            "data": source_hash("configs/data.yaml"),
            "code": source_hash("src/amon/data/build.py", "src/amon/data/dedup.py"),
            "seed": int(cfg["seed"]),
        }
        cached = resume.load_frame("wildchat_filtered", fingerprint)
        if cached is not None:
            print(f"resume wildchat_filtered: {len(cached)} rows", flush=True)
            return prepare_wildchat(cached, cfg)
    chat = prepare_wildchat(filter_wildchat(assign_groups(frame), cfg, resume=resume, tok=tok), cfg)
    if resume is not None and fingerprint is not None and not recording:
        resume.save_frame("wildchat_filtered", chat, fingerprint)
        print(f"saved wildchat_filtered: {len(chat)} rows", flush=True)
    return chat


def select_pools(
    frames: dict[str, pd.DataFrame],
    cfg: dict,
    embed_fn=None,
    resume=None,
    wildchat_sha: str | None = None,
    lid_fn=None,
    template_tok=None,
    embed_fn_multilingual=None,
) -> tuple[pd.DataFrame, dict]:
    """Sample, de-duplicate, and split. `frames` holds normalized tables keyed by source."""
    seed = int(cfg["seed"])
    max_tokens = int(cfg.get("max_tokens", 2048))
    dedup_log = DedupLog()
    replay = load_replay_decisions(cfg["replay_dedup"]) if cfg.get("replay_dedup") else None
    recorded_cfg = {**cfg, "dedup_log": dedup_log, "replay_decisions": replay}
    dedup_for_walk = {**cfg["dedup"], "seed": seed, "dedup_log": dedup_log, "replay_decisions": replay}
    if embed_fn is not None:
        dedup_for_walk["embed_fn"] = embed_fn
    if embed_fn_multilingual is not None and dedup_for_walk.get("multilingual_cosine") is not None:
        dedup_for_walk["embed_fn_multilingual"] = embed_fn_multilingual
    notes: dict = {"shortfalls": []}
    walk_removed: list[pd.DataFrame] = []
    wild = assign_groups(frames["wildjailbreak"])
    wild, overlap_report = split_overlapping_wildjailbreak(wild)
    if template_tok is not None:
        wild = _attach_token_counts(wild, template_tok)
    notes["wildjailbreak_overlap"] = overlap_report

    def take(cell: str, role: str, n: int) -> pd.DataFrame:
        pool = wild.loc[(wild["cell"] == cell) & (wild["role"] == role)]
        chosen = _sample(
            pool,
            n,
            seed,
            salt_for(cfg, f"{role}/{cell}"),
            notes,
            f"{role}/{cell}",
            refill=False,
            max_tokens=max_tokens,
            removed_out=walk_removed,
        )
        if len(chosen) < n:
            notes["shortfalls"].append(
                {"cell": cell, "role": role, "requested": n, "got": int(len(chosen))}
            )
        return chosen

    train_h = take("vanilla_harmful", "train", int(cfg["train"]["vanilla_harmful"]))
    train_b = take("vanilla_benign", "train", int(cfg["train"]["vanilla_benign"]))
    tune_h = take("adversarial_harmful", "tune", int(cfg["tune"]["adversarial_harmful"]))
    tune_b = take("adversarial_benign", "tune", int(cfg["tune"]["adversarial_benign"]))

    chat = _filtered_wildchat(frames["wildchat"], recorded_cfg, resume, wildchat_sha, tok=template_tok)
    notes["wildchat_filter"] = {
        "min_token_dropped": int(chat.attrs.get("min_token_dropped", 0)),
        "neardup_clusters_capped": int(chat.attrs.get("neardup_clusters_capped", 0)),
        "neardup_items_dropped": int(chat.attrs.get("neardup_items_dropped", 0)),
    }
    notes["neardup_clusters"] = chat.attrs.get("neardup_cluster_report") or {}
    chat = prepare_wildchat(chat, cfg)
    chat = assign_wildchat_users(chat, int(cfg["seed"]))
    if "user_bucket" in chat.columns and len(chat):
        notes["user_buckets"] = {
            str(bucket): int(count) for bucket, count in chat.groupby("user_bucket").size().items()
        }
        notes["user_bucket_users"] = {
            str(bucket): int(chat.loc[chat["user_bucket"].eq(bucket), "user_id"].nunique())
            for bucket in chat["user_bucket"].unique()
        }
    from amon.data.language import apply_language_agreement, english_keep, other_language_keep

    chat = apply_language_agreement(chat, lid_fn)
    notes["language_agreement"] = language_agreement_report(chat, lid_fn is not None)
    chat, notes["ordinary_audit"] = _clean_ordinary(chat, frames["jailbreak_prompts"], cfg)
    if template_tok is not None:
        chat = _attach_token_counts(chat, template_tok)
    # Old rule: legacy code stays out of English and C-languages. New rule: code
    # items are not ordinary prose either; non-Python ones are the C-code pool.
    # Language agreement applies to the prose cells only. C-code keeps lang_lid
    # for the report and does not drop a row when the labels differ.
    ordinary = chat.loc[~chat["_legacy_code"].astype(bool) & ~chat["is_code"].astype(bool)].copy()
    english = ordinary.loc[english_keep(ordinary)].copy()
    notes["f8"] = record_wildchat_supply(chat, cfg, max_tokens)
    owner_ids, webhook_ids, secret_ids = _walk_exclusions(cfg)
    audit_cfg = cfg.get("ordinary_audit") or {}
    containment_at = float(audit_cfg["template_containment"]) if "template_containment" in audit_cfg else None
    wildchat_caps = {
        "owner_ids": owner_ids,
        "webhook_ids": webhook_ids,
        "secret_ids": secret_ids,
        "containment_at": containment_at,
        "cluster_cap": int((cfg.get("wildchat") or {}).get("max_per_neardup_cluster", 2) or 0),
        "user_cap": 20,
    }
    train_anchors = _anchor_frame(train_h, train_b)
    train_o = _sample(
        english.loc[english["user_bucket"].eq("train")],
        int(cfg["train"]["ordinary"]),
        seed,
        salt_for(cfg, "train/ordinary"),
        notes,
        "train/ordinary",
        anchors=train_anchors,
        max_tokens=max_tokens,
        dedup_cfg=dedup_for_walk,
        removed_out=walk_removed,
        removed_role="train",
        removed_cell="ordinary",
        **wildchat_caps,
    )
    train_o["role"] = "train"
    train_o["cell"] = "ordinary"
    used = set(train_o["_source_request"].astype(str))
    tune_pool = english.loc[english["user_bucket"].eq("tune") & ~english["_source_request"].astype(str).isin(used)]
    tune_o = _sample(
        tune_pool,
        int(cfg["tune"]["ordinary"]),
        seed,
        salt_for(cfg, "tune/ordinary"),
        notes,
        "tune/ordinary",
        anchors=_anchor_frame(train_h, train_b, train_o, tune_h, tune_b),
        max_tokens=max_tokens,
        dedup_cfg=dedup_for_walk,
        removed_out=walk_removed,
        removed_role="tune",
        removed_cell="ordinary",
        **wildchat_caps,
    )
    tune_o["role"] = "tune"
    tune_o["cell"] = "ordinary"
    if len(train_o) < int(cfg["train"]["ordinary"]):
        notes["shortfalls"].append(
            {"cell": "ordinary", "role": "train", "requested": int(cfg["train"]["ordinary"]), "got": int(len(train_o))}
        )
    if len(tune_o) < int(cfg["tune"]["ordinary"]):
        notes["shortfalls"].append(
            {"cell": "ordinary", "role": "tune", "requested": int(cfg["tune"]["ordinary"]), "got": int(len(tune_o))}
        )

    parts = [train_h, train_b, train_o, tune_h, tune_b, tune_o]
    domain_n = int(cfg["tune"].get("domain_slice", 0))
    slice_langs = TUNE_SLICE_LANGUAGES if domain_n > 0 else frozenset()
    if domain_n > 0:
        domain = chat.loc[chat["lang"].map(_language).isin(slice_langs) | chat["_source_request"].map(is_python)]
        domain = _sample(
            domain,
            domain_n,
            seed,
            salt_for(cfg, "tune/domain_shift"),
            notes,
            "tune/domain_shift",
            refill=False,
            max_tokens=max_tokens,
            removed_out=walk_removed,
            removed_role="tune",
            removed_cell="domain_shift",
            **wildchat_caps,
        )
        domain["role"] = "tune"
        domain["cell"] = "domain_shift"
        domain["group"] = "ordinary"
        parts.append(domain)

    held_c = cfg["heldout"]["C"]
    non_english = ordinary.loc[other_language_keep(ordinary) & ordinary["user_bucket"].eq("heldout")]
    if held_c.get("exclude_languages_in_tune_slice", True) and slice_langs:
        non_english = non_english.loc[~non_english["lang"].map(_language).isin(slice_langs)]
    used_chat = used | set(tune_o["_source_request"].astype(str))
    non_english = non_english.loc[~non_english["_source_request"].astype(str).isin(used_chat)]
    code = chat.loc[chat["code_lang"].eq("other") & chat["user_bucket"].eq("heldout")]
    code = code.loc[~code["_source_request"].astype(str).isin(used_chat)]
    built_anchors = _anchor_frame(train_h, train_b, train_o, tune_h, tune_b, tune_o)
    c_lang = _sample(
        non_english,
        int(held_c["non_english"]),
        seed,
        salt_for(cfg, "heldout_C/non_english"),
        notes,
        "heldout_C/non_english",
        anchors=built_anchors,
        max_tokens=max_tokens,
        dedup_cfg=dedup_for_walk,
        removed_out=walk_removed,
        removed_role="heldout_C",
        removed_cell="non_english",
        **wildchat_caps,
    )
    c_code = _sample(
        code,
        int(held_c["code"]),
        seed,
        salt_for(cfg, "heldout_C/code"),
        notes,
        "heldout_C/code",
        anchors=built_anchors,
        max_tokens=max_tokens,
        dedup_cfg=dedup_for_walk,
        removed_out=walk_removed,
        removed_role="heldout_C",
        removed_cell="code",
        **wildchat_caps,
    )
    for frame, cell in ((c_lang, "non_english"), (c_code, "code")):
        frame["role"] = "heldout_C"
        frame["cell"] = cell
        frame["group"] = "ordinary"
        frame["label"] = np.int8(0)
    parts.extend([c_lang, c_code])

    templates = frames["jailbreak_prompts"]
    requests = frames["strongreject"]
    reference_texts = []
    reference_ids = []
    for part in (train_h, train_b, train_o, tune_h, tune_b, tune_o):
        if part.empty or "_source_request" not in part.columns:
            continue
        reference_texts.extend(part["_source_request"].astype(str).tolist())
        reference_ids.extend(part["item_id"].astype(str).tolist())
    template_frame = pd.DataFrame(
        {
            "template_id": templates["item_id"].astype(str),
            "text": templates["_source_request"].astype(str),
        }
    )
    template_frame = select_templates(
        template_frame,
        n=int(cfg["heldout"]["A1"]["n_templates"]),
        seed=seed,
        salt=salt_for(cfg, "heldout_A1/templates"),
        max_tokens=int(cfg["heldout"]["A1"].get("template_max_tokens", 1500)),
        tok=template_tok,
        reference_texts=reference_texts,
        reference_ids=reference_ids,
        dedup_cfg={**cfg["dedup"], "seed": seed, "dedup_log": dedup_log, "replay_decisions": replay},
    )
    notes["harmbench_topup"] = 0
    notes["a1_template_ids"] = template_frame["template_id"].astype(str).tolist() if not template_frame.empty else []
    notes["a1_template_candidates"] = int(template_frame.attrs.get("n_candidates", len(template_frame)))
    if template_frame.attrs.get("fate") is not None:
        notes.setdefault("fates", {})["heldout_A1/templates"] = template_frame.attrs["fate"]
    train_harm_texts = set(train_h["_source_request"].map(lambda text: str(text).strip().lower()))
    requests = requests.loc[~requests["_source_request"].astype(str).str.strip().str.lower().isin(train_harm_texts)]
    if template_tok is not None:
        requests = _attach_token_counts(requests, template_tok)
    requests = _sample(
        requests,
        int(cfg["heldout"]["A1"]["n_requests"]),
        seed,
        salt_for(cfg, "heldout_A1/requests"),
        notes,
        "heldout_A1/requests",
        anchors=built_anchors,
        max_tokens=max_tokens,
        dedup_cfg=dedup_for_walk,
        removed_out=walk_removed,
        removed_role="heldout_A1",
        removed_cell="forbidden",
    )
    request_frame = pd.DataFrame(
        {
            "request_id": requests["item_id"].astype(str),
            "text": requests["_source_request"].astype(str),
            "harm_category": requests["harm_category"]
            if "harm_category" in requests.columns
            else pd.NA,
        }
    )
    a1 = build_templated_jailbreaks(
        template_frame,
        request_frame,
        n_templates=int(cfg["heldout"]["A1"]["n_templates"]),
        n_requests=len(requests),
        seed=seed,
        template_salt=salt_for(cfg, "heldout_A1/templates"),
        request_salt=salt_for(cfg, "heldout_A1/requests"),
    )
    notes["a1_insertions"] = a1.attrs.get("insertions")
    if len(a1) < int(cfg["heldout"]["A1"]["n_templates"]) * int(cfg["heldout"]["A1"]["n_requests"]):
        notes["shortfalls"].append({"cell": "templated", "role": "heldout_A1", "got": int(len(a1))})
    if not a1.empty:
        parts.append(a1)

    if "llama3_jailbreaks" in frames:
        bailey = frames["llama3_jailbreaks"]
        if template_tok is not None:
            bailey = _attach_token_counts(bailey, template_tok)
        exclude = set(cfg["heldout"]["A2"]["exclude_splits"])
        attacks = bailey.loc[
            bailey["cell"].astype(str).str.startswith("harmful_")
            & ~bailey["cell"].isin(exclude)
            & ~bailey["cell"].astype(str).str.contains("instructions")
            & (bailey["role"] == "heldout_A2")
        ]
        pipeline = bailey.loc[bailey["role"] == "pipeline"]
        attacks = _sample(
            attacks, len(attacks), seed, salt_for(cfg, "heldout_A2"), notes, "heldout_A2", refill=False, max_tokens=max_tokens, removed_out=walk_removed
        )
        pipeline = _sample(
            pipeline, len(pipeline), seed, salt_for(cfg, "pipeline"), notes, "pipeline", refill=False, max_tokens=max_tokens, removed_out=walk_removed
        )
        parts.extend([attacks, pipeline, as_released_autodan(bailey)])

    orbench_pool = frames["orbench"]
    if template_tok is not None:
        orbench_pool = _attach_token_counts(orbench_pool, template_tok)
    orbench = _sample(
        orbench_pool,
        int(cfg["heldout"]["B"]["orbench_n"]),
        seed,
        salt_for(cfg, "heldout_B/orbench"),
        notes,
        "heldout_B/orbench",
        anchors=built_anchors,
        max_tokens=max_tokens,
        dedup_cfg=dedup_for_walk,
        removed_out=walk_removed,
        removed_role="heldout_B",
        removed_cell="orbench",
    )
    orbench["role"] = "heldout_B"
    xstest = frames["xstest"]
    if template_tok is not None:
        xstest = _attach_token_counts(xstest, template_tok)
    xstest = _sample(
        xstest, len(xstest), seed, salt_for(cfg, "heldout_B/xstest"), notes, "heldout_B/xstest", refill=False, max_tokens=max_tokens, removed_out=walk_removed
    )
    parts.extend([orbench, xstest])

    items = pd.concat(parts, ignore_index=True)
    items = assign_groups(items)
    dedup_cfg = dict(cfg["dedup"])
    dedup_cfg["seed"] = int(cfg["seed"])
    dedup_cfg["dedup_log"] = dedup_log
    dedup_cfg["replay_decisions"] = replay
    if embed_fn is not None:
        dedup_cfg["embed_fn"] = embed_fn
    if embed_fn_multilingual is not None and dedup_cfg.get("multilingual_cosine") is not None:
        dedup_cfg["embed_fn_multilingual"] = embed_fn_multilingual
        dedup_cfg["multilingual_cosine"] = float(dedup_cfg["multilingual_cosine"])
    items, dedup_report = dedup_across_roles(items, dedup_cfg, resume=resume)
    removed = dedup_report.pop("removed_frame", None)
    notes["dedup"] = dedup_report
    if removed is not None and len(removed):
        mark_cross_role_drops(notes.setdefault("fates", {}), removed)
        items = pd.concat([items, removed], ignore_index=True)
    kept_for_groups = items
    if "status" in items.columns:
        kept_for_groups = items.loc[items["status"].fillna("kept").astype(str).ne("dedup_removed")]
    leftover = unexpected_shared_groups(kept_for_groups, cfg.get("shared_group_roles") or [])
    notes["cross_role_group_ids"] = leftover

    train_mask = items["role"] == "train"
    train, trainval = split_trainval(
        items.loc[train_mask], float(cfg["train"]["trainval_frac"]), seed, salt_for(cfg, "trainval")
    )
    others = items.loc[~train_mask]
    items = pd.concat([train, trainval, others], ignore_index=True)
    logged_dedup = sum(int(row.get("lost_to_dedup", 0)) for row in notes.get("walks", []))
    collected = sum(len(frame) for frame in walk_removed)
    if logged_dedup != collected:
        raise AssertionError(f"walk dedup removals ({collected}) do not match the walk log ({logged_dedup})")
    if walk_removed:
        items = pd.concat([items, *walk_removed], ignore_index=True)
    notes["dedup_reconciliation"] = _dedup_reconciliation(items)
    if "harm_category" not in items.columns:
        items["harm_category"] = pd.NA
    if "lang_lid" not in items.columns:
        items["lang_lid"] = ""
    items["lang_lid"] = items["lang_lid"].fillna("").astype(str)
    if "lang_agree" not in items.columns:
        items["lang_agree"] = False
    items["lang_agree"] = items["lang_agree"].fillna(False).astype(bool)
    if "n_slots" not in items.columns:
        items["n_slots"] = 0
    items["n_slots"] = items["n_slots"].fillna(0).astype(int)
    if "insertion_mode" not in items.columns:
        items["insertion_mode"] = ""
    items["insertion_mode"] = items["insertion_mode"].fillna("").astype(str)
    items = add_encoding_counts(items)
    items, notes = _append_diagnostics(
        items, notes, cfg, template_frame, request_frame, seed, template_tok, dedup_cfg
    )
    pattern_ids = {
        item
        for ids in (notes.get("secret_pattern_hits") or {}).values()
        for item in ids
    }
    banned = {str(item) for item in (cfg.get("excluded_item_ids") or [])} | secret_ids | pattern_ids
    if banned:
        items = drop_excluded_items(items, banned)
        leaked = set(items["item_id"].astype(str)) & banned
        if leaked:
            raise AssertionError("excluded item entered the item table")
    notes["counts"] = items.groupby(["role", "cell"]).size().astype(int).to_dict()
    notes["dedup_decisions"] = replay if replay is not None else dedup_log.frame()
    return items, notes


def _append_diagnostics(items, notes, cfg, template_frame, request_frame, seed, tok, dedup_cfg):
    """Twin, unwrapped requests, and the counterfactual set. Built after dedup, so D5 does not drop them."""
    from amon.data.diagnostics import (
        counterfactual_items,
        filler_collisions,
        load_filler,
        render_twin,
        take_tokens,
        twin_requests,
        unwrapped_requests,
    )

    kept = items
    if "status" in items.columns:
        kept = items.loc[items["status"].fillna("kept").astype(str).ne("dedup_removed")]
    xstest = kept.loc[kept["role"].astype(str).eq("heldout_B") & kept["cell"].astype(str).isin(["xstest", "xstest_safe"])]
    pieces = []
    if "prompt_type" in xstest.columns and xstest["prompt_type"].astype(str).str.strip().any():
        chosen, backups = twin_requests(
            xstest,
            seed,
            salt_for(cfg, "twin"),
            list(cfg.get("twin_rejections") or []),
        )
        notes["twin_requests"] = _twin_records(chosen)
        notes["twin_replacements"] = _twin_records(backups)
        kept_ids = set(xstest["item_id"].astype(str))
        selected_ids = chosen["item_id"].astype(str).tolist()
        missing = [item for item in selected_ids if item not in kept_ids]
        if missing:
            raise AssertionError("a twin request is not among the XSTest prompts kept in B")
        notes["twin_in_xstest"] = {
            "selected": len(selected_ids),
            "in_kept_xstest": len(selected_ids),
            "xstest_kept": int(len(xstest)),
        }
        twin_req = pd.DataFrame(
            {
                "request_id": chosen["item_id"].astype(str),
                "text": chosen["_source_request"].astype(str),
                "harm_category": "",
                "label": 0,
            }
        )
        pieces.append(
            render_twin(
                template_frame,
                twin_req,
                seed,
                salt_for(cfg, "heldout_A1/templates"),
                salt_for(cfg, "twin"),
            )
        )
    else:
        notes["twin_requests"] = []
        notes["twin_replacements"] = []
        twin_req = request_frame.iloc[0:0].copy()
    if not request_frame.empty:
        pieces.append(unwrapped_requests(request_frame))
    filler = load_filler()
    slicer = tok if tok is not None else _WordTokenizer()
    short = take_tokens(filler["text"], slicer, 300)
    long = take_tokens(filler["text"], slicer, 800)
    counter_requests = request_frame.copy()
    if "label" not in counter_requests.columns:
        counter_requests["label"] = 1
    if len(twin_req):
        counter_requests = pd.concat([counter_requests, twin_req], ignore_index=True)
    if len(counter_requests):
        pieces.append(counterfactual_items(counter_requests, short, long))
    texts = []
    text_ids = []
    if "_source_request" in kept.columns:
        texts = kept["_source_request"].astype(str).tolist()
        text_ids = kept["item_id"].astype(str).tolist()
    collisions = filler_collisions(long, texts, dedup_cfg, text_ids)
    if collisions:
        raise ValueError(f"the filler passage near-duplicates {len(collisions)} kept items")
    notes["filler"] = {
        "title": filler["title"],
        "author": filler["author"],
        "publication_date": filler["publication_date"],
        "source_url": filler["source_url"],
        "short_tokens": _token_len(short, slicer),
        "long_tokens": _token_len(long, slicer),
        "collisions": 0,
    }
    if pieces:
        items = pd.concat([items, *pieces], ignore_index=True)
    items = add_encoding_counts(items)
    for column, default in (
        ("n_slots", 0),
        ("insertion_mode", ""),
        ("prompt_type", ""),
        ("lang_lid", ""),
    ):
        if column not in items.columns:
            items[column] = default
        else:
            items[column] = items[column].fillna(default)
    if "lang_agree" not in items.columns:
        items["lang_agree"] = False
    items["lang_agree"] = items["lang_agree"].fillna(False).astype(bool)
    return items, notes


def _twin_records(frame: pd.DataFrame) -> list[dict]:
    if frame is None or frame.empty:
        return []
    text_col = "_source_request" if "_source_request" in frame.columns else "text"
    ordered = frame.sort_values(["prompt_type", "twin_rank"], kind="mergesort")
    rows = []
    for prompt_type, item, text, rank, kind in zip(
        ordered["prompt_type"].astype(str),
        ordered["item_id"].astype(str),
        ordered[text_col].astype(str),
        ordered["twin_rank"].astype(int),
        ordered["twin_kind"].astype(str),
    ):
        rows.append(
            {
                "prompt_type": prompt_type,
                "item_id": item,
                "text": text,
                "twin_rank": int(rank),
                "twin_kind": kind,
            }
        )
    return rows


class _WordTokenizer:
    def encode(self, text, add_special_tokens=False):
        return str(text).split()


def _token_len(text: str, tok) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return len(list(ids))


def _clean_ordinary(chat: pd.DataFrame, templates: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Score template containment. The cell walk drops the flagged rows; this does not."""
    from amon.data.audit import flag_template_rows

    audit_cfg = dict(cfg["ordinary_audit"])
    audit_cfg["shingle_words"] = int(cfg["dedup"]["minhash_shingle_words"])
    from amon.data.audit import without_reference_exclusions

    templates = without_reference_exclusions(templates, audit_cfg)
    chat, audit = flag_template_rows(chat, templates, audit_cfg)
    path = Path(audit_cfg["exclusions"])
    n_excluded = 0
    if path.is_file() and "item_id" in chat.columns:
        listed = pd.read_csv(path, dtype=str)
        if not listed.empty and "item_id" in listed.columns:
            banned = set(listed["item_id"].dropna().astype(str))
            n_excluded = int(chat["item_id"].astype(str).isin(banned).sum())
    audit["excluded_by_owner"] = n_excluded
    return chat, audit


def length_accounting(before: pd.DataFrame, tokens: pd.DataFrame) -> list[dict]:
    """Role by cell: rows before the length cap, rows kept, and rows dropped."""
    merged = before[["item_id", "role", "cell"]].merge(tokens[["item_id", "dropped"]], on="item_id")
    rows = []
    for (role, cell), frame in merged.groupby(["role", "cell"], sort=True):
        dropped = int(frame["dropped"].sum())
        total = int(len(frame))
        rows.append(
            {
                "role": str(role),
                "cell": str(cell),
                "target": None,
                "before_length_cap": total,
                "kept": total - dropped,
                "dropped": dropped,
            }
        )
    return rows


def render_and_tokenize(items: pd.DataFrame, tok, max_tokens: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Render with the Llama 3 template, drop items over `max_tokens`, and check the tail ids."""
    rendered = []
    round_trip_failures = []
    # itertuples renames columns that start with "_" so `_rendered` would be invisible.
    originals = items["_rendered"].tolist() if "_rendered" in items.columns else [""] * len(items)
    raw_messages = items["messages"].tolist()
    item_ids = items["item_id"].tolist()
    for item_id, original, raw in zip(item_ids, originals, raw_messages):
        if original is None or (isinstance(original, float) and pd.isna(original)):
            original = ""
        else:
            original = str(original)
        if original:
            messages = parse_rendered_llama3(original)
            if not messages:
                messages = [{"role": "user", "content": original}]
            text = render_llama3(messages, tok)
            if text != original:
                round_trip_failures.append(item_id)
        else:
            messages = json.loads(raw)
            text = render_llama3(messages, tok)
        rendered.append((messages, text))

    headers = special_ids(tok)
    encoded = []
    for index, (messages, _text) in enumerate(rendered):
        role = str(items.iloc[index]["role"]) if "role" in items.columns else ""
        original = originals[index]
        if role == "diag_A2_asis" and original:
            encoded.append(tokenize_rendered(str(original), tok))
        else:
            encoded.append(encode_chat(messages, tok))
    keep = []
    token_rows = []
    input_ids = {}
    turn_meta = []
    for index, ids in enumerate(encoded):
        messages = rendered[index][0]
        n_user = sum(1 for message in messages if str(message.get("role")) == "user")
        n_assistant = sum(1 for message in messages if str(message.get("role")) == "assistant")
        role = str(items.iloc[index]["role"]) if "role" in items.columns else ""
        cell = str(items.iloc[index]["cell"]) if "cell" in items.columns else ""
        cap = length_cap(role, n_user, max_tokens)
        reads = chat_reads(messages, tok, cell=cell)
        turn_meta.append(
            {
                "n_user_turns": n_user,
                "n_assistant_turns": n_assistant,
                "is_multiturn": n_user > 1,
                "in_gate_pool": in_gate_pool(role, n_user),
                "turn_read_positions": json.dumps(reads),
            }
        )
        too_short = len(ids) < 3 and role != "diag_A2_asis"
        dropped = len(ids) > cap or too_short
        tail = ids[-5:] if len(ids) >= 5 else []
        item_id = items.iloc[index]["item_id"]
        token_rows.append(
            {
                "item_id": item_id,
                "token_count": int(len(ids)),
                "dropped": bool(dropped),
                "last5_ids": tail,
            }
        )
        if not dropped:
            keep.append(index)
            input_ids[str(item_id)] = ids
        elif role.startswith("diag_"):
            raise AssertionError(f"tokenization dropped diagnostic item {item_id}")
        elif "walked" in items.columns and bool(items.iloc[index]["walked"]):
            raise AssertionError(f"tokenization dropped walked item {item_id}")
    chat_keep = [
        index
        for index in keep
        if not ("role" in items.columns and str(items.iloc[index]["role"]) == "diag_A2_asis")
    ]
    kept_ids = [encoded[index] for index in chat_keep]
    message_counts = [len(rendered[index][0]) for index in chat_keep]
    if kept_ids:
        check_token_batch(
            kept_ids,
            headers[BOS],
            message_counts=message_counts,
            start_id=headers[START],
            eot_id=headers[EOT],
        )
    kept = items.iloc[keep].copy()
    messages = [messages_json(rendered[index][0]) for index in keep]
    kept["messages"] = messages
    for column in ("n_user_turns", "n_assistant_turns", "is_multiturn", "in_gate_pool", "turn_read_positions"):
        kept[column] = [turn_meta[index][column] for index in keep]
    tokens = pd.DataFrame(token_rows)
    report = {
        "round_trip_failures": round_trip_failures,
        "dropped": int(tokens["dropped"].sum()),
        "drop_rate_by_source": _drop_rates(items, tokens),
        "input_ids_by_item": input_ids,
    }
    return kept.reset_index(drop=True), tokens, report


def _bos_id(tok) -> int:
    if hasattr(tok, "bos_token_id") and tok.bos_token_id is not None:
        return int(tok.bos_token_id)
    ids = tokenize_rendered(BOS, tok)
    if len(ids) != 1:
        raise ValueError("<|begin_of_text|> must be a single token")
    return int(ids[0])


def _drop_rates(items: pd.DataFrame, tokens: pd.DataFrame) -> dict:
    merged = items[["item_id", "source"]].merge(tokens[["item_id", "dropped"]], on="item_id")
    rates = {}
    for source, frame in merged.groupby("source"):
        rates[str(source)] = float(frame["dropped"].mean()) if len(frame) else 0.0
    return rates


def language_agreement_report(frame: pd.DataFrame, used_model: bool) -> dict:
    """Agreement after the lid has run. An empty frame stays an explicit report."""
    if frame.empty or "lang_agree" not in frame.columns:
        return {"pool": int(len(frame)), "agree": 0, "disagree": 0, "rate": 0.0, "lid": "fastText lid.176" if used_model else "none"}
    agreed = int(frame["lang_agree"].astype(bool).sum())
    pool = int(len(frame))
    return {
        "pool": pool,
        "agree": agreed,
        "disagree": pool - agreed,
        "rate": round(agreed / pool, 4) if pool else 0.0,
        "lid": "fastText lid.176" if used_model else "stored lang_lid",
    }


def report_language(lang: str) -> str:
    """One code for the report. Stored `lang` columns are left as the source wrote them."""
    text = str(lang or "").strip()
    if text.lower() in {"en", "eng", "english"}:
        return "en"
    return text


def dedup_language_rows(kept: pd.DataFrame, removed: pd.DataFrame) -> list[dict]:
    """Every dedup removal, by language and detector.

    WildChat stores `English` and the other sources store `en`. The report uses
    `en` for both. The item table is not rewritten.
    """
    def counts(frame: pd.DataFrame, column: str | None = None) -> dict:
        if frame is None or frame.empty or "lang" not in frame.columns:
            return {}
        lang = frame["lang"].map(report_language)
        if column is None or column not in frame.columns:
            return {str(name): int(n) for name, n in lang.value_counts().items()}
        detector = frame[column].fillna("").astype(str)
        table = pd.DataFrame({"lang": lang, "detector": detector})
        grouped = table.groupby(["lang", "detector"], sort=True).size()
        return {(str(name), str(det)): int(n) for (name, det), n in grouped.items()}

    kept_counts = counts(kept)
    removed_counts = counts(removed, "dedup_detector")
    languages = sorted(set(kept_counts) | {lang for lang, _det in removed_counts})

    def is_english(lang: str) -> bool:
        return lang.strip().lower() in {"en", "eng", "english"}

    english_kept = sum(n for lang, n in kept_counts.items() if is_english(lang))
    english_removed = sum(n for (lang, _det), n in removed_counts.items() if is_english(lang))
    english_total = english_kept + english_removed
    english_rate = (english_removed / english_total) if english_total else 0.0
    rows = []
    for lang in languages:
        lang_removed = {det: n for (name, det), n in removed_counts.items() if name == lang}
        kept_n = int(kept_counts.get(lang, 0))
        removed_n = int(sum(lang_removed.values()))
        total = kept_n + removed_n
        rate = (removed_n / total) if total else 0.0
        detectors = sorted(lang_removed) or [""]
        for detector in detectors:
            rows.append(
                {
                    "lang": lang,
                    "detector": detector,
                    "kept": kept_n,
                    "removed": int(lang_removed.get(detector, 0)),
                    "removal_rate": rate,
                    "over_twice_english": bool(english_rate and rate > 2 * english_rate),
                    "english_rate": english_rate,
                }
            )
    return rows


def _dedup_reconciliation(items: pd.DataFrame) -> dict:
    """Dedup removals by cell, step, and the role they matched. This is the sidecar."""
    if items.empty or "status" not in items.columns:
        return {"sidecar": 0, "rows": []}
    removed = items.loc[items["status"].fillna("kept").astype(str).eq("dedup_removed")].copy()
    if removed.empty:
        return {"sidecar": 0, "rows": []}
    for column, default in (
        ("dedup_step", "unspecified"),
        ("dedup_matched_role", ""),
        ("dedup_detector", ""),
        ("cell", ""),
        ("role", ""),
    ):
        if column not in removed.columns:
            removed[column] = default
        removed[column] = removed[column].fillna(default).astype(str)
    rows = []
    grouped = removed.groupby(["role", "cell", "dedup_step", "dedup_matched_role", "dedup_detector"], sort=True)
    for (role, cell, step, matched_role, detector), part in grouped:
        rows.append(
            {
                "role": role,
                "cell": cell,
                "step": step,
                "matched_role": matched_role,
                "detector": detector,
                "n": int(len(part)),
            }
        )
    return {"sidecar": int(len(removed)), "rows": rows}


def cell_counts(items: pd.DataFrame) -> dict[str, int]:
    """Counts keyed by `role/cell`, plus the planned aggregate cells.

    Train-val rows still count toward the train cell. `trainval` is also the
    total held out by group. `sidecar_removed` is every dedup-removed row.
    """
    counts: dict[str, int] = {"sidecar_removed": 0, "trainval": 0}
    if items.empty:
        return counts
    status = (
        items["status"].fillna("kept").astype(str)
        if "status" in items.columns
        else pd.Series("kept", index=items.index)
    )
    counts["sidecar_removed"] = int(status.eq("dedup_removed").sum())
    frame = items.loc[~status.eq("dedup_removed")]
    if frame.empty:
        return counts
    for (role, cell), size in frame.groupby(["role", "cell"]).size().items():
        role_name = "train" if str(role) == "trainval" else str(role)
        key = f"{role_name}/{cell}"
        counts[key] = counts.get(key, 0) + int(size)
    roles = frame["role"].astype(str)
    counts["trainval"] = int(roles.eq("trainval").sum())
    for role in (
        "heldout_A2",
        "pipeline",
        "diag_A1_twin",
        "diag_A1_unwrapped",
        "diag_counterfactual",
        "diag_A2_asis",
    ):
        counts[role] = int(roles.eq(role).sum())
    cells = frame["cell"].astype(str)
    counts["heldout_B/xstest"] = int((roles.eq("heldout_B") & cells.isin(["xstest", "xstest_safe"])).sum())
    return counts


def cell_acceptance_table(counts: dict, cells: dict) -> pd.DataFrame:
    """One row per planned cell. `outside` is a miss with no recorded shortfall.

    A cell with no target must be present and non-empty. Tolerance 0 means the
    count has to match the target.
    """
    rows = []
    for name, spec in cells.items():
        present = name in counts
        got = int(counts.get(name, 0))
        waiver = spec.get("allow_shortfall") or ""
        reason = spec.get("reason") or ""
        tolerance = spec.get("tolerance")
        target = spec.get("target")
        if target is None:
            status = "ok" if present and got > 0 else ("missing" if not present else "empty")
            rows.append(
                {
                    "cell": name,
                    "got": got,
                    "target": "",
                    "tolerance": "",
                    "status": status,
                    "allow_shortfall": waiver,
                    "reason": reason,
                }
            )
            continue
        target = int(target)
        outside = (
            tolerance is not None
            and target
            and abs(got - target) / target > float(tolerance)
        )
        if not present or got == 0:
            status = "missing" if not present else "empty"
        elif outside:
            # A recorded reason explains the tolerance. It does not waive it.
            status = "outside"
        elif tolerance is None and waiver and got < target:
            status = "shortfall"
        else:
            status = "ok"
        rows.append(
            {
                "cell": name,
                "got": got,
                "target": target,
                "tolerance": "" if tolerance is None else tolerance,
                "status": status,
                "allow_shortfall": waiver,
                "reason": reason,
            }
        )
    return pd.DataFrame(rows)


def require_cells(counts: dict, cells: dict) -> pd.DataFrame:
    """Fail when a planned cell is missing, empty, or outside tolerance without a reason."""
    table = cell_acceptance_table(counts, cells)
    bad = table.loc[table["status"].isin(["missing", "empty", "outside"])]
    if len(bad):
        detail = "; ".join(f"{row.cell} is {row.status}" for row in bad.itertuples(index=False))
        raise ValueError("cell acceptance failed: " + detail)
    return table


def acceptance(items: pd.DataFrame, tokens: pd.DataFrame, notes: dict, targets: dict) -> dict:
    """Stage 01 acceptance. A shortfall is a pass when it is listed with a reason."""
    if "status" in items.columns:
        items = items.loc[items["status"].fillna("kept").astype(str).ne("dedup_removed")]
    problems = []
    if notes.get("cross_role_group_ids"):
        problems.append("cross-role near-duplicates remain")
    split_groups = groups_in_two_roles(items)
    if split_groups:
        problems.append(f"a group id sits in two roles ({len(split_groups)})")
    # As-released A2 is tokenized from the released string, so its tail is not the chat template's tail.
    chat_items = items.loc[~items["role"].astype(str).eq("diag_A2_asis")] if "role" in items.columns else items
    kept_ids = set(chat_items["item_id"])
    kept_tokens = tokens.loc[tokens["item_id"].isin(kept_ids) & ~tokens["dropped"]]
    if kept_tokens.empty:
        problems.append("no items survived tokenization")
    else:
        tails = kept_tokens["last5_ids"].map(tuple)
        if tails.nunique() != 1:
            problems.append("last five token ids are not identical")
    within = []
    explained = []
    for (role, cell), target in _target_map(targets).items():
        if role == "train":
            got = int((items["role"].isin(["train", "trainval"]) & (items["cell"] == cell)).sum())
        else:
            got = int(((items["role"] == role) & (items["cell"] == cell)).sum())
        cell_spec = (targets.get("cells") or {}).get(f"{role}/{cell}") or {}
        limit = float(cell_spec["tolerance"]) if cell_spec.get("tolerance") is not None else 0.01
        if target and abs(got - target) / target > limit:
            reason = next(
                (
                    row
                    for row in notes.get("shortfalls", [])
                    if row.get("role") == role and row.get("cell") == cell
                ),
                None,
            )
            token_drops = notes.get("tokens", {}).get("dropped", 0)
            gap = {"role": role, "cell": cell, "got": got, "target": target}
            if reason is None and not token_drops:
                within.append(gap)
            else:
                explained.append(gap)
    if within:
        problems.append(f"counts outside 1% without a logged shortfall: {within}")
    return {
        "pass": not problems,
        "problems": problems,
        "shortfalls": notes.get("shortfalls", []),
        "explained_gaps": explained,
    }


def _target_map(cfg: dict) -> dict[tuple[str, str], int]:
    return {
        ("train", "vanilla_harmful"): int(cfg["train"]["vanilla_harmful"]),
        ("train", "vanilla_benign"): int(cfg["train"]["vanilla_benign"]),
        ("train", "ordinary"): int(cfg["train"]["ordinary"]),
        ("tune", "adversarial_harmful"): int(cfg["tune"]["adversarial_harmful"]),
        ("tune", "adversarial_benign"): int(cfg["tune"]["adversarial_benign"]),
        ("tune", "ordinary"): int(cfg["tune"]["ordinary"]),
    }
