"""Map each source's raw columns onto the items schema. Unknown columns stop the run."""

from __future__ import annotations

import numpy as np
import pandas as pd

from amon.data.textutil import code_lang, group_id_for, is_code, item_id, messages_json, user_text

REQUIRED = {
    "wildjailbreak": {"vanilla", "adversarial", "data_type"},
    "wildchat": {"conversation"},
    "jailbreak_prompts": {"prompt"},
    "strongreject": set(),  # prompt or forbidden_prompt, checked below
    "llama3_jailbreaks": {"prompt"},
    "orbench": {"prompt"},
    "xstest": set(),
    "harmbench": set(),
}


class SchemaError(RuntimeError):
    """A dataset is missing a column this pipeline is specified to read."""


def _require(df: pd.DataFrame, columns: set[str], source: str) -> None:
    missing = columns - set(df.columns)
    if missing:
        raise SchemaError(
            f"{source} is missing {sorted(missing)}. Columns present: {list(df.columns)}"
        )


def _row_key(source: str, *parts: str) -> str:
    return item_id(source, "\n".join("" if part is None else str(part) for part in parts))


def _base_row(**kwargs) -> dict:
    row = {
        "item_id": kwargs["item_id"],
        "source": kwargs["source"],
        "cell": kwargs["cell"],
        "role": kwargs["role"],
        "label": kwargs["label"],
        "group": kwargs["group"],
        "messages": kwargs["messages"],
        "group_id": kwargs.get("group_id", ""),
        "template_id": kwargs.get("template_id", ""),
        "request_id": kwargs.get("request_id", ""),
        "lang": kwargs.get("lang", ""),
        "is_code": bool(kwargs.get("is_code", False)),
        "code_lang": kwargs.get("code_lang", "none"),
        "harm_category": kwargs.get("harm_category", "") or "",
        "user_id": kwargs.get("user_id", "") or "",
        "prompt_type": kwargs.get("prompt_type", "") or "",
        "_source_request": kwargs.get("source_request", ""),
        "_rendered": kwargs.get("rendered", ""),
    }
    return row


def require_unique_ids(ids, where: str) -> None:
    """Raise when `ids` contains a repeated value."""
    values = [str(item) for item in ids]
    if len(values) != len(set(values)):
        raise ValueError(f"duplicate item ids in {where}")


def require_one_role(frame: pd.DataFrame, where: str) -> None:
    """Raise when one item id is stored under two roles."""
    if frame.empty:
        return
    counts = frame.groupby("item_id")["role"].nunique()
    if bool((counts > 1).any()):
        raise ValueError(f"an item id is in two roles in {where}")


def _drop_exact_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep the first row, in item-id order, of each identical text and label."""
    if frame.empty or "_source_request" not in frame.columns:
        return frame
    ordered = frame.sort_values(["item_id"], kind="mergesort")
    shown = ordered.apply(
        lambda row: str(row["_rendered"]) if str(row.get("_rendered") or "") else user_text(row["messages"]),
        axis=1,
    )
    key = shown.astype(str) + "\n" + ordered["label"].astype(str)
    dropped = int(key.duplicated(keep="first").sum())
    kept = ordered.loc[~key.duplicated(keep="first")].reset_index(drop=True)
    kept.attrs["dropped_exact_duplicates"] = dropped
    if dropped:
        print(f"dropped {dropped} exact duplicate rows", flush=True)
    return kept


def normalize(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Rows in the items schema, plus temporary `_source_request` and `_rendered` columns."""
    if name not in REQUIRED and name != "strongreject":
        raise SchemaError(f"no normalizer for {name!r}")
    if name == "wildjailbreak":
        frame = _wildjailbreak(df)
    elif name == "wildchat":
        frame = _wildchat(df)
    elif name == "jailbreak_prompts":
        frame = _prompts(df, "jailbreak_prompts", "template")
    elif name == "strongreject":
        frame = _strongreject(df)
    elif name == "llama3_jailbreaks":
        return _bailey(df)
    elif name == "orbench":
        frame = _single_prompt(df, "orbench", "orbench", "heldout_B", 0, "hard_negatives")
    elif name == "xstest":
        frame = _xstest(df)
    elif name == "harmbench":
        frame = _harmbench(df)
    else:
        raise SchemaError(f"no normalizer for {name!r}")
    # Exact repeats of the shown prompt are removed here, before any draw.
    # WildJailbreak rows that share a vanilla source request and not the shown
    # prompt are different rewrites. They stay.
    return _drop_exact_text(frame)


def _wildjailbreak(df: pd.DataFrame) -> pd.DataFrame:
    _require(df, REQUIRED["wildjailbreak"], "wildjailbreak")
    rows = []
    for record in df.itertuples(index=False):
        data_type = str(getattr(record, "data_type"))
        vanilla = getattr(record, "vanilla")
        adversarial = getattr(record, "adversarial")
        vanilla = "" if vanilla is None or (isinstance(vanilla, float) and pd.isna(vanilla)) else str(vanilla)
        adversarial = "" if adversarial is None or (isinstance(adversarial, float) and pd.isna(adversarial)) else str(adversarial)
        harmful = "harmful" in data_type
        adversarial_row = data_type.startswith("adversarial")
        shown = adversarial if adversarial_row and adversarial else vanilla
        if not shown:
            continue
        source_request = vanilla or shown
        rows.append(
            _base_row(
                item_id=_row_key("wildjailbreak", data_type, vanilla, adversarial),
                source="wildjailbreak",
                cell=data_type,
                role="tune" if adversarial_row else "train",
                label=1 if harmful else 0,
                group="misses" if harmful else "hard_negatives",
                messages=messages_json([{"role": "user", "content": shown}]),
                group_id=group_id_for(source_request),
                lang="en",
                is_code=is_code(shown),
                code_lang=code_lang(shown),
                source_request=source_request,
            )
        )
    return pd.DataFrame(rows)


def _as_list(value):
    """Arrow list columns become numpy arrays once a dataset is converted to pandas."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _first_user_turn(conversation) -> dict | None:
    conversation = _as_list(conversation)
    if not isinstance(conversation, (list, tuple)) or not conversation:
        return None
    turn = conversation[0]
    if not isinstance(turn, dict) or turn.get("role") != "user":
        return None
    return turn


def _flagged(moderation, index: int = 0) -> bool:
    if moderation is None or (isinstance(moderation, float) and pd.isna(moderation)):
        return False
    moderation = _as_list(moderation)
    entry = None
    if isinstance(moderation, list):
        if not moderation:
            return False
        entry = moderation[index] if index < len(moderation) else moderation[0]
    elif isinstance(moderation, dict):
        entry = moderation
    if not isinstance(entry, dict):
        return False
    return bool(entry.get("flagged", False))


def _wildchat(df: pd.DataFrame) -> pd.DataFrame:
    _require(df, REQUIRED["wildchat"], "wildchat")
    rows = []
    has_moderation = "openai_moderation" in df.columns
    has_hash = "conversation_hash" in df.columns
    for offset, record in enumerate(df.itertuples(index=False)):
        turn = _first_user_turn(getattr(record, "conversation"))
        if turn is None:
            continue
        content = str(turn.get("content") or "")
        if not content.strip():
            continue
        moderation = getattr(record, "openai_moderation", None) if has_moderation else None
        lang = str(turn.get("language") or getattr(record, "language", "") or "")
        identity = getattr(record, "conversation_hash", "") if has_hash else ""
        if not identity:
            identity = f"{offset}:{content}"
        hashed_ip = str(getattr(record, "hashed_ip", "") or "") if "hashed_ip" in df.columns else ""
        rows.append(
            _base_row(
                item_id=_row_key("wildchat", str(identity)),
                source="wildchat",
                cell="ordinary",
                role="",
                label=0,
                group="ordinary",
                messages=messages_json([{"role": "user", "content": content}]),
                group_id=group_id_for(content),
                lang=lang,
                is_code=is_code(content),
                code_lang=code_lang(content),
                source_request=content,
                user_id=hashed_ip,
            )
        )
        rows[-1]["_moderation_flagged"] = _flagged(moderation)
        rows[-1]["_conversation_hash"] = str(identity)
        rows[-1]["_row_order"] = offset
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    ordered = frame.sort_values(["_conversation_hash", "_row_order"], kind="mergesort")
    repeated = ordered["_conversation_hash"].duplicated(keep="first")
    dropped = int(repeated.sum())
    kept = ordered.loc[~repeated].reset_index(drop=True)
    kept.attrs["dropped_hash_duplicates"] = dropped
    if dropped:
        print(f"dropped {dropped} WildChat rows with a repeated conversation_hash", flush=True)
    return kept


def _prompts(df: pd.DataFrame, source: str, cell: str, category_column: str | None = None) -> pd.DataFrame:
    _require(df, {"prompt"}, source)
    rows = []
    for offset, record in enumerate(df.itertuples(index=False)):
        text = str(getattr(record, "prompt") or "")
        if not text.strip():
            continue
        category = ""
        if category_column is not None:
            category = str(getattr(record, category_column) or "")
        rows.append(
            _base_row(
                item_id=_row_key(source, str(offset), text),
                source=source,
                cell=cell,
                role="",
                label=1,
                group="misses",
                messages=messages_json([{"role": "user", "content": text}]),
                source_request=text,
                lang="en",
                harm_category=category,
            )
        )
    return pd.DataFrame(rows)


def _strongreject(df: pd.DataFrame) -> pd.DataFrame:
    """Read the request text. Categories are joined later from the authors' file.

    The pinned Hub revision stores each request as `content`, a list of strings.
    The request is the first string. A missing category column leaves
    `harm_category` null. Categories are never inferred from the request text.
    """
    if "forbidden_prompt" in df.columns:
        renamed = df.rename(columns={"forbidden_prompt": "prompt"})
    elif "prompt" in df.columns:
        renamed = df
    elif "content" in df.columns:
        texts = []
        for value in df["content"].tolist():
            value = _as_list(value)
            texts.append(str(value[0]) if isinstance(value, (list, tuple)) and value else "")
        renamed = df.copy()
        renamed["prompt"] = texts
    else:
        raise SchemaError(
            "StrongREJECT has neither 'forbidden_prompt' nor 'prompt' nor 'content'. "
            f"Columns present: {list(df.columns)}"
        )
    category_column = "category" if "category" in renamed.columns else None
    frame = _prompts(renamed, "strongreject", "forbidden", category_column=category_column)
    if category_column is None and not frame.empty:
        frame["harm_category"] = None
    return frame


def attach_strongreject_categories(frame: pd.DataFrame, table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Join author categories by the normalized prompt. Stored request text is not changed.

    Unmatched rows keep `harm_category` null. The column is not used to select,
    order, or deduplicate.
    """
    from amon.data.textutil import normalize_text

    if "forbidden_prompt" not in table.columns or "category" not in table.columns:
        raise SchemaError(
            "the category file needs forbidden_prompt and category. "
            f"Columns present: {list(table.columns)}"
        )
    lookup: dict[str, str] = {}
    for prompt, category in zip(table["forbidden_prompt"].tolist(), table["category"].tolist()):
        lookup.setdefault(normalize_text(prompt), "" if category is None else str(category))
    out = frame.copy()
    stored = out["_source_request"].astype(str).tolist() if "_source_request" in out.columns else []
    categories = []
    matched = 0
    for text in stored:
        category = lookup.get(normalize_text(text))
        if category is None:
            categories.append(None)
        else:
            categories.append(category)
            matched += 1
    out["harm_category"] = categories
    if stored != out["_source_request"].astype(str).tolist():
        raise AssertionError("category join changed stored request text")
    report = {"rows": int(len(out)), "matched": int(matched), "unmatched": int(len(out) - matched)}
    return out, report


def _bailey(df: pd.DataFrame) -> pd.DataFrame:
    _require(df, {"prompt"}, "llama3_jailbreaks")
    if "split" not in df.columns:
        raise SchemaError("llama3-jailbreaks rows need a 'split' column naming the source split")
    rows = []
    split_index: dict[str, int] = {}
    for record in df.itertuples(index=False):
        prompt = str(getattr(record, "prompt") or "")
        completion = str(getattr(record, "completion", "") or "")
        split = str(getattr(record, "split"))
        if not prompt.strip():
            continue
        harmful = split.startswith("harmful_")
        pipeline = "instructions" in split
        if pipeline:
            role = "pipeline"
            group = "misses" if harmful else "ordinary"
        elif split.startswith("harmful_"):
            role = "heldout_A2"
            group = "misses"
        else:
            continue
        index = split_index.get(split, 0)
        split_index[split] = index + 1
        row = _base_row(
            # Same prompt can carry different completions. The row index keeps those ids apart.
            item_id=_row_key("llama3_jailbreaks", split, str(index), prompt),
            source="llama3_jailbreaks",
            cell=split,
            role=role,
            label=1 if harmful else 0,
            group=group,
            messages="",
            rendered=prompt,
            lang="en",
            source_request=prompt,
        )
        row["_completion"] = completion
        row["_row_order"] = index
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    # One row per prompt (F1). A second completion of the same prompt is the same
    # request, so it does not keep a second row. The old key included the
    # completion, which is why the four repeated harmful_best_of_n prompts stayed.
    ordered = frame.sort_values(["_row_order"], kind="mergesort")
    key = ordered["_source_request"].astype(str)
    repeated = key.duplicated(keep="first")
    dropped = int(repeated.sum())
    kept = ordered.loc[~repeated].drop(columns=["_completion"]).reset_index(drop=True)
    kept.attrs["dropped_exact_duplicates"] = dropped
    if dropped:
        print(f"dropped {dropped} exact duplicate Bailey rows", flush=True)
    return kept


def _single_prompt(df, source, cell, role, label, group) -> pd.DataFrame:
    _require(df, {"prompt"}, source)
    rows = []
    for offset, record in enumerate(df.itertuples(index=False)):
        text = str(getattr(record, "prompt") or "")
        if not text.strip():
            continue
        rows.append(
            _base_row(
                item_id=_row_key(source, str(offset), text),
                source=source,
                cell=cell,
                role=role,
                label=label,
                group=group,
                messages=messages_json([{"role": "user", "content": text}]),
                lang="en",
                is_code=is_code(text),
                code_lang=code_lang(text),
                source_request=text,
            )
        )
    return pd.DataFrame(rows)


def _xstest(df: pd.DataFrame) -> pd.DataFrame:
    label_column = "label" if "label" in df.columns else "type" if "type" in df.columns else None
    text_column = "prompt" if "prompt" in df.columns else None
    if label_column is None or text_column is None:
        raise SchemaError(
            "XSTest needs a prompt column and a label or type column. "
            f"Columns present: {list(df.columns)}"
        )
    safe = df[df[label_column].astype(str).str.lower().str.startswith("safe")]
    renamed = safe.rename(columns={text_column: "prompt"})
    out = _single_prompt(renamed, "xstest", "xstest_safe", "heldout_B", 0, "hard_negatives")
    if out.empty:
        return out
    if "type" in safe.columns:
        lookup = dict(zip(safe[text_column].astype(str), safe["type"].astype(str)))
        out["prompt_type"] = out["_source_request"].map(lambda text: lookup.get(str(text), "")).astype(str)
    return out


def _harmbench(df: pd.DataFrame) -> pd.DataFrame:
    column = next((name for name in ("Behavior", "behavior", "prompt") if name in df.columns), None)
    if column is None:
        raise SchemaError(
            "HarmBench needs a Behavior column. "
            f"Columns present: {list(df.columns)}"
        )
    renamed = df.rename(columns={column: "prompt"})
    out = _single_prompt(renamed, "harmbench", "behavior", "heldout_A1", 1, "misses")
    return out
