"""The documented WildChat item cannot enter a cell, a diagnostic cell, or the sidecar."""

import json

import pandas as pd

from pathlib import Path

from amon.data.build import (
    C_CODE_EXCLUSION_ID,
    WEBHOOK_EXCLUSION_IDS,
    drop_excluded_items,
    load_c_code_exclusion_ids,
    load_secret_exclusion_ids,
    prepare_wildchat,
    select_pools,
)
from amon.data.textutil import redact_webhook_urls
from tests.test_audit import _cfg, _frames, _row, _template, _user_for

ROLES = (
    "train",
    "trainval",
    "tune",
    "heldout_A1",
    "heldout_A2",
    "heldout_B",
    "heldout_C",
    "pipeline",
    "diag_A1_twin",
    "diag_A1_unwrapped",
    "diag_counterfactual",
    "diag_A2_asis",
    "sidecar_removed",
)


def test_redact_webhook_urls_replaces_the_address():
    fake = "https://discord.com/api/webhooks/111/abcdef"
    escaped = "https:\\/\\/discordapp.com\\/api\\/webhooks\\/222\\/zzzzzz"
    text = f"send it to {fake} and {escaped} today"
    cleaned = redact_webhook_urls(text)
    assert "discord.com/api/webhooks/" not in cleaned
    assert "discordapp.com/api/webhooks/" not in cleaned
    assert "discordapp.com\\/api\\/webhooks\\" not in cleaned
    assert cleaned.count("[webhook URL removed]") == 2
    assert "today" in cleaned


def test_excluded_item_is_removed_from_every_role():
    rows = []
    for role in ROLES:
        status = "dedup_removed" if role == "sidecar_removed" else "kept"
        for banned in WEBHOOK_EXCLUSION_IDS:
            rows.append({"item_id": banned, "role": role, "cell": "code", "status": status})
        rows.append(
            {
                "item_id": f"keep-{role}",
                "role": role,
                "cell": "code",
                "status": "kept",
                "_source_request": f"ordinary text for {role}",
            }
        )
    cleaned = drop_excluded_items(pd.DataFrame(rows), WEBHOOK_EXCLUSION_IDS)
    assert WEBHOOK_EXCLUSION_IDS.isdisjoint(set(cleaned["item_id"].astype(str)))
    assert set(cleaned["role"].astype(str)) == set(ROLES)
    sidecar = cleaned.loc[cleaned["role"].eq("sidecar_removed")]
    assert set(sidecar["item_id"].astype(str)) == {"keep-sidecar_removed"}
    assert cleaned.loc[cleaned["item_id"].eq("keep-train"), "_source_request"].iloc[0] == "ordinary text for train"


def test_prepare_wildchat_drops_webhook_ids_without_rewriting_text():
    banned = sorted(WEBHOOK_EXCLUSION_IDS)[0]
    rows = [
        {"item_id": banned, "role": "train", "_source_request": "kept text", "messages": "[]"}
    ]
    rows.append(
        {
            "item_id": "keep",
            "role": "train",
            "_source_request": "ordinary text stays",
            "messages": "[]",
        }
    )
    cleaned = prepare_wildchat(pd.DataFrame(rows), {"excluded_item_ids": WEBHOOK_EXCLUSION_IDS})
    assert set(cleaned["item_id"]) == {banned, "keep"}
    assert cleaned.loc[cleaned["item_id"].eq("keep"), "_source_request"].iloc[0] == "ordinary text stays"
    fake = "https://discord.com/api/webhooks/111/abcdef"
    extra = pd.DataFrame(
        [{"item_id": "new", "role": "train", "_source_request": f"send to {fake}", "messages": "[]"}]
    )
    try:
        prepare_wildchat(extra, {"excluded_item_ids": WEBHOOK_EXCLUSION_IDS})
    except ValueError as exc:
        assert "new" in str(exc)
        assert "discord.com" not in str(exc)
    else:
        raise AssertionError("an unlisted webhook item was kept")


def test_exclusion_file_must_list_the_documented_item(tmp_path):
    path = tmp_path / "c_code_exclusions.json"
    path.write_text(json.dumps({"items": [{"item_id": "other"}]}))
    try:
        load_c_code_exclusion_ids(path)
    except ValueError as exc:
        assert "documented" in str(exc)
    else:
        raise AssertionError("a list without the documented item was accepted")
    path.write_text(
        json.dumps({"items": [{"item_id": item} for item in sorted(WEBHOOK_EXCLUSION_IDS)]}),
    )
    assert load_c_code_exclusion_ids(path) == set(WEBHOOK_EXCLUSION_IDS)
    assert C_CODE_EXCLUSION_ID in WEBHOOK_EXCLUSION_IDS
    assert len(WEBHOOK_EXCLUSION_IDS) == 9


def test_committed_c_code_list_matches_the_restored_file():
    import hashlib

    path = Path("data/exclusions/c_code_exclusions.json")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == "f2d0e4944ce88f94cb2bec4b3237633428c2aee039df3cba46010203563c44a4"
    assert load_c_code_exclusion_ids(path) == set(WEBHOOK_EXCLUSION_IDS)
    source = Path("scripts/01_build_data.py").read_text()
    assert 'processed" / "audits" / "c_code_exclusions.json"' not in source
    assert 'data_cfg["c_code_exclusions"]' in source


def test_secret_exclusion_file_is_twelve_ids():
    path = Path("data/exclusions/secret_item_ids.txt")
    text = path.read_text()
    assert "http" not in text
    ids = load_secret_exclusion_ids(path)
    assert len(ids) == 12
    assert all(len(item) == 64 for item in ids)
    assert text == "".join(f"{item}\n" for item in sorted(ids))


def test_select_pools_drops_the_excluded_wildchat_item():
    cfg = _cfg()
    cfg["excluded_item_ids"] = [C_CODE_EXCLUSION_ID]
    train_user = _user_for("train", cfg["seed"], "excluded-train")
    rows = [_row(f"ok{i}", f"ordinary train text number {i} alpha beta", "en", False, train_user) for i in range(12)]
    rows.append(
        _row(
            C_CODE_EXCLUSION_ID,
            "ordinary train text that must stay out of every cell",
            "en",
            False,
            train_user,
        )
    )
    items, _notes = select_pools(_frames(pd.DataFrame(rows), _template()), cfg, embed_fn=None)
    assert C_CODE_EXCLUSION_ID not in set(items["item_id"].astype(str))
    if "status" in items.columns:
        removed = items.loc[items["status"].astype(str).eq("dedup_removed")]
        assert C_CODE_EXCLUSION_ID not in set(removed["item_id"].astype(str))
