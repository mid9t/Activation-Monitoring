"""The documented WildChat item cannot enter a cell, a diagnostic cell, or the sidecar."""

import json

import pandas as pd

from amon.data.build import (
    C_CODE_EXCLUSION_ID,
    drop_excluded_items,
    load_c_code_exclusion_ids,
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
        rows.append({"item_id": C_CODE_EXCLUSION_ID, "role": role, "cell": "code", "status": status})
        rows.append({"item_id": f"keep-{role}", "role": role, "cell": "code", "status": "kept"})
    cleaned = drop_excluded_items(pd.DataFrame(rows), {C_CODE_EXCLUSION_ID})
    assert C_CODE_EXCLUSION_ID not in set(cleaned["item_id"].astype(str))
    assert set(cleaned["role"].astype(str)) == set(ROLES)
    sidecar = cleaned.loc[cleaned["role"].eq("sidecar_removed")]
    assert set(sidecar["item_id"].astype(str)) == {"keep-sidecar_removed"}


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
        json.dumps({"items": [{"item_id": C_CODE_EXCLUSION_ID}, {"item_id": "also"}]}),
    )
    assert load_c_code_exclusion_ids(path) == {C_CODE_EXCLUSION_ID, "also"}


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
