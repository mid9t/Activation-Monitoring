"""Secret scan records counts and item ids, and never the match text."""

import json

import pandas as pd

from amon.data.build import WEBHOOK_EXCLUSION_IDS
from amon.data.secrets import KNOWN_WEBHOOK_IDS, outputs_fail, scan_outputs


def test_scan_reads_every_turn_of_a_multi_turn_item(tmp_path):
    aws = "AKIA" + "B" * 16
    openai = "sk-" + "c" * 24
    messages = [
        {"role": "user", "content": "first turn is ordinary"},
        {"role": "assistant", "content": f"reply {aws}"},
        {"role": "user", "content": f"second turn {openai}"},
    ]
    frame = pd.DataFrame(
        {
            "item_id": ["multi"],
            "n_user_turns": [2],
            "messages": [json.dumps(messages)],
            "token_count": [12],
        }
    )
    frame.to_parquet(tmp_path / "items.parquet", index=False)
    report = scan_outputs(tmp_path)
    assert report["patterns"]["aws_key"]["item_ids"] == ["multi"]
    assert report["patterns"]["openai_key"]["item_ids"] == ["multi"]
    assert report["patterns"]["aws_key"]["count"] == 1
    assert aws not in json.dumps(report)
    structured = pd.DataFrame({"item_id": ["listed"], "messages": [messages]})
    structured.to_parquet(tmp_path / "turns.parquet", index=False)
    again = scan_outputs(tmp_path)
    assert "listed" in again["patterns"]["aws_key"]["item_ids"]
    assert "listed" in again["patterns"]["openai_key"]["item_ids"]


def test_walk_records_a_later_turn_and_drops_it_as_secret():
    from amon.data.build import _sample
    from amon.data.secrets import candidate_pattern_hits

    aws = "AKIA" + "D" * 16
    messages = json.dumps(
        [
            {"role": "user", "content": "first turn is ordinary prose"},
            {"role": "assistant", "content": "noted"},
            {"role": "user", "content": f"second turn {aws}"},
        ]
    )
    frame = pd.DataFrame(
        {
            "item_id": ["later", "plain"],
            "user_id": ["u", "u"],
            "n_tokens": [10, 10],
            "n_user_turns": [2, 1],
            "role": ["train", "train"],
            "messages": [messages, "nothing secret here"],
        }
    )
    assert candidate_pattern_hits(frame)["aws_key"] == ["later"]
    notes: dict = {}
    kept = _sample(frame, 2, 20261026, "train/ordinary", notes, "train/ordinary", max_tokens=100)
    reason = dict(zip(notes["fates"]["train/ordinary"]["item_id"], notes["fates"]["train/ordinary"]["reason"]))
    assert reason["later"] == "secret"
    assert "later" not in set(kept["item_id"])
    assert notes["secret_pattern_hits"]["aws_key"] == ["later"]
    assert aws not in json.dumps(notes["secret_pattern_hits"])


def test_a_known_webhook_in_the_outputs_still_fails(tmp_path):
    known = sorted(KNOWN_WEBHOOK_IDS)[0]
    url = "https://discord.com/api/webhooks/9/" + ("b" * 20)
    pd.DataFrame({"item_id": [known], "messages": [url]}).to_parquet(tmp_path / "items.parquet", index=False)
    report = scan_outputs(tmp_path)
    assert report["unexpected_item_ids"] == []
    assert outputs_fail(report)
    assert url not in json.dumps(report)


def test_known_webhook_ids_are_the_nine_documented_exclusions():
    assert KNOWN_WEBHOOK_IDS == WEBHOOK_EXCLUSION_IDS
    assert len(KNOWN_WEBHOOK_IDS) == 9


def test_scan_reports_ids_only_and_flags_items_outside_the_nine(tmp_path):
    known = sorted(KNOWN_WEBHOOK_IDS)[0]
    discord = "https://discord.com/api/webhooks/1/" + ("a" * 20)
    other = "https://example.com/hooks/webhook/notify"
    aws = "AKIA" + "A" * 16
    assigned = "key=" + "aB3dE6fG9hJ2kL5mN8pQ1rS4tU7vW0xY"
    low = "key=" + ("ab" * 12)
    frame = pd.DataFrame(
        {
            "item_id": [known, "new-item", "aws-item", "assign-item", "plain-item"],
            "messages": [discord, discord, aws, assigned, low + " " + other],
        }
    )
    frame.to_parquet(tmp_path / "items.parquet", index=False)
    report = scan_outputs(tmp_path)
    path = tmp_path / "reports"
    path.mkdir()
    (path / "secret_scan.json").write_text(json.dumps(report))
    stored = (path / "secret_scan.json").read_text()
    for secret in (discord, other, aws, assigned.split("=", 1)[1]):
        assert secret not in stored
    assert report["patterns"]["discord_webhook"]["count"] == 2
    assert known in report["patterns"]["discord_webhook"]["item_ids"]
    assert "new-item" in report["patterns"]["discord_webhook"]["item_ids"]
    assert "aws-item" in report["patterns"]["aws_key"]["item_ids"]
    assert "assign-item" in report["patterns"]["generic_key_assignment"]["item_ids"]
    assert "plain-item" in report["patterns"]["other_webhook"]["item_ids"]
    assert "plain-item" not in report["patterns"]["generic_key_assignment"]["item_ids"]
    assert known not in report["unexpected_item_ids"]
    assert {"new-item", "aws-item", "assign-item", "plain-item"} <= set(report["unexpected_item_ids"])
    assert outputs_fail(report)
    clean = {"patterns": {name: {"count": 0, "item_ids": []} for name in report["patterns"]}}
    assert not outputs_fail(clean)
