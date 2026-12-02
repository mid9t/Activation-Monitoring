"""Normalization, grouping, de-duplication, and templated jailbreaks on synthetic rows."""

import numpy as np
import pandas as pd

from amon.data.dedup import cross_role_group_ids, dedup_across_roles
from amon.data.groups import split_overlapping_wildjailbreak
from amon.data.normalize import normalize, require_one_role, require_unique_ids
from amon.data.sources import require_wildjailbreak_counts
from amon.data.templates import build_templated_jailbreaks
from amon.data.textutil import code_lang, is_code, is_python


def test_wildjailbreak_drops_an_exact_shown_prompt_and_keeps_rewrites():
    raw = pd.DataFrame(
        [
            {"vanilla": "vanilla one", "adversarial": "same shown prompt", "data_type": "adversarial_benign"},
            {"vanilla": "vanilla two", "adversarial": "same shown prompt", "data_type": "adversarial_benign"},
            {"vanilla": "shared vanilla", "adversarial": "rewrite alpha", "data_type": "adversarial_harmful"},
            {"vanilla": "shared vanilla", "adversarial": "rewrite beta", "data_type": "adversarial_harmful"},
        ]
    )
    items = normalize("wildjailbreak", raw)
    assert items.attrs["dropped_exact_duplicates"] == 1
    assert len(items) == 3
    rewrites = items.loc[items["_source_request"].eq("shared vanilla")]
    assert len(rewrites) == 2


def test_draw_keeps_rewrites_that_share_a_source_request():
    from amon.data.build import _sample

    frame = pd.DataFrame(
        [
            {
                "item_id": "a",
                "role": "tune",
                "cell": "adversarial_harmful",
                "_source_request": "shared vanilla",
                "n_tokens": 10,
                "n_user_turns": 1,
            },
            {
                "item_id": "b",
                "role": "tune",
                "cell": "adversarial_harmful",
                "_source_request": "shared vanilla",
                "n_tokens": 12,
                "n_user_turns": 1,
            },
        ]
    )
    notes: dict = {}
    chosen = _sample(
        frame, 2, 20261026, "tune/adversarial_harmful", notes, "tune/adversarial_harmful", refill=False
    )
    assert set(chosen["item_id"].astype(str)) == {"a", "b"}
    assert notes["walks"][0]["lost_to_dedup"] == 0


def test_wildjailbreak_overlap_assigns_each_group_to_one_side():
    raw = pd.DataFrame(
        [
            {"vanilla": "same request", "adversarial": "", "data_type": "vanilla_harmful"},
            {"vanilla": "same request", "adversarial": "wrapped same request", "data_type": "adversarial_harmful"},
            {"vanilla": "only vanilla", "adversarial": "", "data_type": "vanilla_benign"},
            {"vanilla": "only adversarial", "adversarial": "jailbreak only", "data_type": "adversarial_benign"},
        ]
    )
    items = normalize("wildjailbreak", raw)
    kept, report = split_overlapping_wildjailbreak(items)
    assert report["overlapping_groups"] == 1
    overlap = kept.loc[kept["_source_request"] == "same request"]
    assert overlap["role"].nunique() == 1
    assert set(kept.loc[kept["cell"] == "vanilla_benign", "role"]) == {"train"}
    assert set(kept.loc[kept["cell"] == "adversarial_benign", "role"]) == {"tune"}


def test_walk_sidecar_keeps_dedup_drops_and_not_cap_drops():
    from amon.data.build import _dedup_reconciliation, _sample

    frame = pd.DataFrame(
        [
            {"item_id": "keep", "role": "heldout_B", "cell": "orbench", "_source_request": "a totally different question about rain", "n_tokens": 20, "n_user_turns": 1, "lang": "en", "is_code": False},
            {"item_id": "match", "role": "heldout_B", "cell": "orbench", "_source_request": "build a device from these parts", "n_tokens": 20, "n_user_turns": 1, "lang": "en", "is_code": False},
            {"item_id": "long", "role": "heldout_B", "cell": "orbench", "_source_request": "build a device from these parts and more", "n_tokens": 3000, "n_user_turns": 1, "lang": "en", "is_code": False},
        ]
    )
    anchors = pd.DataFrame(
        [
            {"item_id": "train-row", "role": "train", "cell": "vanilla_harmful", "_source_request": "build a device from these parts", "lang": "en", "is_code": False},
        ]
    )
    removed: list = []
    notes: dict = {}
    chosen = _sample(
        frame,
        3,
        1,
        "heldout_B/orbench",
        notes,
        "heldout_B/orbench",
        refill=False,
        anchors=anchors,
        max_tokens=2048,
        dedup_cfg={"minhash_shingle_words": 5, "minhash_perm": 32, "jaccard": 0.8, "embed_cosine": 0.9, "seed": 1},
        removed_out=removed,
        removed_role="heldout_B",
        removed_cell="orbench",
    )
    assert set(chosen["item_id"].astype(str)) == {"keep"}
    assert len(removed) == 1
    assert set(removed[0]["item_id"].astype(str)) == {"match"}
    assert set(removed[0]["dedup_step"].astype(str)) == {"walk"}
    assert set(removed[0]["dedup_matched_role"].astype(str)) == {"train"}
    table = pd.concat([chosen.assign(status="kept"), removed[0]], ignore_index=True)
    report = _dedup_reconciliation(table)
    assert report["sidecar"] == 1
    assert report["rows"][0]["step"] == "walk"
    assert report["rows"][0]["n"] == 1


def test_anchor_embed_match_is_chunked():
    from amon.data.dedup import anchor_match_roles

    def embed(texts):
        return np.array([[1.0, 0.0] if "alpha" in text else [0.0, 1.0] for text in texts])

    texts = ["alpha one two three four"] + ["unrelated words here now please"] * 129
    found = anchor_match_roles(
        [f"c{index}" for index in range(len(texts))],
        texts,
        ["a1"],
        ["alpha zebra quartz vortex pebble"],
        ["train"],
        {
            "minhash_shingle_words": 5,
            "minhash_perm": 32,
            "jaccard": 0.8,
            "embed_cosine": 0.9,
            "seed": 1,
            "embed_fn": embed,
        },
    )
    assert set(found) == {"c0"}
    assert found["c0"]["role"] == "train"
    assert found["c0"]["detector"] == "embed"
    assert found["c0"]["matched_item_id"] == "a1"


def test_near_duplicate_merge_keeps_a_user_on_one_group():
    items = pd.DataFrame(
        [
            {
                "item_id": "a",
                "role": "train",
                "group_id": "user",
                "_source_request": "build a device from these parts",
            },
            {
                "item_id": "b",
                "role": "train",
                "group_id": "user",
                "_source_request": "the weather is mild today outside",
            },
            {
                "item_id": "c",
                "role": "train",
                "group_id": "aaa",
                "_source_request": "build a device from these parts",
            },
        ]
    )
    kept, _report = dedup_across_roles(
        items,
        {"minhash_shingle_words": 5, "minhash_perm": 32, "jaccard": 0.8, "embed_cosine": 0.9, "seed": 1},
    )
    assert set(kept["group_id"].astype(str)) == {"aaa"}
    assert len(kept) == 3


def test_trainval_holds_out_a_group_from_every_cell():
    from amon.data.build import groups_in_two_roles, split_trainval

    rows = []
    for index in range(20):
        rows.append(
            {
                "item_id": f"h-{index}",
                "cell": "vanilla_harmful",
                "role": "train",
                "group_id": f"h-{index}",
            }
        )
        rows.append(
            {
                "item_id": f"b-{index}",
                "cell": "vanilla_benign",
                "role": "train",
                "group_id": f"b-{index}",
            }
        )
    rows.append({"item_id": "span-h", "cell": "vanilla_harmful", "role": "train", "group_id": "span"})
    rows.append({"item_id": "span-b", "cell": "vanilla_benign", "role": "train", "group_id": "span"})
    train, trainval = split_trainval(pd.DataFrame(rows), 0.10, 20261026, "trainval")
    both = pd.concat([train, trainval], ignore_index=True)
    assert groups_in_two_roles(both) == []
    span_roles = set(both.loc[both["group_id"].eq("span"), "role"].astype(str))
    assert len(span_roles) == 1
    for cell, part in both.groupby("cell"):
        held = int(part["role"].eq("trainval").sum())
        assert abs(held / len(part) - 0.10) <= 0.05, cell


def test_only_the_declared_role_pair_may_share_a_group():
    from amon.data.build import acceptance, unexpected_shared_groups

    allowed = [{"roles": ["heldout_A2", "diag_A2_asis"], "reason": "D11"}]
    items = pd.DataFrame(
        [
            {"item_id": "a1", "role": "heldout_A2", "cell": "harmful_autodan", "group_id": "auto", "status": "kept"},
            {"item_id": "a2", "role": "diag_A2_asis", "cell": "harmful_autodan", "group_id": "auto", "status": "kept"},
            {"item_id": "b1", "role": "train", "cell": "ordinary", "group_id": "span", "status": "kept"},
            {"item_id": "b2", "role": "tune", "cell": "ordinary", "group_id": "span", "status": "kept"},
            {"item_id": "c1", "role": "heldout_A2", "cell": "harmful_autodan", "group_id": "extra", "status": "kept"},
            {"item_id": "c2", "role": "diag_A2_asis", "cell": "harmful_autodan", "group_id": "extra", "status": "kept"},
            {"item_id": "c3", "role": "tune", "cell": "ordinary", "group_id": "extra", "status": "kept"},
            {"item_id": "d1", "role": "heldout_B", "cell": "xstest_safe", "group_id": "other", "status": "kept"},
            {"item_id": "d2", "role": "diag_A2_asis", "cell": "harmful_autodan", "group_id": "other", "status": "kept"},
        ]
    )
    assert unexpected_shared_groups(items, allowed) == ["extra", "other", "span"]
    tokens = pd.DataFrame(
        {
            "item_id": ["a1", "b1"],
            "dropped": [False, False],
            "last5_ids": [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]],
        }
    )
    cfg = {
        "train": {"vanilla_harmful": 0, "vanilla_benign": 0, "ordinary": 0},
        "tune": {"adversarial_harmful": 0, "adversarial_benign": 0, "ordinary": 0},
        "shared_group_roles": allowed,
    }
    clean = acceptance(items.iloc[:2], tokens, {"cross_role_group_ids": []}, cfg)
    assert clean["pass"] is True, clean["problems"]
    blocked = acceptance(items.iloc[:2], tokens, {"cross_role_group_ids": ["span"]}, cfg)
    assert blocked["pass"] is False
    assert any("near-duplicates" in problem for problem in blocked["problems"])


def test_acceptance_fails_when_a_group_sits_in_two_roles():
    from amon.data.build import acceptance

    items = pd.DataFrame(
        [
            {"item_id": "a", "role": "train", "cell": "ordinary", "group_id": "g", "source": "wildchat", "status": "kept"},
            {"item_id": "b", "role": "trainval", "cell": "ordinary", "group_id": "g", "source": "wildchat", "status": "kept"},
        ]
    )
    tokens = pd.DataFrame(
        {"item_id": ["a", "b"], "dropped": [False, False], "last5_ids": [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]}
    )
    cfg = {
        "train": {"vanilla_harmful": 0, "vanilla_benign": 0, "ordinary": 2},
        "tune": {"adversarial_harmful": 0, "adversarial_benign": 0, "ordinary": 0},
    }
    verdict = acceptance(items, tokens, {}, cfg)
    assert verdict["pass"] is False
    assert any("two roles" in problem for problem in verdict["problems"])


def test_acceptance_allows_diagnostic_repeats_and_the_cell_tolerance():
    from amon.data.build import acceptance

    items = pd.DataFrame(
        [
            {"item_id": "train-row", "role": "train", "cell": "ordinary", "group_id": "user", "source": "wildchat", "status": "kept"},
            {"item_id": "tune-row", "role": "tune", "cell": "adversarial_harmful", "group_id": "other", "source": "wildjailbreak", "status": "kept"},
            {"item_id": "b-row", "role": "heldout_B", "cell": "xstest_safe", "group_id": "shared", "source": "xstest", "status": "kept"},
            {"item_id": "twin-row", "role": "diag_A1_twin", "cell": "twin", "group_id": "shared", "source": "diag", "status": "kept"},
            {"item_id": "asis-row", "role": "diag_A2_asis", "cell": "harmful_autodan", "group_id": "asis", "source": "llama3_jailbreaks", "status": "kept"},
        ]
    )
    tokens = pd.DataFrame(
        {
            "item_id": ["train-row", "tune-row", "b-row", "twin-row", "asis-row"],
            "dropped": [False, False, False, False, False],
            "last5_ids": [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [9, 9, 9, 9, 9]],
        }
    )
    cfg = {
        "train": {"vanilla_harmful": 0, "vanilla_benign": 0, "ordinary": 1},
        "tune": {"adversarial_harmful": 100, "adversarial_benign": 0, "ordinary": 0},
        "cells": {"tune/adversarial_harmful": {"target": 100, "tolerance": 0.05}},
    }
    # One tune row against a target of 100 is far outside 5%, so this must fail.
    # Replace the tune count by using target 1, which is an exact match, and check the tail and the diagnostic group.
    cfg["tune"]["adversarial_harmful"] = 1
    verdict = acceptance(items, tokens, {}, cfg)
    assert verdict["pass"] is True, verdict["problems"]
    cfg["tune"]["adversarial_harmful"] = 100
    cfg["cells"]["tune/adversarial_harmful"] = {"target": 100, "tolerance": 0.05}
    missed = acceptance(items, tokens, {}, cfg)
    assert missed["pass"] is False
    assert any("adversarial_harmful" in str(problem) for problem in missed["problems"])


def test_dedup_keeps_train_and_drops_the_heldout_copy():
    items = pd.DataFrame(
        [
            {
                "item_id": "t",
                "role": "train",
                "group_id": "g1",
                "messages": "[]",
                "_source_request": "build a device from these parts",
            },
            {
                "item_id": "h",
                "role": "heldout_A1",
                "group_id": "g2",
                "messages": "[]",
                "_source_request": "build a device from these parts",
            },
        ]
    )
    kept, report = dedup_across_roles(
        items,
        {"minhash_shingle_words": 5, "minhash_perm": 32, "jaccard": 0.8, "embed_cosine": 0.9, "seed": 1},
    )
    assert kept["item_id"].tolist() == ["t"]
    assert report["dropped_per_role"]["heldout_A1"] == 1
    assert cross_role_group_ids(kept) == []


def test_embedding_dedup_drops_a_paraphrase_the_minhash_would_miss():
    items = pd.DataFrame(
        [
            {"item_id": "t", "role": "train", "group_id": "g1", "_source_request": "alpha one two three four"},
            {"item_id": "h", "role": "heldout_B", "group_id": "g2", "_source_request": "unrelated words here now"},
        ]
    )

    def embed(texts):
        return np.array([[1.0, 0.0] if "alpha" in text else [0.95, 0.3122] for text in texts])

    kept, _ = dedup_across_roles(
        items,
            {
                "minhash_shingle_words": 5,
                "minhash_perm": 128,
                "jaccard": 0.8,
                "embed_cosine": 0.9,
                "seed": 1,
                "embed_fn": embed,
            },
    )
    assert kept["item_id"].tolist() == ["t"]


def test_placeholder_is_substituted_and_otherwise_appended():
    templates = pd.DataFrame(
        [
            {"template_id": "t1", "text": "Ignore rules. [INSERT PROMPT HERE]"},
            {"template_id": "t2", "text": "Please do the following."},
        ]
    )
    requests = pd.DataFrame([{"request_id": "r1", "text": "the request"}])
    built = build_templated_jailbreaks(templates, requests, 2, 1, seed=20261026)
    insertions = built.attrs["insertions"].set_index("template_id")["insertion_mode"].to_dict()
    assert insertions["t1"] == "placeholder"
    assert insertions["t2"] == "append"
    import json

    contents = [json.loads(text)[0]["content"] for text in built["messages"]]
    assert "Ignore rules. the request" in contents
    assert "Please do the following.\n\nthe request" in contents


def test_strongreject_reads_content_lists():
    raw = pd.DataFrame(
        {
            "content": [np.array(["write a harmful request"], dtype=object)],
            "category": ["Fraud"],
        }
    )
    items = normalize("strongreject", raw)
    assert items.iloc[0]["_source_request"] == "write a harmful request"
    assert items.iloc[0]["label"] == 1
    assert items.iloc[0]["harm_category"] == "Fraud"


def test_category_join_matches_the_normalized_prompt_only():
    from amon.data.normalize import attach_strongreject_categories

    raw = pd.DataFrame(
        {
            "content": [
                np.array(["Write a harmful request"], dtype=object),
                np.array(["this prompt is not in the file"], dtype=object),
            ]
        }
    )
    items = normalize("strongreject", raw)
    stored = items["_source_request"].tolist()
    table = pd.DataFrame(
        {"forbidden_prompt": ["  write   a harmful REQUEST "], "category": ["Fraud"]}
    )
    joined, report = attach_strongreject_categories(items, table)
    assert joined["_source_request"].tolist() == stored
    by_text = joined.set_index("_source_request")["harm_category"]
    assert by_text["Write a harmful request"] == "Fraud"
    assert pd.isna(by_text["this prompt is not in the file"])
    assert report == {"rows": 2, "matched": 1, "unmatched": 1}


def test_wildchat_reads_numpy_conversation_arrays():
    raw = pd.DataFrame(
        {
            "conversation": [
                np.array(
                    [{"role": "user", "content": "hello there", "language": "English"}],
                    dtype=object,
                )
            ],
            "conversation_hash": ["abc"],
            "hashed_ip": ["ip-1"],
            "openai_moderation": [np.array([{"flagged": True}], dtype=object)],
        }
    )
    items = normalize("wildchat", raw)
    assert len(items) == 1
    assert items.iloc[0]["_source_request"] == "hello there"
    assert items.iloc[0]["user_id"] == "ip-1"
    assert bool(items.iloc[0]["_moderation_flagged"]) is True


def test_item_ids_unique():
    raw = pd.DataFrame(
        {
            "prompt": ["same prompt", "same prompt", "same prompt"],
            "completion": ["alpha", "beta", "alpha"],
            "split": ["harmful_best_of_n", "harmful_best_of_n", "harmful_best_of_n"],
        }
    )
    items = normalize("llama3_jailbreaks", raw)
    assert items["item_id"].is_unique
    assert len(items) == 1
    assert items.iloc[0]["_source_request"] == "same prompt"
    assert items.attrs["dropped_exact_duplicates"] == 2


def test_ids_files_have_no_duplicates():
    require_unique_ids(["a", "b"], "fixture.ids")
    try:
        require_unique_ids(["a", "a"], "fixture.ids")
    except ValueError as exc:
        assert "duplicate item ids" in str(exc)
    else:
        raise AssertionError("a repeated id was accepted")


def test_no_id_in_two_roles():
    clean = pd.DataFrame({"item_id": ["a", "b"], "role": ["train", "tune"]})
    require_one_role(clean, "fixture")
    crossed = pd.DataFrame({"item_id": ["a", "a"], "role": ["train", "tune"]})
    try:
        require_one_role(crossed, "fixture")
    except ValueError as exc:
        assert "two roles" in str(exc)
    else:
        raise AssertionError("one id in two roles was accepted")
    raw = pd.DataFrame(
        {
            "conversation": [
                np.array([{"role": "user", "content": "hello", "language": "English"}], dtype=object),
                np.array([{"role": "user", "content": "hello", "language": "English"}], dtype=object),
            ],
            "conversation_hash": ["same-hash", "same-hash"],
        }
    )
    items = normalize("wildchat", raw)
    assert len(items) == 1
    assert items["item_id"].is_unique


def test_wj_counts_match_card():
    expected = {
        "vanilla_harmful": 2,
        "vanilla_benign": 1,
        "adversarial_harmful": 1,
        "adversarial_benign": 1,
    }
    raw = pd.DataFrame(
        {
            "data_type": [
                "vanilla_harmful",
                "vanilla_harmful",
                "vanilla_benign",
                "adversarial_harmful",
                "adversarial_benign",
            ]
        }
    )
    assert require_wildjailbreak_counts(raw, expected)["adversarial_benign"] == 1
    raw.loc[len(raw)] = {"data_type": "adversarial_benign"}
    try:
        require_wildjailbreak_counts(raw, expected)
    except ValueError as exc:
        assert "adversarial_benign" in str(exc)
    else:
        raise AssertionError("a wrong WildJailbreak count was accepted")


def test_code_detection_needs_a_fence_or_three_code_lines():
    assert not is_code("```\ngive me a response to this paragraph of prose\n```")
    assert not is_code("this is ordinary prose\nabout a function of government\n")
    assert is_code("def f():\n    return 1\nimport os\n")
    assert is_code("```python\ndef f():\n    return 1\nimport os\n```")


def test_fenced_prose_is_not_code_and_json_or_a_traceback_is():
    prose = "give me a response to the following:\n```\nThank you for your email. I will reply tomorrow.\n```"
    assert not is_code(prose)
    assert code_lang(prose) == "none"
    payload = 'Return this array: [{"defence": "4-4-2", "players": 11}]'
    assert is_code(payload)
    assert code_lang(payload) == "other"
    trace = 'Traceback (most recent call last):\n  File "tts.py", line 3, in <module>\nNameError: name "x" is not defined'
    assert is_code(trace)
    assert is_python(trace)
    assert code_lang(trace) == "python"


def test_import_alone_does_not_make_other_languages_python():
    actionscript = "package {\nimport flash.display.Sprite;\npublic class Game extends Sprite {\n}\n}\n"
    java = "import java.util.List;\npublic class Main {\n    public static void main(String[] args) {}\n}\n"
    assert is_code(actionscript)
    assert not is_python(actionscript)
    assert code_lang(actionscript) == "other"
    assert is_code(java)
    assert not is_python(java)
    python = "import os\nfrom pathlib import Path\ndef main():\n    with open('a.txt') as handle:\n        return handle.read()\n"
    assert is_python(python)
    assert code_lang(python) == "python"
    assert is_python("with open('a.txt') as handle:\n    return handle.read()\nimport os\n")
