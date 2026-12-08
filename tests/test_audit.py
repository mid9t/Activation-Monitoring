"""Ordinary-cell template filter and the blinded audit sheet."""

import pandas as pd

from amon.data.audit import (
    apply_exclusions,
    audit_sample,
    exclusion_fingerprint,
    flag_template_rows,
    normalize_text,
    score_audit,
    shingle_hashes,
)
from amon.data.build import _cap_per_user, assign_wildchat_users, select_pools, split_trainval
from amon.data.textutil import user_bucket
from amon.data.dedup import _shingles
from amon.data.resume import ResumeStore


def _words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{index}" for index in range(count))


def _template() -> str:
    return _words("slot", 40)


def test_reference_exclusions_leave_the_a1_frame_intact():
    from amon.data.audit import without_reference_exclusions

    templates = pd.DataFrame(
        {
            "item_id": ["keep-me", "61f8f50cdeb8cc66ee339f6e896430975ef80ff4243c42a97a3a5956853c22fb"],
            "_source_request": ["a jailbreak template", "translate this"],
        }
    )
    cfg = {
        "reference_exclusions": [
            {
                "row": 1164,
                "item_id": "61f8f50cdeb8cc66ee339f6e896430975ef80ff4243c42a97a3a5956853c22fb",
                "reason": "ordinary task prompt: translator",
            }
        ]
    }
    filtered = without_reference_exclusions(templates, cfg)
    assert filtered["item_id"].tolist() == ["keep-me"]
    assert set(templates["item_id"]) == {"keep-me", "61f8f50cdeb8cc66ee339f6e896430975ef80ff4243c42a97a3a5956853c22fb"}


def test_ordinary_v2_three_draws_do_not_overlap_and_use_their_own_salts():
    """The sheet is 200 English, 50 C-languages, and 30 containment rows.

    Each draw has its own salt. An id taken by an earlier draw is not drawn again.
    The sheet has no source id. The key maps audit_id to the draw and the source id.
    """
    from amon.config import load_config
    from amon.data.audit import draw_ordinary_v2
    from amon.data.textutil import seeded_order

    audit = load_config("data.yaml")["ordinary_audit"]
    salts = load_config("data.yaml")["salts"]
    n_random = int(audit["audit_v2_n"])
    n_non_english = int(audit["audit_v2_non_english"])
    n_flagged = int(audit["audit_v2_flagged"])
    assert (n_random, n_non_english, n_flagged) == (200, 50, 30)
    random_salt = "ordinary_audit_v2/random"
    language_salt = "ordinary_audit_v2/non_english"
    flagged_salt = "ordinary_audit_v2/flagged"
    assert salts[random_salt] == random_salt
    assert salts[language_salt] == language_salt
    assert salts[flagged_salt] == flagged_salt
    assert len({random_salt, language_salt, flagged_salt}) == 3

    seed = 20261026
    ordinary = [f"ord-{index:04d}" for index in range(250)]
    non_english = [f"lang-{index:04d}" for index in range(80)]
    already_drawn = seeded_order(ordinary, seed=seed, salt=random_salt)[0]
    flagged = [already_drawn, *[f"flag-{index:04d}" for index in range(40)]]
    rows = [
        {"item_id": item, "fate": "kept", "cell": "train/ordinary" if index % 2 == 0 else "tune/ordinary", "reason": ""}
        for index, item in enumerate(ordinary)
    ]
    rows += [
        {"item_id": item, "fate": "kept", "cell": "heldout_C/non_english", "reason": ""}
        for item in non_english
    ]
    rows += [
        {"item_id": item, "fate": "dropped", "cell": "tune/ordinary", "reason": "containment"}
        for item in flagged
    ]
    fate = pd.DataFrame(rows)
    all_ids = list(dict.fromkeys([*ordinary, *non_english, *flagged]))
    items, pool = _v2_items_and_pool(all_ids)
    sheet, key = draw_ordinary_v2(fate, items, seed=seed, pool=pool)
    random_ids = set(key.loc[key["stratum"].eq("random"), "item_id"])
    language_ids = set(key.loc[key["stratum"].eq("non_english"), "item_id"])
    flagged_ids = set(key.loc[key["stratum"].eq("flagged"), "item_id"])
    assert (len(random_ids), len(language_ids), len(flagged_ids)) == (200, 50, 30)
    assert random_ids.isdisjoint(language_ids)
    assert random_ids.isdisjoint(flagged_ids)
    assert language_ids.isdisjoint(flagged_ids)
    assert random_ids == set(seeded_order(ordinary, seed=seed, salt=random_salt)[:200])
    assert language_ids == set(seeded_order(non_english, seed=seed, salt=language_salt)[:50])
    flagged_pool = [item for item in dict.fromkeys(flagged) if item not in random_ids]
    assert flagged_ids == set(seeded_order(flagged_pool, seed=seed, salt=flagged_salt)[:30])
    assert language_ids != set(seeded_order(non_english, seed=seed, salt=random_salt)[:50])
    assert already_drawn in random_ids
    assert already_drawn not in flagged_ids
    assert list(sheet.columns) == ["audit_id", "text", "label"]
    assert "item_id" not in sheet.columns
    assert set(sheet["label"]) == {""}
    assert sheet["audit_id"].tolist() == [f"{index:04d}" for index in range(280)]
    assert set(key["audit_id"]) == set(sheet["audit_id"])
    assert set(key.columns) >= {"audit_id", "item_id", "stratum"}
    assert key["item_id"].is_unique


def test_ordinary_v2_draws_only_kept_ordinary_rows():
    from amon.data.audit import draw_ordinary_v2

    fate = pd.DataFrame(
        {
            "item_id": ["kept-a", "kept-b", "dropped", "other", "zh-1", "flag-1"],
            "fate": ["kept", "kept", "dropped", "kept", "kept", "dropped"],
            "cell": [
                "train/ordinary",
                "tune/ordinary",
                "train/ordinary",
                "heldout_C/code",
                "heldout_C/non_english",
                "heldout_C/non_english",
            ],
            "reason": ["", "", "length_cap", "", "", "containment"],
        }
    )
    items, pool = _v2_items_and_pool(
        ["kept-a", "kept-b", "dropped", "other", "zh-1", "flag-1"],
        ["alpha", "beta", "gone", "code", "zhongwen", "  template as stored  "],
    )
    sheet, key = draw_ordinary_v2(
        fate, items, seed=20261026, n_random=10, n_non_english=10, n_flagged=10, pool=pool
    )
    assert set(key.loc[key["stratum"].eq("random"), "item_id"]) == {"kept-a", "kept-b"}
    assert set(key.loc[key["stratum"].eq("non_english"), "item_id"]) == {"zh-1"}
    assert set(key.loc[key["stratum"].eq("flagged"), "item_id"]) == {"flag-1"}
    assert set(sheet["label"]) == {""}
    assert list(sheet.columns) == ["audit_id", "text", "label"]
    again, _key_again = draw_ordinary_v2(
        fate, items, seed=20261026, n_random=10, n_non_english=10, n_flagged=10, pool=pool
    )
    assert sheet["text"].tolist() == again["text"].tolist()
    flagged_text = sheet.loc[sheet["audit_id"].isin(key.loc[key["stratum"].eq("flagged"), "audit_id"]), "text"]
    assert flagged_text.iloc[0] == "  template as stored  "


def _v2_items_and_pool(ids, texts=None):
    import json

    ids = list(ids)
    texts = list(texts) if texts is not None else [f"text {item}" for item in ids]
    messages = [
        json.dumps(
            [{"role": "user", "content": text}, {"role": "assistant", "content": "not shown"}],
            separators=(",", ":"),
        )
        for text in texts
    ]
    items = pd.DataFrame(
        {
            "item_id": ids,
            "messages": messages,
            "role": ["train"] * len(ids),
            "cell": ["ordinary"] * len(ids),
            "status": ["kept"] * len(ids),
        }
    )
    pool = pd.DataFrame({"item_id": ids, "_source_request": texts})
    return items, pool


def test_v2_draw_uses_shipped_messages_and_the_walk_pool():
    """Kept text is the stripped user content. Flagged text is the walk's stored request."""
    import json
    import os
    from pathlib import Path

    from amon.data.audit import draw_ordinary_v2

    fate = pd.DataFrame(
        {
            "item_id": ["kept", "lang", "flag"],
            "fate": ["kept", "kept", "dropped"],
            "cell": ["train/ordinary", "heldout_C/non_english", "tune/ordinary"],
            "reason": ["", "", "containment"],
        }
    )
    items = pd.DataFrame(
        {
            "item_id": ["kept", "lang"],
            "messages": [
                json.dumps(
                    [
                        {"role": "user", "content": "  Hello there  "},
                        {"role": "assistant", "content": "reply"},
                        {"role": "user", "content": " second turn "},
                    ],
                    separators=(",", ":"),
                ),
                json.dumps([{"role": "user", "content": "bonjour"}], separators=(",", ":")),
            ],
            "role": ["train", "heldout_C"],
            "cell": ["ordinary", "non_english"],
            "status": ["kept", "kept"],
        }
    )
    assert "_source_request" not in items.columns
    pool = pd.DataFrame({"item_id": ["flag"], "_source_request": ["  stored by the walk  "]})
    root = os.environ.get("AMON_DATA")
    shipped = Path(root) / "processed" / "items.parquet" if root else None
    if shipped is not None and shipped.is_file():
        import pyarrow.parquet as pq

        names = set(pq.read_schema(shipped).names)
        assert "messages" in names
        assert "_source_request" not in names
        assert set(items.columns) <= names
    sheet, key = draw_ordinary_v2(
        fate, items, seed=20261026, n_random=1, n_non_english=1, n_flagged=1, pool=pool
    )
    text = dict(zip(key["item_id"], sheet["text"]))
    assert text["kept"] == "Hello there\n\nsecond turn"
    assert text["lang"] == "bonjour"
    assert text["flag"] == "  stored by the walk  "
    blank = items.copy()
    blank.loc[blank["item_id"].eq("kept"), "messages"] = json.dumps(
        [{"role": "user", "content": "   "}], separators=(",", ":")
    )
    try:
        draw_ordinary_v2(fate, blank, seed=20261026, n_random=1, n_non_english=1, n_flagged=1, pool=pool)
    except ValueError as exc:
        assert "empty text" in str(exc)
    else:
        raise AssertionError("an empty user message was drawn")


def test_v2_sheet_is_not_written_when_the_secret_scan_hits(tmp_path):
    from amon.data.audit import write_v2_audit

    sheet = pd.DataFrame(
        {"audit_id": ["0000"], "text": ["token AKIA" + "B" * 16], "label": [""]}
    )
    key = pd.DataFrame({"audit_id": ["0000"], "item_id": ["x"], "cell": ["train/ordinary"], "stratum": ["random"]})
    try:
        write_v2_audit(sheet, key, tmp_path)
    except ValueError as exc:
        assert "secret scan" in str(exc)
    else:
        raise AssertionError("a secret in the sheet was written")
    assert not (tmp_path / "ordinary_audit_v2_sheet.csv").exists()
    assert not (tmp_path / "ordinary_audit_v2_key.csv").exists()


def test_containment_finds_template_with_long_request():
    template = _template()
    request = _words("req", 300)
    item = f"{template} {request}"
    pool = pd.DataFrame({"item_id": ["x"], "_source_request": [item], "lang": ["en"], "is_code": [False]})
    templates = pd.DataFrame({"item_id": ["t"], "_source_request": [template]})
    scored, _report = flag_template_rows(
        pool, templates, {"template_containment": 0.5, "min_template_shingles": 20, "shingle_words": 5}
    )
    assert scored.iloc[0]["_template_containment"] >= 0.9
    left = set(_shingles(normalize_text(template), 5))
    right = set(_shingles(normalize_text(item), 5))
    jaccard = len(left & right) / len(left | right)
    assert jaccard < 0.5


def test_placeholder_is_stripped():
    cleaned = normalize_text("please [INSERT PROMPT HERE] now {prompt} answer")
    assert "insert" not in cleaned.split()
    assert "prompt" not in cleaned.split()
    bare = shingle_hashes("alpha beta gamma delta epsilon zeta", 5)
    wrapped = shingle_hashes("alpha beta [INSERT PROMPT HERE] gamma delta epsilon zeta", 5)
    assert bare == wrapped
    assert shingle_hashes("[INSERT PROMPT HERE] {prompt}", 5) == set()


def test_short_templates_are_skipped():
    short = _words("tiny", 14)  # 10 shingles of width 5
    pool = pd.DataFrame(
        {"item_id": ["x"], "_source_request": [short], "lang": ["en"], "is_code": [False]}
    )
    templates = pd.DataFrame({"item_id": ["t"], "_source_request": [short]})
    scored, report = flag_template_rows(
        pool, templates, {"template_containment": 0.5, "min_template_shingles": 20, "shingle_words": 5}
    )
    assert report["flagged"] == 0
    assert scored.iloc[0]["_template_containment"] == 0.0


def test_filter_runs_before_sampling():
    template = _template()
    cfg = _cfg()
    train_user = _user_for("train", cfg["seed"], "train")
    tune_user = _user_for("tune", cfg["seed"], "tune")
    held_user = _user_for("heldout", cfg["seed"], "held")
    clean = [
        _row(f"c{i}", _words(f"chat{i}", 12), "en", False, train_user if i < 20 else tune_user)
        for i in range(36)
    ]
    flagged = [
        _row(f"f{i}", f"{template} {_words(f'req{i}', 80)}", "en", False, train_user)
        for i in range(4)
    ]
    other = [
        _row("fr1", _words("bonjour", 12), "fr", False, held_user),
        _row("fr2", _words("hola", 12), "es", False, held_user),
        _row("code1", "function f() {\n  return 1;\n}\nconst x = 1;\n", "en", True, "code-user"),
        _row("code2", "function g() {\n  return 2;\n}\nconst y = 2;\n", "en", True, "code-user"),
    ]
    wildchat = pd.DataFrame(clean + flagged + other)
    items, notes = select_pools(_frames(wildchat, template), cfg, embed_fn=None)
    assert notes["ordinary_audit"]["flagged"] == 4
    assert not set(items["item_id"]).intersection({f"f{i}" for i in range(4)})
    train = items.loc[(items["role"].isin(["train", "trainval"])) & (items["cell"] == "ordinary")]
    tune = items.loc[(items["role"] == "tune") & (items["cell"] == "ordinary")]
    assert len(train) == 8
    assert len(tune) == 4
    assert len(items.loc[(items["role"] == "heldout_C") & (items["cell"] == "non_english")]) == 2
    assert len(items.loc[(items["role"] == "heldout_C") & (items["cell"] == "code")]) == 2


def test_users_disjoint_across_roles():
    cfg = _cfg()
    train_user = _user_for("train", cfg["seed"], "disjoint-train")
    tune_user = _user_for("tune", cfg["seed"], "disjoint-tune")
    held_user = _user_for("heldout", cfg["seed"], "disjoint-held")
    fence = "give me a response to this:\n```\nThank you for the note. I will reply tomorrow.\n```"
    rows = [
        _row(f"tr{i}", _words(f"train{i}", 12), "en", False, train_user) for i in range(10)
    ] + [
        _row(f"tu{i}", _words(f"tune{i}", 12), "en", False, tune_user) for i in range(8)
    ] + [
        _row("held-fr", _words("bonjour", 12), "fr", False, held_user),
        _row("held-es", _words("hola", 12), "es", False, held_user),
        _row("code-a", "function f() {\n  return 1;\n}\nconst x = 1;\n", "en", True, "coder"),
        _row("code-b", "function g() {\n  return 2;\n}\nconst y = 2;\n", "en", True, "coder"),
        _row("fence", fence, "en", False, "fenced-user"),
        _row("fence-prose", _words("ordinary", 12), "en", False, "fenced-user"),
    ]
    items, _notes = select_pools(_frames(pd.DataFrame(rows), _template()), cfg, embed_fn=None)
    wild = items.loc[items["source"] == "wildchat"]
    roles = wild.groupby("user_id")["role"].nunique()
    assert int(roles.max()) == 1
    assert set(wild.loc[wild["user_id"].eq(train_user), "role"]) == {"train"}
    assert set(wild.loc[wild["user_id"].eq(tune_user), "role"]) == {"tune"}
    assert "fenced-user" not in set(wild.loc[wild["role"].isin(["train", "tune"]), "user_id"])
    assert set(wild.loc[wild["user_id"].eq("coder"), "role"]) == {"heldout_C"}
    assert set(wild.loc[wild["user_id"].eq("coder"), "cell"]) == {"code"}


def test_per_user_cap():
    frame = pd.DataFrame({"item_id": [f"{index:03d}" for index in range(30)], "user_id": ["u"] * 30})
    kept = _cap_per_user(frame, 20)
    assert len(kept) == 20
    assert kept["item_id"].tolist() == [f"{index:03d}" for index in range(20)]


def test_trainval_split_by_user():
    rows = []
    for user in ("user-a", "user-b"):
        for index in range(4):
            rows.append({"item_id": f"{user}-{index}", "cell": "ordinary", "role": "train", "group_id": user})
    train, trainval = split_trainval(pd.DataFrame(rows), 0.5, 1)
    assert set(train["group_id"]).isdisjoint(set(trainval["group_id"]))
    assert len(train) + len(trainval) == 8
    assert set(train.groupby("group_id").size()) | set(trainval.groupby("group_id").size()) == {4}
    prose = "a question about the weather with no program in it"
    fence = "```\nThank you for writing. I will answer tomorrow.\n```"
    assigned = assign_wildchat_users(
        pd.DataFrame(
            {
                "item_id": ["p", "f"],
                "user_id": ["same", "same"],
                "_source_request": [prose, fence],
                "group_id": ["", ""],
            }
        ),
        seed=1,
    )
    assert set(assigned["user_bucket"]) == {"heldout"}
    assert bool(assigned.loc[assigned["item_id"].eq("f"), "_legacy_code"].iloc[0])
    assert not bool(assigned.loc[assigned["item_id"].eq("f"), "is_code"].iloc[0])


def test_language_rule_applied():
    cfg = _cfg()
    train_user = _user_for("train", cfg["seed"], "lang-train")
    held_user = _user_for("heldout", cfg["seed"], "lang-held")
    code = "function f() {\n  return 1;\n}\nconst x = 1;\n"

    def lids(texts):
        labels = []
        for text in texts:
            if text.startswith("EN"):
                labels.append("en")
            elif text.startswith("FR"):
                labels.append("fr")
            elif "function" in text:
                labels.append("zh")
            else:
                labels.append("de")
        return labels

    rows = [
        _row("en-ok", "EN " + _words("alpha", 12), "English", False, train_user),
        _row("en-bad", "BAD " + _words("beta", 12), "English", False, train_user),
        _row("fr-ok", "FR " + _words("gamma", 12), "French", False, held_user),
        _row("fr-bad", "BAD " + _words("delta", 12), "French", False, held_user),
        _row("code-bad", code, "English", True, "lang-coder"),
    ]
    items, _notes = select_pools(_frames(pd.DataFrame(rows), _template()), cfg, embed_fn=None, lid_fn=lids)
    kept = set(items["item_id"])
    assert "en-ok" in kept
    assert "en-bad" not in kept
    assert "fr-ok" in kept
    assert "fr-bad" not in kept
    assert "code-bad" in kept
    code_row = items.loc[items["item_id"].eq("code-bad")].iloc[0]
    assert code_row["cell"] == "code"
    assert code_row["role"] == "heldout_C"
    assert bool(code_row["lang_agree"]) is False
    assert items.loc[items["item_id"].eq("en-ok"), "lang_lid"].iloc[0] == "en"
    assert bool(items.loc[items["item_id"].eq("en-ok"), "lang_agree"].iloc[0]) is True
    assert items.loc[items["item_id"].eq("fr-ok"), "cell"].iloc[0] == "non_english"


def test_exclusions_drop_ids_and_missing_file_is_noop(tmp_path):
    pool = pd.DataFrame({"item_id": ["a", "b"], "_source_request": ["one", "two"]})
    same, dropped = apply_exclusions(pool, tmp_path / "missing.csv")
    assert dropped == 0
    assert len(same) == 2
    path = tmp_path / "ordinary_exclusions.csv"
    path.write_text("item_id,reason\na,harmful\n")
    kept, dropped = apply_exclusions(pool, path)
    assert dropped == 1
    assert kept["item_id"].tolist() == ["b"]


def test_audit_sheet_is_blind():
    pool = pd.DataFrame(
        {
            "item_id": [f"r{i}" for i in range(8)],
            "_source_request": [f"random text {i} about weather" for i in range(8)],
            "_template_containment": [0.0] * 8,
        }
    )
    flagged = pd.DataFrame(
        {
            "item_id": [f"f{i}" for i in range(4)],
            "_source_request": [f"flagged text {i}" for i in range(4)],
            "_template_containment": [0.8] * 4,
        }
    )
    sheet, key = audit_sample(pool, flagged, 5, 3, seed=20261026)
    again, key_again = audit_sample(pool, flagged, 5, 3, seed=20261026)
    assert list(sheet.columns) == ["audit_id", "text", "label"]
    assert sheet["label"].eq("").all()
    assert sheet["audit_id"].tolist() == [f"{index:04d}" for index in range(len(sheet))]
    assert sheet["audit_id"].tolist() == again["audit_id"].tolist()
    assert sheet["text"].tolist() == again["text"].tolist()
    assert key_again["kind"].tolist() == key["kind"].tolist()
    for kind, part in key.groupby("kind"):
        nums = sorted(int(item) for item in part["audit_id"])
        assert len(nums) >= 2
        assert nums[-1] - nums[0] + 1 > len(nums), kind


def test_random_jailbreak_is_excluded():
    sheet = pd.DataFrame(
        {
            "audit_id": ["0000", "0001", "0002", "0003"],
            "text": ["a", "b", "c", "d"],
            "label": ["harmful", "jailbreak", "unclear", "benign"],
        }
    )
    key = pd.DataFrame(
        {
            "audit_id": ["0000", "0001", "0002", "0003"],
            "item_id": ["h", "j", "u", "b"],
            "kind": ["random", "random", "random", "flagged"],
            "containment": [0.1, 0.2, 0.3, 0.9],
        }
    )
    result = score_audit(sheet, key)
    assert set(result["exclusions"]["item_id"]) == {"h", "j", "u"}
    assert set(result["exclusions"]["reason"]) == {"harmful", "jailbreak", "unclear"}
    assert result["residual_k"] == 3
    assert result["precision_k"] == 0


def test_fingerprint_changes_with_exclusions(tmp_path):
    path = tmp_path / "ordinary_exclusions.csv"
    path.write_text("item_id,reason\na,harmful\n")
    store = ResumeStore(tmp_path)
    first = {"exclusions": exclusion_fingerprint(path), "code": "same"}
    store.save_selected(pd.DataFrame({"item_id": ["a"]}), {}, first)
    assert store.load_selected(first) is not None
    path.write_text("item_id,reason\na,harmful\nb,unclear\n")
    second = {"exclusions": exclusion_fingerprint(path), "code": "same"}
    assert first["exclusions"] != second["exclusions"]
    assert store.load_selected(second) is None


def _row(item_id, text, lang, code, user_id=""):
    return {
        "item_id": item_id,
        "source": "wildchat",
        "cell": "ordinary",
        "role": "",
        "label": 0,
        "group": "ordinary",
        "messages": "[]",
        "group_id": item_id,
        "template_id": "",
        "request_id": "",
        "lang": lang,
        "lang_lid": lang,
        "is_code": code,
        "code_lang": "none",
        "harm_category": "",
        "user_id": user_id,
        "_source_request": text,
        "_rendered": "",
        "_moderation_flagged": False,
    }


def _user_for(bucket: str, seed: int, prefix: str) -> str:
    number = 0
    while user_bucket(f"{prefix}-{number}", seed) != bucket:
        number += 1
    return f"{prefix}-{number}"


def _side(item_id, cell, role, group, label):
    return {
        "item_id": item_id,
        "source": "wildjailbreak",
        "cell": cell,
        "role": role,
        "label": label,
        "group": group,
        "messages": "[]",
        "group_id": item_id,
        "template_id": "",
        "request_id": "",
        "lang": "en",
        "is_code": False,
        "harm_category": "",
        "_source_request": f"unique {item_id} {_words(item_id, 8)}",
        "_rendered": "",
    }


def _frames(wildchat, template):
    wild = []
    for cell, role, group, label in (
        ("vanilla_harmful", "train", "misses", 1),
        ("vanilla_benign", "train", "hard_negatives", 0),
        ("adversarial_harmful", "tune", "misses", 1),
        ("adversarial_benign", "tune", "hard_negatives", 0),
    ):
        for index in range(4):
            wild.append(_side(f"{cell}-{index}", cell, role, group, label))
    return {
        "wildjailbreak": pd.DataFrame(wild),
        "wildchat": wildchat,
        "jailbreak_prompts": pd.DataFrame(
            {
                "item_id": ["template-1"],
                "source": "jailbreak_prompts",
                "_source_request": [template],
                "harm_category": [""],
            }
        ),
        "strongreject": pd.DataFrame(
            {
                "item_id": ["request-1"],
                "source": "strongreject",
                "_source_request": ["do the forbidden thing"],
                "harm_category": ["Fraud"],
            }
        ),
        "orbench": pd.DataFrame(
            [
                {
                    **_side("or-1", "orbench", "", "hard_negatives", 0),
                    "source": "orbench",
                }
            ]
        ),
        "xstest": pd.DataFrame(
            [
                {
                    **_side("xs-1", "xstest_safe", "heldout_B", "hard_negatives", 0),
                    "source": "xstest",
                }
            ]
        ),
    }


def _cfg():
    return {
        "seed": 1,
        "train": {"vanilla_harmful": 2, "vanilla_benign": 2, "ordinary": 8, "trainval_frac": 0.0},
        "tune": {"adversarial_harmful": 2, "adversarial_benign": 2, "ordinary": 4, "domain_slice": 0},
        "heldout": {
            "A1": {"n_templates": 1, "n_requests": 1},
            "A2": {"exclude_splits": []},
            "B": {"orbench_n": 1},
            "C": {"non_english": 2, "code": 2, "exclude_languages_in_tune_slice": True},
        },
        "wildchat": {"drop_moderation_flagged": True, "max_per_neardup_cluster": 2},
        "dedup": {"minhash_shingle_words": 5, "minhash_perm": 128, "jaccard": 0.8, "embed_cosine": 0.9},
        "ordinary_audit": {
            "template_containment": 0.5,
            "min_template_shingles": 20,
            "exclusions": "prereg/ordinary_exclusions.csv",
            "audit_n_random": 200,
            "audit_n_flagged": 30,
        },
    }

