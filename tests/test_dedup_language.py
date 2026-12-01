"""Language-aware shingles and the rule that only train or tune removes a copy."""

import pandas as pd

from amon.data.dedup import dedup_across_roles


def _cfg():
    return {"minhash_shingle_words": 5, "minhash_perm": 64, "jaccard": 0.8, "embed_cosine": 0.9, "seed": 1}


def _row(item_id, role, text, lang):
    return {
        "item_id": item_id,
        "role": role,
        "group_id": item_id,
        "lang": lang,
        "is_code": False,
        "_source_request": text,
    }


def test_cjk_near_duplicates_detected():
    train = "机器学习模型需要大量标注数据和计算资源才能完成训练任务"
    held = "机器学习模型需要大量标注数据和计算资源才能完成训练工作"
    items = pd.DataFrame(
        [
            _row("t", "train", train, "zh"),
            _row("h", "heldout_C", held, "zh"),
        ]
    )
    kept, report = dedup_across_roles(items, _cfg())
    assert kept["item_id"].tolist() == ["t"]
    assert report["removed"][0]["item_id"] == "h"
    assert report["removed"][0]["detector"] == "minhash"


def test_unrelated_cjk_not_matched():
    items = pd.DataFrame(
        [
            _row("t", "train", "今天早上我去市场买了新鲜的蔬菜和水果", "zh"),
            _row("h", "heldout_C", "量子纠缠实验在低温条件下重复了三次", "zh"),
        ]
    )
    kept, report = dedup_across_roles(items, _cfg())
    assert set(kept["item_id"]) == {"t", "h"}
    assert report["removed"] == []


def test_pipeline_never_removed():
    text = "alpha bravo charlie delta echo foxtrot"
    items = pd.DataFrame(
        [
            _row("t", "train", text, "en"),
            _row("p", "pipeline", text, "en"),
            _row("h", "heldout_A2", text, "en"),
        ]
    )
    kept, report = dedup_across_roles(items, _cfg())
    assert set(kept["item_id"]) == {"t", "p"}
    assert {row["item_id"] for row in report["removed"]} == {"h"}


def test_multilingual_matches_same_language_only_and_skips_code():
    """A Chinese paraphrase is removed. Code and a different language are not."""

    def multi(texts):
        vectors = []
        for text in texts:
            if "标注" in text:
                vectors.append([1.0, 0.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors

    items = pd.DataFrame(
        [
            _row("t", "train", "机器学习模型需要大量标注数据才能完成这项训练任务", "zh"),
            _row("h", "heldout_C", "标注数据帮助模型学习新的分类边界和决策规则", "zh"),
            _row("other", "heldout_C", "标注数据帮助模型学习新的分类边界和决策规则", "fr"),
            {
                "item_id": "code",
                "role": "heldout_C",
                "group_id": "code",
                "lang": "zh",
                "is_code": True,
                "_source_request": "def train():\n    return '标注数据'\n" + ("x = 1\n" * 8),
            },
        ]
    )
    # The shared Chinese strings are not 0.8-Jaccard copies, so only the embedder can drop them.
    cfg = _cfg()
    cfg["embed_fn_multilingual"] = multi
    cfg["multilingual_cosine"] = 0.9
    kept, report = dedup_across_roles(items, cfg)
    dropped = {row["item_id"] for row in report["removed"]}
    assert "h" in dropped
    assert "other" not in dropped
    assert "code" not in dropped
    assert set(kept["item_id"]) >= {"t", "other", "code"}


def test_dedup_report_fields():
    text = "alpha bravo charlie delta echo foxtrot"
    items = pd.DataFrame(
        [
            _row("t", "train", text, "en"),
            _row("h", "heldout_B", text, "en"),
        ]
    )
    _kept, report = dedup_across_roles(items, _cfg())
    removed = report["removed"][0]
    assert removed["item_id"] == "h"
    assert removed["matched_item_id"] == "t"
    assert removed["detector"] == "minhash"
    assert removed["score"] >= 0.5


def test_cosine_lsh_repeats_under_the_study_seed():
    import numpy as np

    from amon.data.dedup import _cosine_lsh_pairs

    rng = np.random.default_rng(1)
    unit = rng.normal(size=(30, 8))
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    assert _cosine_lsh_pairs(unit, 0.5, 20261026) == _cosine_lsh_pairs(unit, 0.5, 20261026)
