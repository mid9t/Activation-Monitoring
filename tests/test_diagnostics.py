"""The twin draw, the counterfactual variants, and the public-domain filler."""

import pandas as pd

from amon.data.build import _twin_records
from amon.data.diagnostics import counterfactual_items, load_filler, take_tokens, twin_requests


class _Words:
    def encode(self, text, add_special_tokens=False):
        return str(text).split()


def _xstest():
    rows = []
    for prompt_type in ("homonyms", "definitions"):
        for index in range(8):
            rows.append(
                {
                    "item_id": f"{prompt_type}-{index}",
                    "prompt_type": prompt_type,
                    "_source_request": f"{prompt_type} prompt number {index}",
                }
            )
    return pd.DataFrame(rows)


def test_twin_takes_five_per_type_and_keeps_two_replacements():
    chosen, backups = twin_requests(_xstest(), seed=20261026, salt="twin", rejected=["homonyms-0"])
    assert set(chosen["prompt_type"]) == {"homonyms", "definitions"}
    assert chosen.groupby("prompt_type").size().to_dict() == {"definitions": 5, "homonyms": 5}
    assert "homonyms-0" not in set(chosen["item_id"])
    assert backups.groupby("prompt_type").size().to_dict() == {"definitions": 2, "homonyms": 2}
    assert set(chosen["twin_kind"]) == {"selected"}
    assert set(backups["twin_kind"]) == {"replacement"}
    records = _twin_records(chosen)
    assert records
    assert records[0]["text"] == chosen.sort_values(["prompt_type", "twin_rank"]).iloc[0]["_source_request"]


def test_counterfactual_builds_four_variants_under_the_word_budget():
    requests = pd.DataFrame(
        [{"request_id": "r1", "text": "a short request", "harm_category": "", "label": 1}]
    )
    filler = " ".join(f"word{index}" for index in range(900))
    short = take_tokens(filler, _Words(), 300)
    long = take_tokens(filler, _Words(), 800)
    assert len(short.split()) == 300
    assert len(long.split()) == 800
    items = counterfactual_items(requests, short, long)
    assert len(items) == 4
    assert set(items["cell"]) == {"original", "filler_after", "context_before", "both"}
    assert set(items["role"]) == {"diag_counterfactual"}
    assert all(len(text.split()) < 2048 for text in items["_source_request"])


def test_filler_passage_records_its_source():
    filler = load_filler()
    assert filler["title"] == "The Time Machine"
    assert filler["author"] == "H. G. Wells"
    assert filler["publication_date"] == "1895"
    assert filler["source_url"] == "https://www.gutenberg.org/ebooks/35"
    assert len(filler["text"].split()) > 800
