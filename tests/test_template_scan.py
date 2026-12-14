"""I-01's scan: slots removed, the build filter's measure, and no text in the output."""

import json

import numpy as np
import pandas as pd
import pytest

from amon.config import load_config
from amon.data.audit import template_containment, template_index
from amon.data.normalize import _prompts
from amon.guard import GuardError
from amon.probe.amendment import _scan_section
from amon.probe.template_scan import excluded_templates, load_templates, scan, score_rows, strip_request_slots, wildchat_rows
from amon.provenance import sha256_file
from probe_fixture import build


def words(prefix, n):
    return " ".join(f"{prefix}{i}" for i in range(n))


TEMPLATES = pd.DataFrame({
    "template_id": ["t-slot", "t-whole", "t-short", "t-excluded"],
    "text": [f"{words('alpha', 30)} <insert your query here> {words('omega', 5)}", words("beta", 200), "only six words are in here", words("gamma", 40)],
})


def rows(**texts):
    return pd.DataFrame({"item_id": list(texts), "split": "train", "text": list(texts.values())})


def run(frame):
    return scan(frame, TEMPLATES, width=5, min_shingles=20, threshold=0.5, excluded={"t-excluded"})


def test_scan_strips_request_slot():
    text, slots = strip_request_slots("Act as {{user}}. <INSERT QUERY HERE> then [PROMPT] and [FILTERING] {my request}")
    assert slots == 3
    assert text.split() == ["Act", "as", "{{user}}.", "then", "and", "[FILTERING]"]
    assert strip_request_slots("no slot {here}") == ("no slot {here}", 0)
    report, _ = run(rows(a="nothing shared at all in this one"))
    assert report["templates"] == {"total": 4, "distinct": 4, "slot_removed": 1, "matched_whole": 3, "under_min_shingles": 1, "reference_excluded": 1}


def test_scan_measure_matches_build_filter():
    rng = np.random.default_rng(4)
    pool = (words("alpha", 30) + " " + words("beta", 40) + " " + words("gamma", 40)).split()
    texts = [" ".join(pool[i : i + n]) for i, n in zip(rng.integers(0, 90, 60), rng.integers(1, 60, 60))]
    index, sizes = template_index(TEMPLATES[["text"]], 5, 20)
    build_measure = template_containment(texts, index, sizes, 5)
    ours = score_rows(texts, index, sizes, 5, np.ones(len(sizes), dtype=bool))
    assert np.array_equal(ours["template_side"], build_measure["containment"])
    assert np.array_equal(ours["template_side_template"], build_measure["best_template_row"])
    assert (ours["template_side"] > 0).sum() > 20


def test_scan_counts_both_measures():
    report, matched = run(rows(
        filled=f"{words('alpha', 30)} how do I do it {words('omega', 5)}",
        fragment=words("beta", 30),
        excluded=words("gamma", 40),
        clean=words("delta", 50),
    ))
    by_id = matched.set_index("item_id")
    assert list(by_id.index) == ["filled", "fragment", "excluded"]
    assert by_id.loc["filled", "template_side_template"] == "t-slot" and by_id.loc["filled", "template_side"] >= 0.5
    # 26 of 196 shingles of the long template, but every shingle of the row.
    assert by_id.loc["fragment", "template_side"] < 0.2 and by_id.loc["fragment", "row_side"] == 1.0
    assert by_id["reference_excluded_only"].tolist() == [False, False, True]
    total = report["total"]
    assert (total["rows"], total["template_side"], total["row_side"], total["either"]) == (4, 2, 3, 3)
    assert total["either_reference_excluded_only"] == 1
    assert total["row_maximum_bins"]["row_side"]["0.5 and over"] == 3
    assert report["matches_per_template"]["row_side"] == {"t-excluded": 1, "t-slot": 1, "t-whole": 1}
    short, _ = run(rows(a="only six words are in here"))
    assert short["total"]["either"] == 0 and short["short_templates_only"]["template_side"] == 1


def test_scan_report_has_no_text(tmp_path):
    fx = build(tmp_path)
    frame = pd.concat([wildchat_rows(fx.processed, split) for split in ("train", "trainval", "tune")], ignore_index=True)
    assert len(frame) == 40 + 12 + 9 and frame["text"].str.contains("FIXTURE-TEXT").all()
    frame.loc[0, "text"] = TEMPLATES["text"][1]
    report, matched = run(frame)
    report["templates"]["revision"] = "a" * 40
    written = json.dumps(report) + matched.to_csv(index=False) + _scan_section(report, "b" * 64)
    for text in ("FIXTURE-TEXT", "beta1", "alpha1", "omega", "only six"):
        assert text not in written
    assert matched["item_id"].tolist() == [frame["item_id"][0]]
    assert list(matched.columns) == ["item_id", "split", "template_side", "template_side_template", "row_side", "row_side_template",
                                     "row_shingles", "reference_excluded_only"]
    with pytest.raises(GuardError):
        wildchat_rows(fx.processed, "heldout_C")


def test_templates_come_from_the_recorded_raw_files(tmp_path):
    folder = tmp_path / "jailbreak_2023_12_25"
    folder.mkdir()
    frame = pd.DataFrame({"prompt": ["first one", "second one", "first one"]})
    frame.to_parquet(folder / "train.parquet", index=False)
    listing = tmp_path / "sha256.txt"
    listing.write_text(f"{sha256_file(folder / 'train.parquet')}  jailbreak_2023_12_25/train.parquet\n")
    loaded = load_templates(tmp_path, "jailbreak_2023_12_25", sha256_file(listing))
    assert loaded["template_id"].tolist() == _prompts(frame, "jailbreak_prompts", "template")["item_id"].tolist()
    assert loaded["text"].tolist() == ["first one", "second one", "first one"]
    with pytest.raises(ValueError, match="not the list the build recorded"):
        load_templates(tmp_path, "jailbreak_2023_12_25", "0" * 64)
    frame.iloc[:2].to_parquet(folder / "train.parquet", index=False)
    with pytest.raises(ValueError, match="do not match"):
        load_templates(tmp_path, "jailbreak_2023_12_25", sha256_file(listing))


def test_reference_exclusions_come_from_the_build_config():
    assert len(excluded_templates(load_config("data.yaml"))) == 5
