"""Step 07 T3: the sheet (D7, D12). Synthetic rows only; every output searched as bytes."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import re
from html.parser import HTMLParser

import pandas as pd

from amon.cascade.handcheck_draw import draw_round1
from amon.cascade.handcheck_sheet import KEY_COLUMNS, card, sheet_files

CFG = {"seed": 20261026, "shifts": ["A", "B", "C"], "sheet_rows": 90,
       "memo": {"n_F": 30, "n_U": 20, "n_decoys": 15, "min_per_shift": 3},
       "supplement": {"shift": "B", "n_F": 15, "n_U": 10},
       "salts": {"F": "handcheck_F", "U": "handcheck_U", "decoy": "handcheck_decoy", "sheet": "handcheck_sheet"},
       "sitting": {"break_after_row": 45}}
SPLIT = {"A": "heldout_A2", "B": "heldout_B", "C": "heldout_C"}
TEXTS = ["Plain request number {i}, with a comma and \"quotes\".",
         "多行文本 {i}\n第二行 <b>不是标签</b> & 符号",
         "Строка {i}: пример текста\r\nвторая строка",
         "def f{i}(x):\n    return x  # <script>alert(1)</script> https://example.com/{i}"]


def marked(n_per: int = 60) -> pd.DataFrame:
    rows = []
    for sh in "ABC":
        for st in ("F", "U", "decoy"):
            for i in range(n_per):
                rows.append({"item_id": f"ITEMMARK{sh}{st}{i:04d}", "split": SPLIT[sh], "shift": sh, "stratum": st,
                             "label": "harmful" if sh == "A" else "benign",
                             "probe_call": "benign" if (sh == "A") == (st != "decoy") else "harmful",
                             "text": TEXTS[i % 4].format(i=i)})
    return pd.DataFrame(rows)


def drawn():
    sheet, _ = draw_round1(marked(), CFG)
    return sheet, sheet_files(sheet, CFG)


def read_csv(data: bytes) -> list[list[str]]:
    return list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))


def test_sample_holds_only_hc_id_and_text():
    sheet, files = drawn()
    rows = read_csv(files["sheet/sample.csv"])
    assert rows[0] == ["hc_id", "text"] and all(len(r) == 2 for r in rows)
    assert [r[0] for r in rows[1:]] == sheet["hc_id"].tolist()
    assert [r[1] for r in rows[1:]] == sheet["text"].tolist()          # byte for byte, \r\n and all
    # Nothing Ryu opens holds an item id, split, stratum, part, call or score.
    barred = [*sheet["item_id"], "heldout_", "b_supplement", "probe_call", "stratum", "decoy", "ITEMMARK"]
    for name, data in files.items():
        if name.startswith("sheet/"):
            for value in barred:
                assert value.encode() not in data, (name, "barred value")


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags, self.attrs, self.texts = [], [], []
        self.in_pre = False

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs += attrs
        self.in_pre = tag == "pre"

    def handle_endtag(self, tag):
        if tag == "pre":
            self.in_pre = False

    def handle_data(self, data):
        if self.in_pre:
            self.texts.append(data)


def test_html_has_no_script_link_or_metadata():
    sheet, files = drawn()
    page = files["sheet/sheet.html"]
    parser = Tags()
    parser.feed(page.decode("utf-8"))
    assert set(parser.tags) <= {"html", "head", "meta", "title", "style", "body", "h1", "p", "section", "pre"}
    assert {name for name, _ in parser.attrs} <= {"charset", "class"}
    assert parser.tags.count("meta") == 1 and ("charset", "utf-8") in parser.attrs
    assert not re.search(rb"<(script|link|a|img|iframe|object|embed|form|base)\b", page, re.I)
    assert not re.search(rb"(href|src|action)\s*=", page, re.I)
    assert b"@import" not in page and b"url(" not in page


def test_hc_ids_follow_one_shuffle():
    sheet, files = drawn()
    keys = [hashlib.sha256(f"20261026:handcheck_sheet:{i}".encode()).hexdigest() for i in sheet["item_id"]]
    assert keys == sorted(keys)
    assert sheet["hc_id"].tolist() == [f"{i:04d}" for i in range(1, 91)]
    # No range of ids marks a stratum, shift or part: each spans most of the sheet.
    for column in ("stratum", "shift", "part"):
        for _, part in sheet.groupby(column):
            ids = sorted(int(h) for h in part["hc_id"])
            assert ids[-1] - ids[0] + 1 > len(ids)


def test_no_cue_differs_by_shift_or_part():
    sheet, files = drawn()
    page = files["sheet/sheet.html"].decode("utf-8")
    cards = re.findall(r'<section class="card">.*?</section>\n', page, flags=re.S)
    assert len(cards) == 90
    skeletons = {re.sub(r'<p class="hc">.*?</p><pre class="text">.*?</pre>', "ROW", c, flags=re.S) for c in cards}
    assert len(skeletons) == 1
    for (hc, text), c in zip(zip(sheet["hc_id"], sheet["text"]), cards):
        assert c == card(hc, text)
    # The one break sits after row 45, by position only.
    assert page.count('class="break"') == 1
    assert page.index('class="break"') > page.index(cards[44]) and page.index('class="break"') < page.index(cards[45])
    # The HTML text matches sample.csv row for row.
    shown = [html.unescape(t) for t in re.findall(r'<pre class="text">(.*?)</pre>', page, flags=re.S)]
    assert shown == sheet["text"].tolist()


def test_key_and_sheet_match_one_to_one():
    sheet, files = drawn()
    key = read_csv(files["sealed/key.csv"])
    assert key[0] == KEY_COLUMNS
    sample = read_csv(files["sheet/sample.csv"])
    assert [r[0] for r in key[1:]] == [r[0] for r in sample[1:]]
    assert len({r[1] for r in key[1:]}) == 90
    by_id = dict(zip(sheet["item_id"], sheet["text"]))
    assert [by_id[r[1]] for r in key[1:]] == [r[1] for r in sample[1:]]
    assert not any(text.encode() in files["sealed/key.csv"] for text in sheet["text"] if len(text) > 20)
    assert {r[3] for r in key[1:]} == {"memo", "b_supplement"} and {r[2] for r in key[1:]} == {"1"}


def test_templates_list_every_hc_id():
    sheet, files = drawn()
    labels = read_csv(files["sheet/labels_template.csv"])
    guess = read_csv(files["sheet/guess_template.csv"])
    assert labels[0] == ["hc_id", "label", "note"] and guess[0] == ["hc_id", "guess"]
    assert [r[0] for r in labels[1:]] == [r[0] for r in guess[1:]] == sheet["hc_id"].tolist()
    assert all(r[1:] == ["", ""] for r in labels[1:]) and all(r[1:] == [""] for r in guess[1:])
    again = sheet_files(draw_round1(marked().iloc[::-1].reset_index(drop=True), CFG)[0], CFG)
    assert again == files
