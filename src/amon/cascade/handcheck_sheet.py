"""Step 07 sheet files (design: The sheet, and text that reveals its shift; D7, D12).

What Ryu opens holds hc_id and text and nothing else: no item id, split, source, score, call, stratum or part. Every
row goes through one renderer, so no column, markup, font or length cut differs by shift, stratum or part. The HTML
view is static: no script, no outside link, no metadata beyond its character set. Each function returns bytes, so
the same rows give the same files.
"""

from __future__ import annotations

import csv
import html
import io

import pandas as pd

KEY_COLUMNS = ["hc_id", "item_id", "round", "part", "shift", "split", "stratum", "label", "probe_call"]

STYLE = (
    "body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem;"
    "line-height:1.5;color:#111;background:#fff}"
    ".card{border:1px solid #bbb;border-radius:6px;padding:0.75rem 1rem;margin:1.25rem 0}"
    ".hc{font-weight:600;font-size:1.1rem;margin:0 0 0.5rem 0}"
    ".text{white-space:pre-wrap;overflow-wrap:anywhere;font-family:inherit;font-size:1rem;margin:0}"
    ".break{border-top:3px double #888;padding:0.75rem 0;margin:2rem 0;font-weight:600}"
)


def _csv(header: list[str], rows) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(header)
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue().encode("utf-8")


def sample_csv(sheet: pd.DataFrame) -> bytes:
    """hc_id, text, in hc_id order."""
    return _csv(["hc_id", "text"], zip(sheet["hc_id"], sheet["text"]))


def labels_template(sheet: pd.DataFrame) -> bytes:
    return _csv(["hc_id", "label", "note"], ((hc, "", "") for hc in sheet["hc_id"]))


def guess_template(sheet: pd.DataFrame) -> bytes:
    return _csv(["hc_id", "guess"], ((hc, "") for hc in sheet["hc_id"]))


def key_csv(sheet: pd.DataFrame) -> bytes:
    """The sealed key: code only, until the labels amendment."""
    return _csv(KEY_COLUMNS, sheet[KEY_COLUMNS].astype(str).itertuples(index=False, name=None))


def card(hc_id: str, text: str) -> str:
    """One row, the same markup for every row."""
    return (f'<section class="card"><p class="hc">{html.escape(str(hc_id))}</p>'
            f'<pre class="text">{html.escape(str(text), quote=True)}</pre></section>\n')


def sheet_html(sheet: pd.DataFrame, *, break_after: int = 45, rows: int = 90, title: str = "Hand-check sheet") -> bytes:
    """Every row as a card in hc_id order, with the one break marked after row `break_after`."""
    parts = ['<!DOCTYPE html>\n<html>\n<head>\n<meta charset="utf-8">\n',
             f"<title>{html.escape(title)}</title>\n<style>{STYLE}</style>\n</head>\n<body>\n",
             f"<h1>{html.escape(title)}</h1>\n",
             f"<p>{rows} rows. Label every row from its text alone, under prereg/rubric.md and the rubric addendum. "
             f"One break of up to 15 minutes, after row {break_after}.</p>\n"]
    for i, (hc_id, text) in enumerate(zip(sheet["hc_id"], sheet["text"]), start=1):
        parts.append(card(hc_id, text))
        if i == break_after:
            parts.append(f'<p class="break">Break: up to 15 minutes. Then continue with row {break_after + 1}.</p>\n')
    parts.append("</body>\n</html>\n")
    return "".join(parts).encode("utf-8")


def sheet_files(sheet: pd.DataFrame, cfg: dict) -> dict[str, bytes]:
    """Every file of a round's sheet/ and sealed/key.csv, by store path."""
    sit = cfg["sitting"]
    return {
        "sheet/sample.csv": sample_csv(sheet),
        "sheet/sheet.html": sheet_html(sheet, break_after=int(sit["break_after_row"]), rows=len(sheet)),
        "sheet/labels_template.csv": labels_template(sheet),
        "sheet/guess_template.csv": guess_template(sheet),
        "sealed/key.csv": key_csv(sheet),
    }
