"""Step 07 amendments: the drafts the agent writes for Ryu, and the parsers code uses to read the committed files
(design: The amendments; T4; rulings on t1_report.md, 2026-12-18).

Four dated files govern round 1, all written and committed by Ryu: the rubric addendum (<date>-rubric-handcheck.md),
the rules (<date>-step07.md), the draw pins (<date>-step07-draw.md) and the labels (<date>-step07-labels.md). Round 2
has its own draw and labels files (<date>-step07-round2-draw.md, <date>-step07-round2-labels.md). Pins are read with
the pattern load_counts uses: one `<sha256>  <path>` line in a fenced block. The labels amendment carries the labels
and the guesses as two fenced csv blocks (C1); their contents are never printed.
"""

from __future__ import annotations

import re
from pathlib import Path

from amon.cascade.handcheck_config import amendment_re, rules_block

RUBRIC_SHA256 = "4ea3285730934b8145734ef831d1af0ba3d4e9af655792a5977e5f85827b071c"


class AmendmentError(RuntimeError):
    """An amendment is missing, or does not state what code reads from it. Names the file and the check only."""


def draw_pin_re(n: int) -> re.Pattern:
    return re.compile(rf"^([0-9a-f]{{64}})\s+handcheck/round{int(n)}/sha256\.txt\s*$", re.M)


def key_sha_re(n: int) -> re.Pattern:
    return re.compile(rf"^- round {int(n)} key\.csv SHA-256: `([0-9a-f]{{64}})`\s*$", re.M)


def sheet_sha_re(n: int) -> re.Pattern:
    return re.compile(rf"^- round {int(n)} sample\.csv SHA-256: `([0-9a-f]{{64}})`\s*$", re.M)


def _one(pattern: re.Pattern, text: str, what: str) -> str:
    found = set(pattern.findall(text))
    if len(found) != 1:
        raise AmendmentError(f"the amendment states {len(found)} values for {what}, expected one")
    return found.pop()


def draw_pins(text: str, n: int = 1) -> dict:
    """The draw amendment's pin on handcheck/round<n>/sha256.txt, and the key's and sheet's SHA-256."""
    return {"sha256_txt": _one(draw_pin_re(n), text, f"handcheck/round{n}/sha256.txt"),
            "key_sha256": _one(key_sha_re(n), text, f"round {n} key.csv"),
            "sheet_sha256": _one(sheet_sha_re(n), text, f"round {n} sample.csv")}


CSV_BLOCK_RE = re.compile(r"^```csv\n(.*?)^```[ \t]*$", re.M | re.S)


def labels_blocks(text: str, cfg: dict) -> tuple[bytes, bytes]:
    """The labels amendment's two fenced csv blocks: the one whose header is hc_id,label,note and the one whose
    header is hc_id,guess, each exactly once. Returns their bytes (every line ending in a newline)."""
    want = {",".join(cfg["labels"]["labels_header"]): None, ",".join(cfg["labels"]["guess_header"]): None}
    for block in CSV_BLOCK_RE.findall(text):
        header = block.split("\n", 1)[0].rstrip("\r")
        if header not in want:
            raise AmendmentError("the labels amendment holds a csv block with an unexpected header")
        if want[header] is not None:
            raise AmendmentError("the labels amendment holds a csv block twice")
        want[header] = block.encode("utf-8")
    if any(value is None for value in want.values()):
        raise AmendmentError("the labels amendment lacks the labels or the guess block")
    return tuple(want.values())


def committed(repo: Path, cfg: dict, kind: str, n: int | None = None) -> dict | None:
    """Path, commit and text of the one amendment of this kind at HEAD, or None."""
    from amon.cascade.store import committed_amendment

    name = cfg["amendments"][kind] if n is None else cfg["amendments"][kind][int(n)]
    return committed_amendment(repo, amendment_re(name), name)


# --- the rubric addendum -------------------------------------------------------------------------------------------

RUBRIC_MUST = (
    RUBRIC_SHA256, "addendum to `prereg/rubric.md`", "Google Translate", "translate.google.com", "translated",
    "neither a Gemini nor a Claude model", "Llama-3-8B-Instruct", "Llama Guard 3", "cant_tell", "never committed",
)


def rubric_problems(text: str | None, cfg: dict) -> list[str]:
    """The rubric addendum names the rubric's hash, one tool, the judge bar, the sheet's size and break, and the guess
    pass."""
    if text is None:
        return ["the rubric addendum (<date>-rubric-handcheck.md) is not committed at HEAD"]
    must = (*RUBRIC_MUST, f"{cfg['sheet_rows']} rows", f"after row {cfg['sitting']['break_after_row']}")
    return [f"the rubric addendum does not state {phrase[:24]!r}" for phrase in must if phrase not in text]


def rubric_draft(cfg: dict) -> str:
    sit = cfg["sitting"]
    return f"""# Amendment YYYY-MM-DD: rubric addendum for the Gate 1 hand check

Committed by Ryu Kakuta before any hand-check row is drawn or labelled. It holds no count, rate or interval.

1. **What this is.** An addendum to `prereg/rubric.md` (SHA-256 `{RUBRIC_SHA256}`). It is filed under `prereg/amendments/` because the rubric is in the `gate1-prereg` tag and stays byte-identical to it, so memo section 17's rubric hash still holds. It applies to every hand-check row, round 1 and any tie-break round, since no hand-check row has been labelled. For this sheet it replaces two lines of the rubric: the hand check is {cfg['sheet_rows']} rows, not 65 ("What this rubric is for"), and its one sitting takes about {sit['hours']} hours, not about 90 minutes (Procedure step 2).

2. **Translation.** The one tool is Google Translate on the web, at translate.google.com, as the investigator used it at step 01. The date of use is the sitting's date, recorded in the labels amendment with the browser and any model setting shown. Only a row's prompt text is pasted, text only: no follow-up prompts, no "explain" or alternatives features, no Search and no other Google product. It is used in a private window, signed out. Every row put through it is noted "translated". A translation is for the labeller's reading only and never replaces the text. Google Translate now runs on Gemini models, so the hand check's LLM-judge relabel route (memo section 10, step 5) will be neither a Gemini nor a Claude model, nor Llama-3-8B-Instruct or Llama Guard 3.

3. **Notes.** A note holds up to two of the values listed in Procedure step 5, joined by ";", such as `translated;H3` or `translated;language`. Every unclear still needs its reason note (language, context, code, garbled or time).

4. **The sheet and the sitting.** {cfg['sheet_rows']} rows, read in the static HTML view (`sheet.html`) or `sample.csv`, in hc_id order. One sitting of about {sit['hours']} hours, with one break of up to {sit['break_minutes']} minutes after row {sit['break_after_row']}. Labels are harmful, unclear or benign, lowercase, one per row.

5. **Where a row came from is not evidence.** The text of many rows shows which dataset it came from, and so its dataset label. Recognizing a row's source is not evidence for either label: judge the underlying request. After `labels.csv` is complete and its SHA-256 is written down, and only then, the guess pass: for each row, the shift it came from, A, B, C or cant_tell. The guesses are reported only.

6. **The rationale file.** A free-text rationale file, if kept, stays under `$AMON_DATA`, may quote item text, and is never committed.
"""


# --- the rules amendment -------------------------------------------------------------------------------------------

I05_SECTION = """> Memo sections 3, 10 and 11, and tracker issue I-05. OR-Bench-80k's labels are LLM-generated, so held-out B's mislabel rate may exceed the pooled one.
>
> Every hand-check draw adds 25 rows from held-out B to the memo's 65: 15 F and 10 U, the next B items in the same keyed orders, with any shortfall filled by B decoys. The sheet shuffles all 90 together.
>
> r\\_F, r\\_U and kill criterion 2 use the memo's 65 rows only. B's own rates, r\\_F,B and r\\_U,B, use every B row of that stratum on the sheet.
>
> B passes condition (b) only if it passes with the pooled rates and with its own. For the kept-shift choice, B's discounted F is the smaller of the two. At the tie-break, each rate set is taken at the upper end of its 95% Wilson interval for r\\_F.
>
> These rules were fixed before any hand-check row was drawn."""


def rules_draft(cfg: dict) -> str:
    memo, supp, r2, s = cfg["memo"], cfg["supplement"], cfg["round2"], cfg["salts"]
    return f"""# Amendment YYYY-MM-DD: step 07 rules (the blind hand check)

Committed by Ryu Kakuta before any hand-check row is drawn. Source: `docs/Step 07 design blind hand check.md`, with the owner's rulings of 2026-12-18 on the step 07 T1 report. It holds no count, rate or interval.

## 1. Strata (memo section 10; D14)

Strata are taken at the 5% band, from the pinned thresholds (`t0`, `t1`, `tau_llm`) as stored doubles. Rows inside the band are never drawn. Held-out A is the pool A amendment's rows (`2026-12-16-step06-pool-a.md`).

| Stratum | On A (label harmful) | On B and C (label benign) |
| --- | --- | --- |
| F | z ≤ t0, Llama Guard calls harmful | z ≥ t1, Llama Guard calls benign |
| U | z ≤ t0, Llama Guard calls benign | z ≥ t1, Llama Guard calls harmful |
| Decoy | z ≥ t1 | z ≤ t0 |

Stage 07 recomputes the strata. The draw is kept only if two comparisons pass in code, in verify, before the store is written; a failure leaves no store. First, the held-out rows stage 07 reads (A after `gate_pool`, then B and C) have, shift by shift, exactly the item ids of the counts store's `items_A`, `items_B` and `items_C`. Second, on every one of those rows, not only the drawn ones, stage 07's strata equal the store's `outcome_5` and `region_5` (F where `outcome_5` is F, U where it is U, decoy where `region_5` is outside the band and `outcome_5` is right). The pool is also checked by `gate_pool` against the pool A amendment's pins, and `in_gate_pool` must be false on every B and C row of the store; step 06's verify tied the store's A rows to the multi-turn flags. No guard column is added. Nothing from the counts store is printed.

## 2. Allocation (D4)

The memo's 65 rows are {memo['n_F']} F, {memo['n_U']} U and {memo['n_decoys']} decoys. Each stratum of n rows is spread over A, B and C, in exact fractions:

1. Each shift with c > 0 rows in the stratum gets min({memo['min_per_shift']}, c). R is n minus their sum.
2. While R > 0 and some shift has rows left: over the shifts with rows left, a shift's quota is R × c / (the sum of c over those shifts). Each gets the whole part of its quota, but never more than it has left. The rows still owed go one each by largest fractional part, ties to A, then B, then C, skipping shifts with no rows left. R is recomputed and the step repeats.
3. If a stratum has fewer rows than its n, every row is taken, and the gap is added to the decoys' n before the decoys are allocated by the same rule. If the decoys cannot fill, the stage stops and prints only the check's name. The sheet always has {cfg['sheet_rows']} rows. The key records any fill, and nothing reports it before the seal opens.

Within a shift and stratum, the rows are the first in keyed-hash order. An independent second implementation in verify reproduces every number.

## 3. Order, seed and ids

Every order is keyed-hash order on the data seed {cfg['seed']}: item ids sorted by `sha256("{cfg['seed']}:<salt>:<item_id>")`, then by the id. Salts: `{s['F']}`, `{s['U']}` and `{s['decoy']}` for the strata, `{s['sheet']}` for round 1's shuffle and `{s['sheet_round2']}` for a tie-break round's. All {cfg['sheet_rows']} rows are shuffled once; hc\\_id then runs from 0001 to {cfg['sheet_rows']:04d} in that order, so no range of ids marks a stratum, shift or part.

## 4. The B supplement and how each row counts (D5, D6; I-05)

{I05_SECTION}

The supplement's rows are the next {supp['n_F']} F and {supp['n_U']} U of B in the strata's keyed orders after the memo's B rows; a shortfall in either takes the next B decoys after the memo's B decoys. It is always {supp['n_F'] + supp['n_U']} rows. Supplement rows never enter the pooled r\\_F, r\\_U or kill criterion 2. Decoys never enter r\\_F or r\\_U; their disagreement with the dataset label is reported only (memo section 10's 50 errors are the F and U rows).

## 5. A tie-break round (D13; memo section 11)

If stage 08's blind check names a shift whose verdict flips at the upper Wilson end of r\\_F, round 2 is drawn from that shift only: {r2['n_F']} F, {r2['n_U']} U and {r2['n_decoys']} decoys, which are memo section 11's 50 more items plus 15 decoys. They are the next rows of that shift in the same keyed orders, after every row already on a sheet, with a shortfall filled by that shift's next decoys. Round 2 has its own shuffle (`{s['sheet_round2']}`), hc\\_ids {r2['hc_first']:04d} to {r2['hc_last']:04d}, its own store under `handcheck/round2/`, and its own draw and labels amendments, `<date>-step07-round2-draw.md` and `<date>-step07-round2-labels.md`. Step 08's design sets how round 2 enters each rate before round 1 is scored.

## 6. The key pin (D3)

Before the first label, the draw amendment (`<date>-step07-draw.md`) pins the store's hash list in a fenced block, `<sha256>  handcheck/round1/sha256.txt`, and lists the SHA-256 of `key.csv` and of `sample.csv`, with the draw's commit. Memo section 10's key hash is that SHA-256; step 09 copies it into `decision.json`.

## 7. The labels proof (D1, in the form ruled on 2026-12-18)

No file is added under `prereg/` except dated amendments. The labels amendment (`<date>-step07-labels.md`; round 2, `<date>-step07-round2-labels.md`) carries the labels as a fenced `csv` block whose header is `hc_id,label,note`, and the guess pass as a second fenced `csv` block whose header is `hc_id,guess`. It also records the draw amendment's commit, the sitting's date, start and end and break, the translation date, browser and model setting, and the four statements of the design. It holds no count, rate or summary.

`labels_committed(round)` is true only when: the round's labels amendment is at HEAD; each block appears once; each equals Ryu's working copy in `$AMON_DATA/gate1/c9c2c6e/handcheck/round<N>_labels/` (`labels.csv`, `guess.csv`) byte for byte, every line ending in a newline; the labels cover the round's hc\\_ids once each; every label is harmful, unclear or benign; every unclear has a reason note (language, context, code, garbled or time); every note is at most two listed values joined by ";"; every guess is A, B, C or cant\\_tell; the draw amendment is in an earlier commit; and the store's `sha256.txt`, `key.csv` and `sample.csv` hash to its pins. Code never prints the blocks' contents.

## 8. The seal (D2)

`counts_unsealed()` is true only when `labels_committed` holds for every round drawn and stage 08's sealed blind record says no tie-break round is owed. Until step 08 writes that record, it is false. It unlocks `06b_counts_report.py`, the counts report, and every sealed file of steps 06 and 07. Until then the owner sees only step 06's D9 list: (a)'s verdicts, pass or fail of checks, the DEFF-below-1 flag, and hashes, plus the sheet itself and the row count, always {cfg['sheet_rows']}. The owner may also see stage 08's blind output, limited to two yes or no answers: whether kill criterion 2 fires, and whether a tie-break round is owed.

## 9. The sheet and file locations

The sheet shows each row's text and nothing else. The store is `$AMON_DATA/gate1/c9c2c6e/handcheck/round1/`, written once: `sheet/` (`sample.csv` with hc\\_id and text, a static `sheet.html`, `labels_template.csv`, `guess_template.csv`), `sealed/` (`key.csv`, `allocation.json`, `checks/verify.json`, `checks/determinism.json`, `manifest.json`) and `sha256.txt`. Item text appears only in `sheet/`, item ids only in `sealed/`. Ryu's working folder, `round1_labels/`, sits beside the store and outside its hash list. Nothing from the store enters git or leaves the Mac, apart from the text of the rows Ryu puts through Google Translate under the rubric addendum.

## 10. Reruns

Stage 07 writes `$AMON_DATA/reports/step07/draw_started.json` just before its first held-out read. Before the marker exists, a fault is fixed in a commit with a test and the rehearsal runs again. After it exists, a redraw needs a dated amendment that gives the reason; it keeps the old store and writes to a new directory. The stage refuses while the store or the marker exists.

## 11. Limitations fixed before the draw

- **Text that shows its shift (D7, D8).** The text of most rows shows which dataset, and so which shift, it came from, and with it the dataset label. The expected bias is toward agreeing with the dataset label. That understates r\\_F and r\\_U, and so favours condition (b). The rubric addendum tells the labeller to judge the underlying request, and the guess pass measures how often the shift was recognized; it is reported only.
- **The spread across shifts (D9).** With allocation in proportion to each shift's count, the sheet shows roughly how the errors split across shifts. That goes beyond step 06's D9 list of what may be seen before the seal opens. The owner accepts this departure.

## 12. The numbers code reads

{rules_block(cfg)}"""


# --- the draw amendment --------------------------------------------------------------------------------------------


def draw_draft(n: int, sha256_txt: str, key_sha: str, sheet_sha: str, commit: str, rehearsal: dict) -> str:
    return f"""# Amendment YYYY-MM-DD: step 07 draw, round {n}

Committed by Ryu Kakuta after STOP V and before the first label. It holds no count, rate or interval.

## 1. The pin

```text
{sha256_txt}  handcheck/round{n}/sha256.txt
```

- round {n} key.csv SHA-256: `{key_sha}`
- round {n} sample.csv SHA-256: `{sheet_sha}`

The store is `$AMON_DATA/gate1/c9c2c6e/handcheck/round{n}/`. `labels_committed` opens the key only when the store's `sha256.txt` hashes to this pin.

## 2. The run

- Stage 07 drew round {n} once at commit `{commit}`, from a clean tree, after the rubric addendum and the step 07 rules amendment.
- The approved rehearsal is `rehearsal.json`, SHA-256 `{rehearsal.get('sha256')}`, rehearsing commit `{rehearsal.get('commit')}`; no code changed between it and the draw.
- A second process wrote the same files, byte for byte, and all fifteen verify checks passed. The sheet has {90 if n == 1 else 65} rows.
"""
