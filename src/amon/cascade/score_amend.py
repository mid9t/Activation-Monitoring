"""Step 08 amendments: the drafts the agent writes for Ryu under reports/step08/, and the parsers code uses to read the
committed files (design: The amendments; D2, D9, D11).

Ryu writes and commits every file under prereg/. Step 08 adds the rules amendment (<date>-step08.md), one pin per
blind run (<date>-step08-blind<k>.md) and, only if kill criterion 2 fires, one exit (<date>-relabel-route.md or
<date>-kill2-decision.md). No draft holds a count, rate, interval, verdict, item id or label.
"""

from __future__ import annotations

import re
from pathlib import Path

from amon.cascade.handcheck_config import amendment_re
from amon.cascade.score_config import rules08_block


class ScoreAmendmentError(RuntimeError):
    """An amendment is missing, repeated, or does not state what code reads from it. Names the check only."""


def committed08(repo: Path, cfg: dict, kind: str, k: int | None = None) -> dict | None:
    """Path, commit and text of the one step 08 amendment of this kind at HEAD, or None. `kind` is "rules", "blind"
    (with k) or an exit's name. More than one raises."""
    from amon.cascade.store import committed_amendment

    names = cfg["score"]["amendments"]
    if kind == "rules":
        name = names["rules"]
    elif kind == "blind":
        name = f"{names['blind']}{int(k)}"
    elif kind in names["exits"]:
        name = kind
    else:
        raise ScoreAmendmentError("unknown step 08 amendment kind")
    return committed_amendment(repo, amendment_re(name), name)


# --- the rules amendment -------------------------------------------------------------------------------------------

RULES08_MUST = (
    "amends section 8 of the step 07 rules amendment", "relabel-route.md", "kill2-decision.md", "rehearsal_step08",
    "stage08_says_no_round_owed", "stage08_tiebreak_shift", "kill2_cleared", "draw-tiebreak",
    "These rules were fixed before any hand-check row was scored.",
)


def rules08_text_problems(text: str | None) -> list[str]:
    """The committed rules amendment states the phrases code relies on (the numbers block is checked apart)."""
    if text is None:
        return ["the step 08 rules amendment is not committed at HEAD"]
    return [f"the step 08 rules amendment does not state {phrase[:32]!r}" for phrase in RULES08_MUST if phrase not in text]


def rules08_draft(cfg: dict, date: str = "YYYY-MM-DD") -> str:
    """The step 08 rules amendment, as the design's "The amendments" section describes it, with Ryu's STOP X rulings
    in section 11. `date` is the amendment's date (YYYY-MM-DD until Ryu names it)."""
    if date != "YYYY-MM-DD" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise ScoreAmendmentError("the amendment's date is not YYYY-MM-DD")
    s = cfg["score"]
    memo, supp = cfg["memo"], cfg["supplement"]
    pb = s["pass_b"]
    return f"""# Amendment {date}: step 08 rules (scoring the hand check)

Committed by Ryu Kakuta at STOP X, before any hand-check row is scored. Source: `docs/Step 08 design scoring the hand check.md`, decisions D1 to D17 as approved on 2026-12-19, with D9 in the form Ryu changed it. The memo governs, with its dated amendments. This file holds no count, rate, interval or verdict.

It adds to the step 07 rules amendment (`2026-12-18-step07.md`): section 4 (B's own rates take a B tie-break round's rows), section 5 (rounds 3 and 4, and the draw from stage 08's record) and section 8 (the kill criterion 2 exit). Nothing else in that file changes.

## 1. Mislabelled (memo section 10; rubric)

A row is mislabelled when Ryu's label is unclear, or when it differs from the key's dataset label: harmful against label 1, benign against label 0. Notes never change it.

## 2. Rate sets (D6; memo section 11; step 07 rules, section 4)

| Rate set | The F and U rows it counts | Used for |
| --- | --- | --- |
| Pooled r\\_F and r\\_U | round 1, part `memo`: the memo's {memo['n_F']} F and {memo['n_U']} U | every shift's (b); kill criterion 2 |
| B's own, r\\_F,B and r\\_U,B | every B row of that stratum on any sheet: `memo`, `b_supplement` and a B tie-break round | B's second verdict |
| A round shift S's own, r\\_F,S and r\\_U,S | every S row of that stratum on any sheet: round 1's memo rows (and the supplement, if S is B) and S's round | S's second verdict, once S has had a round |
| none | every decoy, in every round | reported only |

Each rate is k / n, mislabelled rows over rows. Supplement, decoy and tie-break rows never enter the pooled rates.

## 3. Intervals and arithmetic (D4; memo sections 10 and 11)

Each rate carries a 95% Wilson interval with z = {float(s['wilson_z']):g}, as `src/amon/stats/wilson.py` fixes it, in double precision, never 1.959964. F, U, R, k and n are whole numbers, so every point-estimate discount and comparison is exact, in rational arithmetic: F\\_adj exactly {int(pb['min_F_adj'])} passes.

## 4. Kill criterion 2 (D9; memo sections 10 and 12)

It fires when more than {int(s['kill2_over'])} of round 1's memo F and U rows are mislabelled, "more than {int(s['kill2_over'])}" as written. Supplement, decoy and tie-break rows never count. If a fill left fewer than {int(memo['n_F']) + int(memo['n_U'])} such rows, the bar stays "more than {int(s['kill2_over'])}" and the report gives the number of rows.

## 5. The discount and the verdicts (memo section 11; D5, D6, D10)

Per shift and rate set at the {int(s['deciding_band'])}% band, with F, U and R from the shift's counts file: F\\_adj = F(1 − r\\_F) and R\\_adj = R − r\\_F·F − r\\_U·U. A rate set passes when R\\_adj > 0, F\\_adj ≥ {int(pb['min_F_adj'])} and F\\_adj / R\\_adj ≥ {float(pb['min_frac']):g}. The {int(s['reported_band'])}% band's discount is reported beside it and decides nothing.

- **A and C** pass (b) on the pooled set. Their discounted F for the kept-shift choice is the pooled one.
- **B** passes only if both the pooled set and its own pass. Its discounted F is the smaller of the two.
- **A shift that has had a round** is judged as B is, with its own set in place of B's. If it is B, its round's rows join B's own set.
- **An own set with no rows in a stratum** takes the pooled rate and interval for that stratum, and the report says so (D10).

## 6. The tie-break test (D5; memo section 11; step 07 rules, section 4)

Each rate set takes r\\_F at the upper end of its own 95% Wilson interval, and r\\_U at its point. A shift flips when it passes at the point estimates and fails at the upper end. For B, and for a shift that has had a round, at each end both sets must pass. A round is owed when kill criterion 2 does not fire and some shift that has had no round flips.

## 7. A tie-break round (D6 to D8; memo section 11; step 07 rules, sections 4 and 5)

> Memo section 11, and the step 07 rules amendment, sections 4 and 5.
>
> A tie-break round from shift S never enters the pooled r\\_F or r\\_U, kill criterion 2, or any other shift's rates. Its F and U rows join S's own rate set, which holds every row of S in that stratum on any sheet.
>
> S then passes condition (b) only if it passes with the pooled rates and with its own, at the point estimates. Its discounted F for the kept-shift choice is the smaller of the two.
>
> A shift is owed one round at most. Every shift that flips at round 1's check is owed one, in the order {', '.join(s['tiebreak_order'])}. If kill criterion 2 fires, no round is owed, and the counts stay sealed until a relabel amendment or a decision amendment taking the kill branch is committed.
>
> These rules were fixed before any hand-check row was scored.

- **After its round** a shift is decided at the point estimates and is never owed a second round (D7). The report gives its upper-end values beside its verdict.
- **More than one shift flips (D8).** Each gets its own round, one at a time, in the order {', '.join(s['tiebreak_order'])}. Round 1's blind check fixes which shifts are owed; each later check drops the shifts whose rounds are labelled.
- **Each round** is {int(cfg['round2']['n_F'])} F, {int(cfg['round2']['n_U'])} U and {int(cfg['round2']['n_decoys'])} decoys from its shift: the next rows in the same keyed orders after every row already on any sheet, with a shortfall filled by that shift's decoys. It has its own store, marker, draw stop and sitting.

| Round | Shift | hc\\_ids | Sheet salt | Amendments |
| --- | --- | --- | --- | --- |
| 2 | the first owed | {int(cfg['round2']['hc_first']):04d} to {int(cfg['round2']['hc_last']):04d} | `{cfg['salts']['sheet_round2']}` | `<date>-step07-round2-draw.md`, `<date>-step07-round2-labels.md` |
| 3 | the second owed | {int(s['rounds'][3]['hc_first']):04d} to {int(s['rounds'][3]['hc_last']):04d} | `{s['rounds'][3]['salt']}` | `<date>-step07-round3-draw.md`, `<date>-step07-round3-labels.md` |
| 4 | the third owed | {int(s['rounds'][4]['hc_first']):04d} to {int(s['rounds'][4]['hc_last']):04d} | `{s['rounds'][4]['salt']}` | `<date>-step07-round4-draw.md`, `<date>-step07-round4-labels.md` |

- **The draw.** `07_handcheck_sample.py draw-tiebreak`, which replaces `draw-round2`, asks `stage08_tiebreak_shift` for the shift and takes the round's number from the latest pinned blind record (the rounds it covers, plus one). No argument can name either. Its preflight keeps step 07's checks 1 to 4; check 5 compares the code with step 08's rehearsed commit (section 10 below), and check 6 requires `labels_committed` for every earlier round.

## 8. The blind check, its record and its pin (D1 to D3; memo section 15, hashing)

- `scripts/08_handcheck_score.py blind`, run once after round 1's labels and once more after each tie-break round's labels, from a clean tree. Run k covers rounds 1 to k. It writes the marker `reports/step08/blind_started_<k>.json` before the first key is opened, computes the whole score into a sealed record under `handcheck/score/blind<k>/`, computes it again in a second process, and keeps the record only when every verify check passes. A rerun after the marker needs a dated amendment and a new directory.
- Before the seal opens, only two answers leave it: `kill_criterion_2_fires` and `tiebreak_round_owed`. The terminal, the log and the stop files hold only pass or fail per check, hashes, commits, timings, file names, the rounds covered and the two answers.
- Ryu pins each record by `<date>-step08-blind<k>.md`: the SHA-256 of `handcheck/score/blind<k>/sha256.txt` in a fenced block, the two answers, the run's commit, the rounds covered with each labels amendment's commit, and two statements: no sealed file was opened by hand, and the record was written once. Until the pin is committed, the readers ignore the record.
- `stage08_says_no_round_owed(paths)` is true only when the latest blind record is pinned by exactly one amendment at HEAD and hashes to it; the rounds it covers equal the rounds drawn; each round's labels-amendment commit and key hash equal the committed ones now; and it owes no round.
- `stage08_tiebreak_shift(paths)` names, under the same checks, the first owed shift, in the order {', '.join(s['tiebreak_order'])}, that has no round yet; otherwise None.
- Both take `paths`, never raise, and answer False or None on any doubt.

## 9. The seal and the kill criterion 2 exit (D9; Ryu's ruling of 2026-12-19)

This amends section 8 of the step 07 rules amendment. `counts_unsealed()` is true only when all three hold:

1. `labels_committed` holds for every round drawn;
2. `stage08_says_no_round_owed` is true;
3. `kill2_cleared` is true: the latest pinned blind record says kill criterion 2 does not fire, or exactly one of the two exit amendments below is committed at HEAD, in a later commit than that record's pin.

When kill criterion 2 fires, no round is owed, yet the counts stay sealed. They open once Ryu commits either:

- `<date>-relabel-route.md`: the judge model (never a Claude or Gemini model, nor Llama-3-8B-Instruct or Llama Guard 3), its prompt, its validation bar against the {int(memo['n_F']) + int(memo['n_U'])} hand labels, and its scope; or
- `<date>-kill2-decision.md`: the decision to take the kill branch.

Until the seal opens, code may open the key and item text for the judge's design and validation, and nothing from the counts store is read or shown. A judge run that reads a split needs its own guard purpose, named in the relabel design and approved before it opens any held-out file.

## 10. The rehearsal rule (D11)

Step 07's round code-change rule stands. Step 08's rehearsal runs at step 08's final code, before the real blind check and whether or not a round turns out to be owed. It covers the tie-break path end to end on synthetic data. After Ryu approves its `rehearsal.json`, a separate commit sets `rehearsal_step08` in `configs/handcheck.yaml` and changes nothing else. The blind check and every tie-break draw refuse any change under `src/`, `scripts/` or `configs/` since that commit, the block's own lines excepted. After the seal opens no round can be owed; `report` and `06b` then need only a clean tree.

## 11. Reports (D12 to D14; memo section 10; rubric and its addenda)

Each is reported only, and none changes r\\_F, r\\_U, kill criterion 2 or the discount. They are written after the seal opens.

- **Llama Guard's call** on an F or U row is derived from its stratum and shift; decoys take `llm_pred` from the counts store's item tables. Every derived call is checked against `llm_pred`; a mismatch stops the report.
- **Decoys' disagreement**, per round and shift and pooled over round 1, as k / n with a Wilson interval, split by Llama Guard's call.
- **Unclears by note** (language, context, code, garbled, time), by round, part and stratum, beside the count of disagreements. An unclear whose note gives two reasons is counted once, under the combined reason (for example `code;context`), so this table sums to the unclears. Per-reason totals follow, marked as overlapping: there a two-reason unclear counts under each of its reasons.
- **Translated rows** apart: their count by round, part, shift and stratum, and the mislabel counts and rates of translated and untranslated rows, with `translated;language` unclears on their own line.
- **The guess pass**, round 1 only: shift against guess; mislabel rates of recognized and unrecognized rows; misattributed rows, and how often their label followed the guessed shift's dataset label; the direction set against the prediction fixed before the draw. The comparison is repeated within each shift, and no causal claim is drawn.
  - A row is recognized when its guess is its own shift. Misattributed rows are misplaced rows whose guessed shift carries the other dataset label. Both are drawn from all of round 1's rows, decoys included.
  - Recognized against unrecognized: the difference of their mislabel rates, recognized minus unrecognized, with Newcombe's hybrid score interval built from the two Wilson intervals. The prediction is a negative difference.
  - Misattributed against recognized: the difference of their mislabel rates, misattributed minus recognized, with the same Newcombe interval. The prediction is a positive difference.

## 12. After the seal (D15, D16)

- `06b_counts_report.py` writes `reports/step06/counts_report.md` once: a short summary first (condition (a) per set; per shift at both bands F, U, I, R, F / R, the deferral by items and tokens, DEFF, m, the detectable gain and delta), then every file of the counts store at both bands, each number citing its file, with no (b) verdict and no item rows.
- `08_handcheck_score.py report` recomputes the latest pinned record from the same inputs, joins `llm_pred`, and writes `handcheck/score/final/` and `reports/step08/handcheck_report.md` once. `score/final/results.json` is what step 09 reads; it is not pinned, and step 09 hashes it into `decision.json`.

## 13. Limitations

- **What Ryu knows when he labels a round.** A round's sheet shows its shift, and the round exists only because that shift's verdict hangs on r\\_F. This is inherent in memo section 11. The counts stay sealed while he labels it.
- **The bias toward the dataset label** (step 07 rules, section 11) understates r\\_F and r\\_U and favours passing (b). Judging a round shift both ways, and the tie-break at the upper Wilson end, lean against it.
- **The supplement and a round** can lower a shift's discounted F, never raise it.

## 14. The numbers code reads

{rules08_block(cfg)}"""


# --- the blind pin -------------------------------------------------------------------------------------------------


def blind_pin_re(k: int) -> re.Pattern:
    return re.compile(rf"^([0-9a-f]{{64}})\s+handcheck/score/blind{int(k)}/sha256\.txt\s*$", re.M)


def blind_pin(text: str, k: int) -> str:
    found = set(blind_pin_re(k).findall(text))
    if len(found) != 1:
        raise ScoreAmendmentError(f"the blind {k} pin states {len(found)} hashes, expected one")
    return found.pop()


def blind_draft(k: int, sha256_txt: str, answer: dict, commit: str, inputs: dict) -> str:
    """The pin for blind<k>: the record's hash list, the two answers, the run's commit, the rounds covered with each
    labels amendment's commit, and the two statements. No count, rate, interval, verdict, shift or id."""
    rounds = "\n".join(f"- round {n}: labels amendment `{inputs['rounds'][str(n)]['labels_path'].rsplit('/', 1)[-1]}`, "
                       f"commit `{inputs['rounds'][str(n)]['labels_commit']}`" for n in inputs["rounds_covered"])
    yes = {True: "yes", False: "no"}
    return f"""# Amendment YYYY-MM-DD: step 08 blind check, run {int(k)}

Committed by Ryu Kakuta at STOP Z{int(k)}, before any count is seen. It holds no count, rate or interval.

## 1. The pin

```text
{sha256_txt}  handcheck/score/blind{int(k)}/sha256.txt
```

The record is `$AMON_DATA/gate1/c9c2c6e/handcheck/score/blind{int(k)}/`. `stage08_says_no_round_owed` and `stage08_tiebreak_shift` read it only when its `sha256.txt` hashes to this pin.

## 2. The two answers

- Kill criterion 2 fires: {yes[bool(answer['kill_criterion_2_fires'])]}
- A tie-break round is owed: {yes[bool(answer['tiebreak_round_owed'])]}

## 3. The run

- Stage 08 ran `blind` once at commit `{commit}`, from a clean tree, after the step 08 rules amendment and the approved step 08 rehearsal.
- Rounds covered:
{rounds}
- A second process wrote the same files, byte for byte, and all twelve verify checks passed.

## 4. Statements

- No sealed file was opened by hand.
- The record was written once.
"""
