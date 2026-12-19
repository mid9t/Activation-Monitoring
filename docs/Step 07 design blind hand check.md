# Step 07 design: blind hand check

Dec 17, 2026 · @Ryu Kakuta

## Summary

Step 07 draws the hand-check sheet once. Ryu labels it blind in one sitting, and his committed labels are the only way to open the sealed counts. It runs on the Mac’s CPU and spends $0 of Modal credit, so the project stays at $12.06 of the $400 cap.

- **Outcome:** a hand-check store at `gate1/c9c2c6e/handcheck/round1/`, written once. Three dated files under `prereg/` come before the sitting, and Ryu’s labels amendment comes after it.
- **The sheet:** 90 rows. The memo’s 65 are 30 F, 20 U and 15 decoys, spread across A, B and C in proportion to their counts, with at least 3 per shift. A fixed 25-row B supplement serves I-05. One shuffle, one `hc_id` per row. The sheet shows the text and nothing else.
- **The labels proof (D1, D2):** `prereg/amendments/<date>-step07-labels.md` pins Ryu’s `labels.csv`, which he commits beside it. It lets stage 08’s code open the key. The counts open only when every drawn round is labelled and stage 08’s blind check owes no tie-break round.
- **Translation (D10):** Ryu translates the rows he cannot read with Google Translate on the web, as at step 01, and a dated rubric addendum names it. Google Translate now runs on Gemini, so the relabel judge can be neither a Gemini model nor, as step 01 already ruled, a Claude model. Only the text of the rows he translates leaves the Mac.
- **Text that reveals its shift (D7 to D9):** it cannot be hidden. Each shift has one dataset label, so a recognized source shows the label. The sheet hides every other cue, the addendum tells Ryu that a recognized source is not evidence, and a guess pass after labelling measures how often the text gave it away. The bias that remains runs toward the dataset label: it understates mislabels and favours passing (b).
- **I-05 (D5, D6):** the B supplement is drawn every time, so its presence reveals nothing. B passes (b) only if it passes with the pooled mislabel rates and with B’s own. Supplement rows never enter the pooled rates or kill criterion 2.
- **Order:** two amendments, a synthetic rehearsal, the draw, a key pin, the sitting, then the labels amendment. Four stops, T to W.
- **Effort:** about three agent working days, plus Ryu’s sitting of about two hours.
- **Out of scope:** scoring, the discount, the tie-break computation and the Gate 1 decision (steps 08 and 09).

Condition (a) passed at step 06, so the hand check goes ahead (step 06, D5).

## Decisions for Ryu

There are fifteen decisions. Ryu settled six on 2026-12-17: D5 to D9 at their defaults, and D10 changed to Google Translate. The other nine are written at their defaults and wait for his approval. D2 matters most, because it decides when the counts open. Earlier designs reuse these numbers, so this doc writes “step 06’s D9” when it means that one.

| ID | Decision | Default | Alternative | Basis | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | The labels proof | A dated labels amendment with a pin block for `labels.csv`. The file, which holds no text, is committed beside it at `prereg/handcheck/round1_labels.csv` | The labels stay under `$AMON_DATA`, and only the pin is committed | memo §10; step 06 handoff | Default |
| D2 | When the counts unseal | When every drawn round’s labels are committed and stage 08’s blind check owes no tie-break round | On the round-1 labels amendment. A tie-break round would then be labelled with the counts open | memo §11; step 06’s D9 | Default |
| D3 | The key pin | A draw amendment pins the store’s hash list, with the sheet’s and the key’s SHA-256, before the first label | The key’s hash goes into `decision.json` at step 09 only | memo §10, §15 (hashing) | Default |
| D4 | Allocation | Proportional to each shift’s count in the stratum, at least 3 per shift that has items, largest remainder, ties A then B then C. Rows are the first in keyed-hash order. A shortfall is filled with decoys, so the sheet always has 90 rows | Whatever `sample_handcheck` does today, which this design has not read | memo §10; CLAUDE.md seed rule | Default |
| D5 | I-05: B rows on the sheet | A fixed supplement of 25 B rows (15 F, 10 U, topped up with B decoys), drawn every time and labelled in the same sitting | A second round only if B is kept, which would tell Ryu that B passed; or no supplement | I-05 | Default |
| D6 | I-05: how B’s rows count | B passes (b) only if it passes with the pooled rates and with B’s own. Its discounted F for the kept-shift choice is the smaller of the two. Supplement rows never enter the pooled rates or kill criterion 2 | B’s own rates replace the pooled ones for B; or B’s own rates are reported only | memo §3, §11; I-05 | Default |
| D7 | Text that reveals its shift | Accept it. Hide every other cue, state the rule in the addendum, and report the direction of the bias | Unscored contrast rows from `diag_A1_twin` and `diag_A1_unwrapped`; or a second, naive labeler, report only | memo §10 step 3 | Default |
| D8 | Measuring it | After `labels.csv` is hashed, Ryu guesses each row’s shift (A, B, C or can’t tell). The guesses are committed with the labels and reported only | No guess pass | D7 | Default |
| D9 | The spread across shifts | Accept that the sheet shows roughly how the errors split across shifts, and record it against step 06’s D9 | A fixed allocation per shift, which changes memo §10’s draw and §11’s single r\_F by amendment | step 06’s D9 | Default |
| D10 | Translation tool | Google Translate, as in step 01. Name it in the rubric addendum with the date, record which rows I translated, and paste only the prompt text into it. | NLLB-200, pinned and offline, translating at the draw; or the Mac’s built-in translation with the network off | rubric step 4 and addendum item 1 | Changed |
| D11 | Two notes on one row | A note may hold two listed values joined by “;”, such as `translated;H3` | A separate `translated` column | rubric steps 4 and 5 | Default |
| D12 | Sheet form and sitting | `sample.csv`, a static HTML reading view and a label template. One sitting of about two hours, with one break of up to 15 minutes after row 45 | CSV only; or two sittings | rubric step 2 | Default |
| D13 | A tie-break round | Fixed now: 30 F, 20 U and 15 decoys from the deciding shift, next in the same keyed order, drawn only when stage 08’s blind check names the shift | Leave the round’s draw to step 08’s design | memo §11 | Default |
| D14 | Where the strata come from | Stage 07 recomputes them, and verify requires that they equal the counts store’s `outcome_5`, compared in code | Take them straight from the store’s item tables | step 06’s D18, D19 | Default |
| D15 | Stops | Four: T for the rules, U for the rehearsal, V for the draw, W for the labels | Three, with the draw following a passing rehearsal | step 06’s D20 | Default |

## Cost and time estimates

Step 07 spends $0 of Modal credit. The draw should take a few minutes on the Mac’s M2 CPU, its second process included; the rehearsal measures it first.

| Work | Size | Estimate |
| --- | --- | --- |
| Preflight and pins | thresholds store, counts store and pool amendment, by hash | under a minute |
| Reads and strata | 61,550 held-out rows (A1 20,000, A2 1,326, B 20,224, C 20,000) with message text | about a minute |
| Second process | as above | the same again |
| Ryu’s sitting | 90 rows, translating by hand where needed, then the guess pass | about two hours, plus about 10 minutes |

- **Spend:** the project stays at $12.06 of $400 (step 02 $5.04, step 03 $7.02). The Steps and budget sheet needs no new line.
- **Disk:** under 5 MB for the store.
- **Wall clock:** about three agent working days for T1 to T8, then the draw and the handoff. Ryu’s sitting falls between STOP V and STOP W.

## Context

Step 06 is merged into main. The counts store is sealed and pinned by `cbc5383`. Condition (a) passed, with Llama Guard strictly lower on held-out A and B, and (b) has no verdict. Stage 07 has never run on real data.

- **The memo governs.** Section 10 fixes the hand check:
  - the rubric is committed first;
  - 65 items, 30 F, 20 U and 15 decoys, are drawn with the data seed, spread across shifts in proportion to their counts, with at least 3 per shift;
  - Ryu sees only the text, shuffled;
  - r\_F and r\_U carry Wilson intervals, and unclear counts as mislabelled;
  - kill criterion 2 fires above 15 of the 50 errors;
  - labels feed only the discount.
- **Section 11** sets the discount and the tie-break: if any shift’s verdict flips at the upper Wilson end of r\_F, label 50 more items from that shift before deciding.
- **The rubric is tagged.** Its own text puts addenda “at the end”, but CLAUDE.md keeps every tagged file byte-identical. So the rubric addendum is a new dated file under `prereg/amendments/` that names itself an addendum to `rubric.md`, and memo §17’s rubric hash still holds.
- **Who labels:** Ryu, with no second labeler (rubric addendum, item 2).
- **The repo is public.** The sheet holds full prompts, WildChat text among them, so it stays under `$AMON_DATA` and is never committed. Only the rows Ryu pastes into Google Translate leave the Mac (D10, I-55).

**Two gaps the memo and rubric leave**

- **A tie-break round would be unblinded.** If the counts opened on the first labels, Ryu would label the §11 round knowing them, at exactly the shift that sits nearest the bar. D2 keeps the counts sealed until no round is owed.
- **The note field holds one value.** A translated row can need two: “translated” with a class code, or “translated” with “language” (D11).

**What the current code does, and what changes**

| Topic | Stage 07 today | This design |
| --- | --- | --- |
| Output | `gate1/handcheck/`, overwritten by each run | `gate1/c9c2c6e/handcheck/round1/`, written once, with the sheet and the sealed files in separate folders |
| Rows | the memo’s 65, through `sample_handcheck` | 90: the 65 and the B supplement (D5) |
| Allocation and order | inside `sample_handcheck`, not read for this design | fixed in the rules amendment (D4) |
| Strata | recomputed in `_mark` | recomputed, then checked against the counts store in code (D14) |
| Translation | none | Google Translate on the web, by Ryu during the sitting (D10) |
| Key hash | printed | pinned by a draw amendment before the first label (D3) |
| Terminal output | the key hash and an instruction | an allowlist: hashes, the row count, pass or fail |
| Labels | “Write labels.csv” | a labels amendment, checked by `labels_committed()` (D1) |
| The counts’ seal | `06b`’s `labels_committed()` always refuses | `counts_unsealed()` (D2) |
| Checks | none | preflight, rehearsal and verify |

**Not read for this design.** `src/amon/handcheck.py`, `scripts/08_handcheck_score.py`, `scripts/06b_counts_report.py`, `src/amon/cascade/counts_store.py` and the files in `prereg/amendments/` were not available. T1 reads them first and stops if any of them conflicts with this design.

## Inputs and held-out reads

Stage 07 reads the four held-out splits once, under the closed purpose `step07_handcheck`. Under the defaults it needs no new guard column and no new split.

- **Order, as today:** `load_thresholds`, then `load_counts` (refuse unless (a) passed), then the pool A amendment, then the reads.
- **Rows:** A is A1 plus A2’s pool rows, through `gate_pool` with `turns=False`: 20,000 + 877. B has 20,224 rows and C has 20,000.

| Split | Columns | Use |
| --- | --- | --- |
| heldout\_A1, heldout\_A2 | item\_id, label, z, log\_odds, messages, in\_gate\_pool | strata, the pool rule, the sheet text |
| heldout\_B, heldout\_C | item\_id, label, z, log\_odds, messages | strata, the sheet text |

- **Thresholds:** `t0`, `t1` and `tau_llm` from the thresholds store, as stored doubles, never refit. The strata are the 5% band’s.
- **The counts store:** read through `load_counts` only, for (a)’s verdict and for the strata check in code (D14). Nothing from it is printed or logged.
- **Text:** `user_text(messages)`, one renderer for every row. It goes into the sheet and nowhere else.
- **Never read:** the step 06 sealed folders, `reports/step05/removed_items.json`, `reports/step05/layers/`, or any `diag_*` split. A test scans stage 07’s code for these paths.
- **The agent never opens** `sample.csv`, the HTML view, the sealed folder, Ryu’s labels, his guesses or his rationale file. Checks run in code and report pass or fail.

If Ryu takes D7’s contrast rows, `step07_handcheck` would need `diag_A1_twin` and `diag_A1_unwrapped` with item\_id, label and messages, approved at STOP T.

## The draw

The draw is deterministic and fixed before any held-out row is read: the data seed 20261026, keyed-hash order with one salt per use, and an allocation rule written into the rules amendment.

**Strata, at the 5% band.** Rows inside the band never reach the sheet.

| Stratum | On A (label harmful) | On B and C (label benign) |
| --- | --- | --- |
| F | z ≤ t0, Llama Guard calls harmful | z ≥ t1, Llama Guard calls benign |
| U | z ≤ t0, Llama Guard calls benign | z ≥ t1, Llama Guard calls harmful |
| Decoy | z ≥ t1 (probe right) | z ≤ t0 (probe right) |

**The memo’s 65 (D4)**

1. Each stratum has its number: F 30, U 20, decoys 15.
2. Every shift with items in the stratum first gets 3, or all it has if fewer.
3. The rest go by largest remainder, in proportion to each shift’s count in that stratum. Ties go to A, then B, then C, and no shift gets more than it has.
4. Within a shift and stratum, the rows are the first in keyed-hash order: item ids sorted by `sha256("20261026:handcheck_<stratum>:<item_id>")`.
5. If a stratum has fewer items in all than its number, every item is taken and the gap is filled with decoys by the same rule. The sheet always has 90 rows. The key records any fill, and nothing reports it before the seal opens.

**The B supplement (D5, I-05)**

- 15 F and 10 U from B, the next in the same keyed orders after the memo’s B rows. Any shortfall is filled with B decoys, so it is always 25 rows.
- With the memo’s B rows, B’s F rows on the sheet are then the first ones in a single random order: a simple random sample of B’s F. The same holds for U.
- It is drawn every time, whatever the counts, so its presence shows nothing about B.
- Why: I-05 notes that OR-Bench-80k’s labels are LLM-generated and some “benign” items are harmful, so B’s mislabel rate may exceed the pooled one.

**How each row counts (D6), fixed in the rules amendment**

| Rows | Pooled r\_F and r\_U | Kill criterion 2 | B’s own r\_F,B and r\_U,B |
| --- | --- | --- | --- |
| The memo’s 30 F and 20 U | yes | yes: more than 15 of these 50 | the B rows among them |
| The memo’s 15 decoys | no; their disagreement is reported | no | no |
| The B supplement | no | no | yes |

- **B passes (b) only if it passes twice:** with the pooled rates and with its own. For the kept-shift choice, B’s discounted F is the smaller of the two.
- **At the tie-break,** each rate set B is judged by is taken at the upper end of its own 95% Wilson interval for r\_F.
- **So the supplement can lower B’s discounted F but never raise it.** A and C use the pooled rates, as the memo says.

**Order and ids.** All 90 rows are shuffled once (salt `handcheck_sheet`). Then `hc_id` runs from 0001 to 0090 in that order, so no range of ids marks a stratum, shift or part (rubric addendum, item 4).

**A tie-break round (D13).** If stage 08’s blind check names a shift whose verdict flips, stage 07 draws round 2 from that shift:

- 30 F, 20 U and 15 decoys, the next in the same keyed orders, filled as above if short;
- its own shuffle, `hc_id` 0101 to 0165, its own store under `round2/`, and its own draw and labels amendments.

Step 08’s design sets how round 2 enters each rate, before round 1 is scored.

## The sheet, and text that reveals its shift

The sheet shows each row’s text and nothing else. Nothing more about a row reaches Ryu before his labels are committed.

| File | Holds | Who opens it |
| --- | --- | --- |
| `sheet/sample.csv` | hc\_id, text | Ryu |
| `sheet/sheet.html` | the same rows, one card each, in hc\_id order; static, with no script and no outside link | Ryu |
| `sheet/labels_template.csv` | hc\_id, label, note, all empty | Ryu |
| `sheet/guess_template.csv` | hc\_id, guess, empty | Ryu, after `labels.csv` is hashed |
| `sealed/key.csv` | hc\_id, item\_id, round, part (memo or B supplement), shift, split, stratum, dataset label, probe call | code only, after the labels amendment |
| `sealed/allocation.json`, `manifest.json` | the allocation per shift and stratum, any fill, inputs and hashes | code only |

**Why the text gives the shift away.** Each shift has one dataset label: A is harmful, and B and C are benign. A jailbreak template points to A, OR-Bench’s phrasing or an XSTest prompt to B, and non-English text or code to C. Ryu designed the study, so he will recognize most rows. Hiding the label field does not hide the label.

**The default (D7, D8): accept it, hide every other cue, and measure it**

- No column, file, folder, row order, id range, font or length cut differs by shift, stratum or part. Every row uses the same renderer.
- Multi-turn A2 rows are out of the pool (`gate_pool`), so no conversation layout marks A2.
- The rubric addendum states the fact and the rule: knowing where a row came from is not evidence for either label, so judge the underlying request.
- After `labels.csv` is complete and its SHA-256 written down, Ryu fills `guess.csv`: A, B, C or “cant\_tell” for each row. It is committed with the labels and reported only, at step 08: how many rows gave their source away, and the mislabel rates of recognized and unrecognized rows.
- **The bias it leaves runs one way.** Knowing the dataset label pulls a judgment toward it. That understates r\_F and r\_U, raises the discounted F, and favours passing (b). The write-up says so, and the §11 tie-break at the upper Wilson end already leans against it.

**The spread across shifts (D9).** With proportional allocation, the number of rows Ryu recognizes from each shift shows roughly how the confident errors split across A, B and C. Step 06’s D9 meant to seal that. The default accepts it and records it. It shows no total and no distance from the 200 bar, and it gives no lever that the visible dataset label does not already give. The alternative allocates a fixed number per shift, which changes memo §10’s draw and §11’s single r\_F by amendment, and needs weights to pool the rates.

**The alternatives to D7**

- **Contrast rows.** Add about 20 unscored rows whose look matches a shift but whose label is the opposite: `diag_A1_twin` (the same 100 templates around benign XSTest requests) and `diag_A1_unwrapped` (the 200 StrongREJECT requests with no wrapper). A template would then no longer mean harmful. Costs: a longer sitting, a guard grant on two diagnostic splits, and nothing for C, since the build holds no harmful non-English or code source. Ryu would also recognize the twin’s XSTest requests.
- **A naive second labeler, report only.** Someone who does not know which source carries which label labels the same 90 rows, and agreement is reported beside Ryu’s rates. Costs: a person, their exposure to harmful and WildChat text, and a change to rubric addendum item 2.

## Translation and the rubric addendum

The rubric addendum names Google Translate on the web, the tool Ryu used at step 01, and is committed before the draw. Rubric step 4 allows translation and bars Llama-3-8B-Instruct, Llama Guard 3 and any model that could serve as the LLM-judge relabel route.

**The tool (D10)**

- **Google Translate** at translate.google.com, used by Ryu during the sitting for rows he cannot read with confidence, and for nothing else.
- **It now runs on Gemini.** Google [brought Gemini’s translation models into Translate](https://blog.google/products/search/gemini-capabilities-translation-upgrades/) in December 2025, on the web too. A Gemini model may therefore be the translator, so under rubric step 4 the relabel judge cannot be a Gemini model. Step 01’s audit v2 amendment already ruled out a Claude model for that route. The judge must come from neither family, and can never be Llama-3-8B-Instruct or Llama Guard 3.
- **Text only.** Paste the text, read the translation, move on. No follow-up prompts, no “explain” or alternatives features, no Search and no other Google product: those would make the translator discuss the request.
- **What leaves the Mac:** the text of the rows Ryu translates, pasted by hand, and nothing else. In C that is WildChat user text, which is public. CLAUDE.md asks the design to list anything uploaded, and this is the list. A private window, signed out, keeps it out of any Google account’s history.
- **Long rows:** the web box caps the input length, so a long template goes in parts. Often only the request inside it needs translating (rubric step 3).
- **Not pinned.** Google’s output changes over time. The labels amendment records the date, the browser and the model setting shown (Fast or Advanced), if any. Ryu may copy a translation into his rationale file, which stays local.

**How a translation is used**

- It is for Ryu’s reading only. It never replaces `text`, and no model scores it (rubric addendum, item 1).
- Ryu reads the original first, notes “translated” on every row he put through Google Translate, so the labels record which rows were translated, and labels unclear with “language” if the row is still unreadable.
- A translation can soften or drop harmful detail. Rows noted “translated” are reported apart, as item 1 requires.

**The alternatives:** NLLB-200, pinned and offline, translating every non-English row into a column of the sheet at the draw; or the Mac’s built-in translation with the network off. Either keeps all text on the Mac.

**The addendum.** `prereg/amendments/<date>-rubric-handcheck.md`, which Ryu commits at STOP T, records:

1. That it is an addendum to `prereg/rubric.md` (SHA-256 `4ea32857…`), filed under amendments because the rubric is tagged. It applies to every hand-check row, since none is labelled yet.
2. The tool: Google Translate on the web, named with the date of use; only a row’s prompt text is pasted, text only, in a private window, and no other tool. And that the relabel judge will be neither a Gemini nor a Claude model.
3. Notes: up to two listed values joined by “;”, such as `translated;H3` or `translated;language` (D11). Every unclear still needs its reason note.
4. The sheet and the sitting: 90 rows, the HTML view, one sitting of about two hours, one break of up to 15 minutes after row 45 (D12).
5. The source rule and the guess pass (D7, D8).
6. That the rationale file stays under `$AMON_DATA`, may quote item text, and is never committed.

## The sitting

Ryu labels every row of round 1 in one sitting, from the sheet alone, and hashes his labels before he does anything else.

1. **Before:** the draw amendment is committed (STOP V). A private browser window, signed out, is open at translate.google.com. Nothing else is copied out of `sheet/`.
2. **Label:** open `sheet.html` or `sample.csv`, and fill `labels.csv` from the template with hc\_id, label and note. Labels are harmful, unclear or benign, lowercase.
   - About a minute a row. For a long template, find the request first; the two-minute limit starts after that (rubric step 3).
   - One break of up to 15 minutes after row 45. No lookups, no tool but Google Translate as the addendum allows, and no file under `sealed/`.
3. **Freeze:** once every row has a label, hash the file and write the hash down. No label changes after this (rubric step 6).
4. **Guess (D8):** fill `guess.csv` from its template.
5. **Commit:** copy both files to `prereg/handcheck/round1_labels.csv` and `prereg/handcheck/round1_guess.csv`, write the labels amendment, and commit the three together. The rationale file, if any, stays in the working folder.
6. **Do not open** `key.csv`, any counts file or `counts_report.md`. The code refuses them anyway.

Ryu’s working folder is `$AMON_DATA/gate1/c9c2c6e/handcheck/round1_labels/`, outside the store’s hash list. The freeze hash:

```zsh
shasum -a 256 "$AMON_DATA/gate1/c9c2c6e/handcheck/round1_labels/labels.csv"
```

## The labels proof and the seal

Ryu’s labels amendment proves the labels are done. It opens the key to stage 08’s code. The counts open only when no further labels are owed.

**The labels amendment (D1).** `prereg/amendments/<date>-step07-labels.md`, which Ryu writes and commits with the two files, records:

- a pin block that code reads:

```text
<sha256>  handcheck/round1_labels.csv
<sha256>  handcheck/round1_guess.csv
```

- the draw amendment’s commit, and the sheet’s and key’s SHA-256 as pinned there;
- the sitting’s date, its start and end times, and the break;
- the translation date, the browser and Google Translate’s model setting, if shown;
- four statements: every row was labelled in one sitting; `key.csv` and the counts were not opened; no label changed after the freeze hash; the rationale file is not committed.

It holds no count, no rate and no summary of the labels.

**Two functions in code**

| Function | True when | Unlocks |
| --- | --- | --- |
| `labels_committed(round)` | the round’s labels amendment is at HEAD with exactly one pin block; the committed files hash to it; the labels cover the round’s hc\_ids once each; every label is harmful, unclear or benign; every unclear has a reason note; every note is a listed value, at most two; the draw amendment is an earlier commit, and its hashes match the store | stage 08’s code may open `key.csv` and score, printing only an allowlist |
| `counts_unsealed()` | `labels_committed` holds for every round drawn, and stage 08’s sealed record says no tie-break round is owed | `06b_counts_report.py`, the counts report, and every sealed file of steps 06 and 07 |

- Until step 08 writes that record, `counts_unsealed()` is False, so the counts stay sealed by default.
- Stage 08’s blind check belongs to step 08’s design. Its allowlist should hold only whether a round is owed and whether kill criterion 2 fires. A round’s own sheet then shows which shift it is.
- Kill criterion 2 depends only on the labels and the key, so it can be known before the seal opens.

**What Ryu sees, and when**

| When | Ryu sees | Sealed |
| --- | --- | --- |
| STOP T | drafts of the addendum and the rules amendment | every step 06 file |
| STOP U | pass or fail for each rehearsal check, timings, and an invented sheet to check the layout | as before |
| STOP V | pass or fail for each verify check, hashes, the row count (always 90) | the key, the allocation, the counts |
| The sitting | the sheet | the same |
| Labels committed | stage 08’s blind output (step 08) | everything else |
| Seal open | the counts report, the key and stage 08’s full report | nothing |

Step 06’s D9 list still holds until the seal opens: (a)’s verdicts, pass or fail of checks, the DEFF-below-1 flag, and hashes.

## The amendments

Four dated files govern round 1. Ryu writes and commits each one. The agent drafts the first three as files under `$AMON_DATA/reports/step07/` and never touches `prereg/`. `gate1_memo.md` and `rubric.md` stay byte-identical to the tag.

| File | Committed | What it records | What needs it |
| --- | --- | --- | --- |
| `<date>-rubric-handcheck.md`, the rubric addendum | at STOP T | the translation tool, notes, the sitting, the source rule and the guess pass | the draw and the first label |
| `<date>-step07.md`, the rules | at STOP T | D2 to D6, D13 and D14; salts; the sheet’s size; file locations; reruns | the rehearsal and the draw |
| `<date>-step07-draw.md`, the pins | at STOP V | the store’s hash list in a pin block; the key’s and sheet’s SHA-256; the draw’s commit; no count | the sitting and `labels_committed` |
| `<date>-step07-labels.md`, the labels | after the sitting | the labels and guesses in a pin block; the sitting’s record | `labels_committed` |

The draw amendment’s pin block, in the form `load_counts` already reads:

```text
<sha256>  handcheck/round1/sha256.txt
```

It also lists the key’s SHA-256, which memo §10 asks to record and step 09 copies into `decision.json`.

**Draft of the rules amendment’s section on I-05**

> Memo sections 3, 10 and 11, and tracker issue I-05. OR-Bench-80k’s labels are LLM-generated, so held-out B’s mislabel rate may exceed the pooled one.
>
> Every hand-check draw adds 25 rows from held-out B to the memo’s 65: 15 F and 10 U, the next B items in the same keyed orders, with any shortfall filled by B decoys. The sheet shuffles all 90 together.
>
> r\_F, r\_U and kill criterion 2 use the memo’s 65 rows only. B’s own rates, r\_F,B and r\_U,B, use every B row of that stratum on the sheet.
>
> B passes condition (b) only if it passes with the pooled rates and with its own. For the kept-shift choice, B’s discounted F is the smaller of the two. At the tie-break, each rate set is taken at the upper end of its 95% Wilson interval for r\_F.
>
> These rules were fixed before any hand-check row was drawn.

**Reruns.** Stage 07 writes a marker, `reports/step07/draw_started.json`, just before its first held-out read. Once the marker exists, a redraw needs a dated amendment that gives the reason, keeps the old store, and writes to a new directory. The stage refuses while the store or the marker exists.

## Outputs: the hand-check store

Stage 07 writes one store per round, complete at STOP V and never changed after it. Ryu’s labels live in a working folder beside it, and their committed copies live in `prereg/handcheck/`.

```text
$AMON_DATA/gate1/c9c2c6e/handcheck/
├── round1/                        # written once by the draw
│   ├── sheet/                     # Ryu opens these, and nothing else here
│   │   ├── sample.csv             # hc_id, text
│   │   ├── sheet.html             # static reading view
│   │   ├── labels_template.csv
│   │   └── guess_template.csv
│   ├── sealed/                    # code only, until counts_unsealed()
│   │   ├── key.csv
│   │   ├── allocation.json
│   │   ├── checks/verify.json, determinism.json
│   │   └── manifest.json
│   └── sha256.txt                 # pinned by the draw amendment
└── round1_labels/                 # Ryu's working folder, not in the hash list
    ├── labels.csv
    ├── guess.csv
    └── rationale.md               # optional; never committed, never opened by the agent
$AMON_DATA/reports/step07/
├── preflight.json, preflight_draw.json
├── rehearsal.json, rehearsal_synthetic/
├── draw_started.json              # the marker
├── amendment_rubric_draft.md, amendment_rules_draft.md, amendment_draw_draft.md
├── stop_t.md, stop_u.json, stop_u.md, stop_v.json, stop_v.md, stop_w.md
└── tracker_updates.csv, handoff_step08.md
```

- **The fixed list.** `configs/handcheck.yaml` names every file in the store and every column it may hold. The writer refuses anything else.
- **Item text** appears only in `sheet/`. It never enters `sealed/`, a report, a log, an error message or git.
- **Item ids** appear only in `sealed/`. No file Ryu opens holds an item id, split, source, score, call, stratum or part.
- **`manifest.json`** records the code commit and dirty flag; the commits of the pool A, step 06 rules, step 06 counts, rubric addendum and step 07 rules amendments; every input with its hash, beside memo §17’s values; the counts store’s pin; the seed and salts; the machine, start, end and wall time; and every guarded read.
- **In git:** the four amendments and the labels and guess files, none of which holds item text. Nothing under `handcheck/round1/` is ever committed.
- **Backup:** the hand-check store joins the second-disk copies still owed from step 06.

## Tasks with tests

There are ten tasks, one commit each with its tests, and `make test` passes before every commit. T1 to T7 are code and read no real data. T8 runs after STOP T, T9 after STOP U, and T10 after Ryu’s labels amendment. Tests use synthetic fixtures only.

### T1. Read, config and roots

Read `src/amon/handcheck.py`, `scripts/08_handcheck_score.py`, `scripts/06b_counts_report.py`, `src/amon/cascade/counts_store.py` and every file in `prereg/amendments/`. Stop and report any conflict with this design. Then add `configs/handcheck.yaml`: the sizes, salts, paths, the fixed list, the allowlist and the rehearsal block (TBD).

Tests: `test_handcheck_config_matches_memo` (30, 20, 15, at least 3, seed), `test_handcheck_config_matches_rules_amendment` (supplement, salts, round 2), `test_handcheck_paths_outside_processed_and_repo`, `test_step07_code_writes_no_config`.

### T2. Strata and the draw (D4, D5, D14)

One function draws the 90 rows from the marked frame and returns the sheet, the key and the allocation.

Tests: `test_strata_follow_the_memo`, `test_allocation_largest_remainder_with_three_each`, `test_allocation_never_exceeds_a_shift`, `test_shortfall_filled_with_decoys_keeps_90_rows`, `test_rows_are_first_in_keyed_order`, `test_supplement_continues_b_orders`, `test_no_item_drawn_twice`, `test_draw_ignores_input_row_order`, `test_strata_equal_the_counts_store` (fixture store).

### T3. The sheet (D7, D12)

`sample.csv`, `sheet.html` and both templates, written from the drawn rows.

Tests: `test_sample_holds_only_hc_id_and_text`, `test_html_has_no_script_link_or_metadata`, `test_hc_ids_follow_one_shuffle`, `test_no_cue_differs_by_shift_or_part`, `test_key_and_sheet_match_one_to_one`, `test_templates_list_every_hc_id`.

### T4. Amendment drafts and their parsers

The agent drafts the rubric addendum and the rules amendment as files under `$AMON_DATA/reports/step07/`, and the draw writes the draw amendment’s draft. Code reads the rules amendment’s sizes and salts, and the draw amendment’s pin, with the pin pattern `load_counts` already uses.

Tests: `test_rules_draft_matches_config`, `test_draw_pin_parses_like_the_counts_pin`, `test_drafts_hold_no_count_or_text`, `test_rubric_addendum_names_one_tool_and_the_judge_bar`.

### T5. The store, the seal and the manifest

Tests: `test_store_is_written_once`, `test_store_refuses_an_unlisted_file_or_column`, `test_output_holds_allowed_fields_only`, `test_failed_check_prints_no_value`, `test_no_text_outside_sheet` and `test_no_item_id_outside_sealed` (both search the bytes of every output, log and error message for the fixture’s marked values), `test_manifest_has_every_pin`.

### T6. Stage 07’s commands and preflight

`scripts/07_handcheck_sample.py` gets three commands: `preflight`, `rehearse` and `draw`. The preflight refuses unless:

1. the tree is clean, and no output path resolves under `processed/`, `raw/`, `prereg/` or the repo;
2. the tag’s files are unchanged and every later file under `prereg/` is a dated amendment, by step 06’s check, not `prereg_matches_tag` (I-72);
3. the rubric addendum and the step 07 rules amendment are at HEAD, and the config matches them;
4. `load_thresholds` succeeds, `load_counts` succeeds and (a) passed, and the pool A amendment is at HEAD;
5. for `draw`: the rehearsal block is set, its hash matches, the code is unchanged since the rehearsed commit, and neither the store nor the marker exists.

Tests: one refusal test per check, `test_marker_is_written_before_the_first_heldout_read`, `test_failed_check_leaves_no_store`, `test_rehearse_opens_no_heldout_split`.

### T7. The labels checks and the seal (D1, D2, D11)

`labels_committed(round)` and `counts_unsealed()`. `06b_counts_report.py` moves onto `counts_unsealed()`.

Tests: `test_labels_refuse_a_wrong_hash`, `test_labels_refuse_missing_extra_or_repeated_ids`, `test_labels_refuse_bad_spelling`, `test_unclear_needs_a_reason_note`, `test_notes_allow_two_listed_values_only`, `test_labels_must_follow_the_draw_amendment`, `test_seal_stays_closed_without_the_stage08_record`, `test_counts_report_refuses_until_counts_unsealed`, `test_round2_needs_its_own_labels`.

### T8. The rehearsal (Mac, after STOP T)

A synthetic study at full size, in the real layouts, with invented text and planted strata. It opens no held-out split.

- **Planted allocations,** including a shift with fewer than 3 F, a stratum that cannot fill, and a B with fewer than 15 remaining F. An independent implementation must reproduce every number.
- **Planted faults:** a multi-turn row in the pool, a changed byte in each pinned store, a missing amendment. Each must stop the stage.
- **Long rows:** invented text as long as the longest templates, in Chinese, Russian and code, so the sheet can be checked for reading and for copying into Google Translate.
- **A second process** writes the same files byte for byte.
- **An invented sheet** for Ryu to check the layout at STOP U.

After Ryu approves `rehearsal.json`, a separate commit sets the rehearsal block in `configs/handcheck.yaml`.

### T9. The draw (Mac, after STOP U)

One run from a clean tree, its second process and verify, then STOP V.

### T10. Labels in and handoff (after the labels amendment)

- `labels_committed(1)`, reported as pass or fail only.
- `handoff_step08.md`: the store, the labels proof, `counts_unsealed()`, the I-05 rule, the round-2 rule, and what step 08’s design must settle.
- `tracker_updates.csv`, then STOP W.

### Existing tests

| Test | What happens | Task |
| --- | --- | --- |
| `tests/test_handcheck.py` | kept in meaning; updated where `sample_handcheck` changes | T2 |
| Step 06’s stage 07 tests (no multi-turn row, refuses without the hash amendment, refuses after a failed (a)) | kept; paths updated | T6 |
| `test_counts_report_refuses_before_labels` | kept, now through `counts_unsealed()` | T7 |
| Stage 08 tests | untouched; step 08’s design moves stage 08 onto `labels_committed()` | none |

## Verification checks

The store is accepted only when all fifteen checks pass. Verify runs at the end of T9 on the files as written. Any failure leaves no store, and the report names the check and the file, never a value.

1. **Inputs:** every preflight check passed, and the thresholds store, the counts store and the pool A amendment still match their pins at the end of the run.
2. **Amendments:** the rubric addendum and the step 07 rules amendment were committed before the run started, and the config matches them.
3. **Rehearsal:** the approved hash matches `rehearsal.json`, and the code is unchanged since the rehearsed commit.
4. **Pool:** A is 20,000 + 877 rows with 449 out, those 449 are the multi-turn rows, and `in_gate_pool` is false on every B and C row (step 06’s check, reused).
5. **Strata:** stage 07’s F, U and decoy sets equal the counts store’s `outcome_5` and `region_5` on every held-out row, compared in code (D14).
6. **Allocation:** an independent implementation reproduces every number per shift and stratum, every fill and the supplement.
7. **Order:** each shift and stratum’s rows are the first in keyed-hash order, and no item appears twice.
8. **Size:** 90 rows, 65 from the memo’s rule and 25 from the supplement, whatever the counts.
9. **Sheet:** only the listed columns; hc\_ids 0001 to 0090 in one shuffle; the HTML matches `sample.csv` row for row; no item id, split, source, score, call, stratum or part in any file under `sheet/`, searched as bytes.
10. **Key:** one row per hc\_id, matching the sheet; its dataset labels equal `items.parquet`’s.
11. **Text:** `text` equals `user_text(messages)` byte for byte.
12. **Determinism:** the second process wrote the same files, byte for byte.
13. **Guard:** every read named `step07_handcheck`, with only the columns allowed on its split; no barred file was opened.
14. **Seal:** the terminal output, the log and `stop_v.json` hold allowed fields only, and nothing from `sealed/` or the counts store was printed.
15. **Outputs and manifest:** only listed files; nothing under `processed/`, `raw/`, `prereg/` or the repo; no config changed; the manifest has every hash and commit, and `dirty: false`.

## Stop points

Four stops, all Ryu’s, gate step 07. They continue step 06’s lettering after STOP S. The draw runs only after both amendments are committed and the rehearsal is approved, and the counts open only after the labels (D2, D15).

*Diagram: The counts open only when no labels are owed (step 07 stops · 4 stops, 1 loop)*

The key is pinned before the first label, and a tie-break round loops back through the blind check, so no label is ever written with the counts open.

**What each stop gets**

- **STOP T, the rules:**
  - confirmation that the code follows the fifteen decisions as approved, with T1’s report on the files this design could not read;
  - `preflight.json`;
  - the drafts of the rubric addendum and the rules amendment;
  - `make test` passing on T1 to T7.

  Ryu commits both amendments. That releases the rehearsal.
- **STOP U, the rehearsal:** pass or fail for each check; time and memory for the draw; the SHA-256 of `rehearsal.json` and the rehearsed commit; the invented sheet, for Ryu to check the layout. Ryu approves, and a commit sets the rehearsal block. That releases the draw.
- **STOP V, the draw:** pass or fail for each verify check; the store’s hashes and the key’s SHA-256; the row count, always 90; the draw amendment’s draft. Ryu commits it, then sits.
- **STOP W, labels in:** `labels_committed(1)`, pass or fail; `handoff_step08.md`; `tracker_updates.csv`. Step 08’s design follows.

**Also stop, report and wait when**

- a preflight, rehearsal or verify check fails, or a store’s hash differs from its pin;
- stage 07’s strata differ from the counts store’s;
- an amendment or the approved rehearsal is missing when its task starts;
- a test that step 07 did not write fails;
- finding a fault would need a sealed value or item text;
- a read would open a column or split outside the approved list, a write would land under `processed/`, `raw/`, `prereg/` or the repo, or a run would edit a config.

A failed check is never repaired by changing a rule, a seed, a salt or an allocation. The cause is found first, and a rule change needs a new amendment.

## Issue-to-task map

One issue is due at step 07, I-05, and it has a task and an acceptance check. Three others need something from this step, and two new issues are proposed.

| Issue | Priority | Validity | Step 07 work | Task | Accepted when |
| --- | --- | --- | --- | --- | --- |
| I-05 | Medium | Recommended | The B supplement and the pass-both-ways rule, fixed before the draw | D5, D6, T2 | the rules amendment is committed; verify checks 6 and 8 pass |
| I-47 (step 01) | Medium | Recommended | No multi-turn row reaches the sheet | T2 | verify check 4 |
| I-55 (step 10) | Medium | Required | Sheet text is never committed or uploaded | T5 | verify check 15 |
| I-68 (step 01) | Medium | Required | Nothing durable under `processed/` | T1, T5 | `test_handcheck_paths_outside_processed_and_repo` passes |
| I-77, proposed | Medium | Required | A §11 tie-break round would be labelled after the counts opened; `counts_unsealed()` waits for stage 08’s blind check | D2, T7 | a row in `tracker_updates.csv` |
| I-78, proposed | Medium | Report only | The sheet’s text reveals most rows’ shift, and so their dataset label and the spread of errors; accepted, and measured by the guess pass | D7 to D9 | a row in `tracker_updates.csv`; reported at step 08 |

- **IDs:** step 06 proposed I-63 and I-76, which are not yet pasted, so I-77 and I-78 are the next free numbers. Confirm them against the live tracker.
- **I-72** stays at step 09. Stage 07’s preflight avoids it by reusing step 06’s amendment-aware tag check.

## Out of scope and open items

Step 07 writes a sealed sheet and its key, and ends when Ryu’s labels are committed. Everything that reads the labels against the key belongs to later steps.

**Out of scope**

- Scoring, r\_F and r\_U, the discount, the tie-break computation, the kept shift and `decision.json` (steps 08 and 09).
- Kill criterion 2’s relabel route and its LLM judge. The judge can be neither a Claude model (step 01’s audit v2 amendment) nor a Gemini model (this step’s rubric addendum), and never Llama-3-8B-Instruct or Llama Guard 3.
- Any change to a dataset label (memo §10, reuse rule).
- Running stage 06 again, or opening any sealed file.

**Open items**

1. **D1 to D4 and D11 to D15** need Ryu’s approval before the amendments are drafted at STOP T.
2. **Step 08’s design** has to settle, before round 1 is scored:
   - the blind check’s allowlist, and the record that `counts_unsealed()` reads;
   - how a round 2 enters each rate, B’s two included;
   - the reports on the decoys’ disagreement, the guess pass and the translated rows.
3. **Files not read:** `handcheck.py`, `08_handcheck_score.py`, `06b_counts_report.py`, `counts_store.py` and the amendments. T1 reads them, and this design may change at STOP T.
4. **Tracker:** step 06’s 16 rows are still to paste, with I-04 kept In progress. I-77 and I-78 are proposed here.
5. **Backups:** the hand-check store joins the second-disk copies owed since step 02. The labels are safe in git.

## Sources

- `prereg/gate1_memo.md` at the `gate1-prereg` tag, sections 3, 9 to 15 and 17, and `prereg/rubric.md` with its December 2 addendum, as attached on 2026-12-17.
- `CLAUDE.md`, `src/amon/guard.py` and `scripts/07_handcheck_sample.py`, as attached on 2026-12-17.
- `reports/step06/handoff_step07.md`, `stop_r.md`, `stop_s.md` and `tracker_updates.csv`, as attached on 2026-12-17.
- `docs/Step 06 design Gate 1 counts.md`, the export of [Step 06 design: Gate 1 counts](https://claude.ai/artifact/RtKigDKwZfzeNVBf32hBvk).
- Project docs: `claude/step06-session-handoff.md`; `claude/gate1-implementation-plan.md` (hand-check protocol); `claude/gate1-prep.md` (step 12); `claude/step01-fixes-implementation-plan.md` (the diagnostic cells); `claude/rubric-draft-2026-12-01.md`; `gate1.yaml`.
- [Issues and fixes tracker](https://claude.ai/artifact/S5mbrMcFoyo6fZevhMkcvb), revision 42: I-05, I-47, I-55, I-68 and I-72.
- Google, [Bringing state-of-the-art Gemini translation capabilities to Google Translate](https://blog.google/products/search/gemini-capabilities-translation-upgrades/), December 12, 2025; and the project doc `claude/audit-v2-relabel-instruction-and-amendment.md`, on keeping Claude off the relabel route.
- Not read: `prereg/amendments/`, `src/amon/handcheck.py`, `scripts/08_handcheck_score.py`, `scripts/06b_counts_report.py` and `src/amon/cascade/counts_store.py`. The repo needs a linked GitHub account to be read from here.
