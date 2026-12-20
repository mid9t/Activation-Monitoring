# Step 08 design: scoring the hand check

Dec 19, 2026 · @Ryu Kakuta

## Summary

Step 08 scores Ryu’s hand check in two halves. First, a blind check prints two yes/no answers while the counts stay sealed. Then the full scoring is written once `counts_unsealed()` is true. It runs on the Mac’s CPU and spends $0 of Modal credit, so the project stays at $12.06 of the $400 cap.

- **Outcome:** a score store at `gate1/c9c2c6e/handcheck/score/`. It holds one sealed blind record per labelled set of rounds, each pinned by a dated amendment, and a final report written once after the seal opens. The step 08 rules amendment comes before any score exists.
- **The blind check (D1 to D3):** stage 08 opens the key and labels only through `labels_committed` and two new readers, and reads the counts only through `load_counts`. It computes the whole score into a sealed record and prints only two answers: does kill criterion 2 fire, and is a tie-break round owed. Step 07’s two placeholder readers become readers of that record, valid once its pin is committed.
- **Scoring (D4, D5):** r\_F and r\_U come from the memo’s 65 rows of round 1 only. B’s own rates come from every B row. Intervals are 95% Wilson with z = 1.96. Kill criterion 2 counts the memo’s 50. The discount is exact at the point estimates. B passes only both ways. At the tie-break, each rate set takes r\_F at its own upper Wilson end.
- **A tie-break round (D6 to D8):** its rows give its shift its own rate set, judged both ways as B’s is. They never touch the pooled rates or kill criterion 2. A shift gets one round at most, and every shift that flips gets its own, one at a time, A then B then C.
- **Kill criterion 2 (D9):** if it fires, no round is owed, because memo section 12 checks the labels before the tie-break. The counts then stay sealed until Ryu commits a relabel amendment or a decision amendment taking the kill branch.
- **The round code-change rule (D11):** kept as it stands. Step 08’s rehearsal covers the tie-break path at step 08’s final code, before the real blind check, so a round can be drawn as soon as one is owed.
- **Reports (D12 to D14):** decoys’ disagreement, unclears by note, translated rows, and the guess pass with the direction of the bias. All are reported only.
- **After the seal (D15, D16):** `06b` writes the counts report, and stage 08 writes its full report and the results file step 09 reads.
- **Effort:** about three and a half agent working days, plus about 90 minutes of Ryu’s time per tie-break round, if any is owed.
- **Out of scope:** the kept shift and `decision.json` (step 09, with I-72 and I-76), and the relabel route if kill criterion 2 fires.

## Decisions for Ryu

There are seventeen decisions, and Ryu approved all of them on 2026-12-19: sixteen at their defaults, and D9 changed to keep the counts sealed when kill criterion 2 fires. This doc writes “step 07’s D2” when it means a step 07 decision.

| ID | Decision | Default | Alternative | Basis | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | What the blind check computes | The whole score, sealed: every rate, interval, discount and verdict, and the shifts owed a round. It prints two yes/no answers. After the seal opens, the report recomputes it and must agree | Compute only kill criterion 2 and the tie-break test now, and the rest after the seal opens | step 07 rules §8; memo §15 (hashing) | Approved |
| D2 | The blind record | Written once per labelled set of rounds, under `score/blind<k>/`, with a marker before the key is opened. A dated amendment pins its hash list and states the two answers | A hash list only, with no amendment | memo §15; step 07’s D3 | Approved |
| D3 | The two readers | `stage08_says_no_round_owed` is true only when the latest pinned record covers every drawn round, its inputs match the committed labels and keys, and it owes no round. `stage08_tiebreak_shift` names the next owed shift while that round is undrawn. Any doubt answers False or None | none: step 07 fixed their contracts | step 07 rules §5, §8 | Approved |
| D4 | Arithmetic | Point estimates exact, in rational arithmetic on whole-number counts. Wilson bounds in double precision with z = 1.96, as `src/amon/stats/wilson.py` has it | Floats throughout; or z = 1.959964 | memo §10, §11 | Approved |
| D5 | The tie-break test | At the 5% band, each rate set takes r\_F at its own upper Wilson end and r\_U at its point. A shift flips when it passes at the point estimates and fails at the upper end. B passes at either end only if both its sets pass there | Move r\_U to its upper end too | memo §11; step 07 rules §4 | Approved |
| D6 | How a round enters the rates | Its F and U rows join its shift’s own rate set: every row of that shift and stratum on any sheet. The shift then passes only both ways, and its discounted F for the kept-shift choice is the smaller, as B’s is. The pooled rates and kill criterion 2 stay on round 1’s memo 65 | The round’s rows join the pooled rates for every shift; or the shift’s own rates replace the pooled ones for it | memo §11; step 07 rules §4, §5 | Approved |
| D7 | After a round | Its shift is decided at the point estimates and is never owed a second round | Repeat the tie-break with the new rates, and draw again while it still flips | memo §11 (“before deciding”) | Approved |
| D8 | More than one shift flips | Each gets its own round, one at a time, A then B then C: round 2, then rounds 3 and 4 with hc\_ids 0201 to 0265 and 0301 to 0365 and their own salts | One round 2 sheet holding 65 rows from each flipping shift; or a round for the first only | memo §11 (“any shift”); step 07 rules §5 | Approved |
| D9 | Kill criterion 2 and the seal | Counted on round 1’s memo F and U rows only, “more than 15” as written. If it fires, no round is owed and the counts stay sealed. They open once Ryu commits a relabel amendment (judge, prompt, validation bar, scope) or a decision amendment taking the kill branch. This amends step 07 rules §8 | The seal opens as step 07 defines it, with no round owed | memo §10, §12; Ryu’s ruling of 2026-12-19 | Changed |
| D10 | An own rate set with no rows in a stratum | It takes the pooled rate for that stratum, and the report says so | Judge that shift on the pooled rates alone | step 07 rules §2, §4 | Approved |
| D11 | The round code-change rule | Kept. Step 08’s rehearsal covers the tie-break path at its final code. Ryu approves it, and a commit sets a `rehearsal_step08` block that the blind check and every tie-break draw check against | Narrow preflight check 5 to stage 07’s own files by amendment; or drop it for tie-break rounds | step 07 handoff §6; CLAUDE.md | Approved |
| D12 | Llama Guard’s call | Derived from stratum and shift on F and U rows. Decoys take `llm_pred` from the counts store’s item tables after the seal opens, and verify checks every derived call against `llm_pred` | Leave the decoys’ call out of the report | step 07 rules §1; step 07 handoff §1 | Approved |
| D13 | The guess pass report | Guess against shift; mislabel rates of recognized and unrecognized rows; how often a wrongly guessed row’s label followed the guessed shift’s dataset label; the direction set against the prediction | Counts of recognized rows only | step 07’s D8; step 07 rules §11 | Approved |
| D14 | The other reports | Decoys’ disagreement by shift with Wilson intervals, unclears by note, and translated rows apart. Reported only | none | memo §10; rubric and its addendum | Approved |
| D15 | The counts report behind 06b | Every file of the counts store rendered at both bands, each number citing its file; no (b) verdict and no item rows; written once to `reports/step06/counts_report.md` | Write it under `reports/step08/` | step 06 design; step 07 rules §8 | Approved |
| D16 | What step 09 reads | `score/final/results.json`: per shift, each rate set’s discount and verdict, the (b) verdict and the discounted F for the kept-shift choice, and the rounds run. Not pinned; step 09 hashes it into `decision.json` | Pin it by amendment | memo §12 | Approved |
| D17 | Stops | Four: X for the rules, Y for the rehearsal, Z for each blind answer and AA for the reports. A tie-break round adds its draw stop and loops back to Z | Three, with the blind check run straight after an approved rehearsal | step 07’s D15 | Approved |

## Cost and time estimates

Step 08 spends $0 of Modal credit. Every run is on the Mac’s M2 CPU and reads small files: the keys, the label blocks and three counts files. Only a tie-break round reads held-out text again, through stage 07’s draw.

| Work | Size | Estimate |
| --- | --- | --- |
| Blind check, with its second process and verify | 90 label rows, plus 65 per tie-break round; three counts files | seconds |
| Rehearsal | a synthetic study at full size: round 1, rounds 2 and 3 drawn from planted records, the planted cases, the report after a planted unseal | a few minutes |
| A tie-break round’s draw | as step 07’s draw (9.2 s at `9e87b28`, `reports/step07/stop_v.json`) | about 10 seconds |
| Ryu’s sitting for a tie-break round | 65 rows, then the guess pass | about 90 minutes |
| The report and `06b` | the final record, the item tables’ `llm_pred`, the counts store’s JSON files | under a minute |

- **Spend:** the project stays at $12.06 of $400 (step 02 $5.04, step 03 $7.02). The Steps and budget sheet needs no new line.
- **Disk:** under 5 MB for the score store.
- **Wall clock:** about three and a half agent working days for T1 to T10, then the blind check. Each tie-break round adds its draw, Ryu’s two amendments and his sitting.

## Context

Step 07 is merged into main at `22f836e`. Round 1’s store is pinned by the draw amendment at `fbe28b1`, Ryu’s labels are committed at `8e1de76` and `a622298`, and `labels_committed(1)` is true. `counts_unsealed()` is false and stays false until stage 08 writes a record that owes no round.

- **The memo governs.**
  - Section 10: r\_F and r\_U carry 95% Wilson intervals; unclear counts as mislabelled; kill criterion 2 fires above 15 of the 50 errors; labels feed only the discount.
  - Section 11: F\_adj = F(1 − r\_F) and R\_adj = R − r\_F·F − r\_U·U. (b) passes if some shift has F\_adj ≥ 200 and F\_adj / R\_adj ≥ 0.25 at the 5% band. If any shift’s verdict flips at the upper Wilson end of r\_F, 50 more items come from that shift before deciding.
  - Section 12: the labels are checked before the tie-break, and the tie-break before (b).
- **The step 07 rules amendment** adds the B supplement and the pass-both-ways rule (section 4), the round 2 draw (section 5), the labels proof (section 7) and the seal (section 8). Section 5 leaves to this design how round 2 enters each rate.
- **The rubric** counts unclears by note, and its December 2 addendum reports translated rows apart. The rubric addendum’s item 5 adds the guess pass, reported only.
- **Condition (a) passed** at step 06, so the hand check counts. (b) has no verdict yet.

**What the current code does, and what changes**

| Topic | Today, at `22f836e` | This design |
| --- | --- | --- |
| Stage 08 | `scripts/08_handcheck_score.py` refuses unconditionally (ruling O2) | four commands: `preflight`, `rehearse`, `blind` and `report` |
| Scoring | `score_handcheck` puts every F and U row into r\_F and r\_U, supplement included, reads paths that no longer exist, and has no labels gate | rate sets by `part`, `round` and shift; inputs only through `labels_committed` and two new readers; `score_handcheck` removed |
| Tie-break | `tie_break_flag` compares one discount per shift at point and at the upper end | each rate set at its own upper end; B and any round’s shift both ways; a list of owed shifts |
| The two readers | `stage08_says_no_round_owed` returns False; `stage08_tiebreak_shift` returns None | both read the latest pinned blind record |
| `counts_unsealed()` | always false | three checks: every drawn round labelled, a pinned record that owes no round, and the kill criterion 2 exit (D9) |
| `draw-round2` | refuses: no record; code checked against `fe93fb3` | draws the round the record implies; code checked against step 08’s rehearsed commit (D11) |
| `06b_counts_report.py` | refuses; no writer | writes `counts_report.md` once, after the seal opens |
| Llama Guard’s call | not in `key.csv` | from stratum and shift on F and U rows; `llm_pred` for decoys after the seal (D12) |
| Stage 09 | reads `gate1/handcheck/results.json`, which no longer exists | step 09’s design; stage 08 writes `score/final/results.json` |

**Read for this design**, from the repo at `22f836e`:

- every file under `prereg/amendments/`, except `2026-12-19-step07-labels.md`, which was read by name only;
- stage 07’s code: `src/amon/cascade/handcheck_*.py` and `scripts/07_handcheck_sample.py`;
- `counts_store.py`, `counts_sets.py`, `counts_compute.py`, `headroom.py`, `stats/wilson.py`, `handcheck.py`, `decide.py`, `guard.py`, and scripts 06b, 08 and 09;
- `configs/handcheck.yaml`, `gate1.yaml` and `gate1_counts.yaml`, and the tests named under Tasks.

Nothing under `$AMON_DATA` was opened, and no file holds a count, rate or label from the study.

## Inputs and reads

Stage 08 reads no held-out split, so it needs no guard purpose and `guard.py` does not change. Everything it reads is a pinned store, a committed amendment or a config, each through its existing reader or one this step adds.

| Input | Read through | Before the seal | Use |
| --- | --- | --- | --- |
| Round N’s `sealed/key.csv` | `committed_key(N)`, new: only when `labels_committed(N)` holds and the key hashes to the draw amendment’s pin | code only | hc\_id, item\_id, round, part, shift, stratum, dataset label, probe call |
| Round N’s labels and guesses | `committed_labels(N)`, new: the labels amendment’s two csv blocks, only when `labels_committed(N)` holds | code only | label, note, guess |
| `counts_A.json`, `counts_B.json`, `counts_C.json` | `load_counts` | code only | F, U, I and R at the 5% band (deciding) and the 10% band (reported) |
| `items/items_A.parquet`, `items_B`, `items_C` | `load_counts(...).items(shift)` | never opened | after the seal: `llm_pred` for decoys, and the check on F and U calls (D12) |
| `configs/gate1.yaml` | `load_config` |  | `pass_b` and `kill_if_mislabeled_over`, checked against memo sections 10 and 11 |
| `configs/handcheck.yaml` | `load_handcheck_config` |  | the step 07 numbers, the new `score` section and the `rehearsal_step08` block |
| The step 07 rules, the rubric addendum and the step 08 rules amendment | `committed` |  | the numbers code reads, checked against the config |
| Earlier blind records | their pins | code only | the readers, and the owed list after a round |

- **The two new readers** live in `src/amon/cascade/handcheck_labels.py` beside `labels_committed`. They reuse its checks, so nothing else parses an amendment or opens `sealed/`.
- **Never read:** `sheet/sample.csv`, `sheet/sheet.html`, any split, any `messages` column, Ryu’s rationale file, `handcheck/failures/`, and step 06’s rehearsal and failures folders. The one sheet file opened is `labels_template.csv`, for the round’s hc\_ids, as `labels_committed` already does. A test scans stage 08’s code for these paths.
- **The agent never opens** `sealed/`, the counts store, the score store’s sealed files or the label blocks. Checks run in code and report pass or fail.

## The blind check

The blind check runs once after round 1’s labels, and once more after each tie-break round’s labels. It computes the whole score into a sealed record, and only two yes/no answers leave it (D1).

**When it runs.** `scripts/08_handcheck_score.py blind`, from a clean tree. Run k covers rounds 1 to k. It refuses unless:

1. the tree is clean, and no output resolves under `processed/`, `raw/`, `prereg/` or the repo;
2. the tag’s files are unchanged and every later file under `prereg/` is a dated amendment, by step 06’s check (I-72);
3. the step 07 rules, the rubric addendum and the step 08 rules amendment are at HEAD, and the config matches them and memo sections 10 and 11;
4. `load_counts` succeeds and (a) passed;
5. `labels_committed` holds for rounds 1 to k, and no other round is drawn;
6. `rehearsal_step08` is set, `rehearsal.json` hashes to it, and no code changed since its commit (D11);
7. neither `score/blind<k>/`, its scratch folder nor its marker exists.

**Order.** Preflight, then the marker `reports/step08/blind_started_<k>.json`, written before the first key is opened. Then the reads, the score, a second process that computes it again, and verify. The store is written in a scratch folder and moved into place only when every check passes.

**The sealed record (D2)**

| File | Holds |
| --- | --- |
| `sealed/score.json` | each rate set’s k, n, rate and Wilson bounds; kill criterion 2’s count; per shift and band, F, U, I and R, and each rate set’s discount and verdict at the point estimates and at the upper end; the flips; the owed shifts, in order; the rounds covered |
| `sealed/rows.csv` | one row per labelled hc\_id: hc\_id, item\_id, round, part, shift, stratum, dataset label, probe call, Llama Guard’s call (F and U only), label, note, guess, mislabelled |
| `sealed/inputs.json` | each round’s key and sheet SHA-256 and draw-amendment commit; each labels amendment’s commit and block hashes; the counts pin; the configs’ hashes; the rules amendments’ commits |
| `sealed/checks/verify.json`, `determinism.json` | every check, with its values |
| `sealed/manifest.json` | the code commit and dirty flag, the rehearsal block, machine, start, end and timings |
| `answer.json` | two booleans: `kill_criterion_2_fires`, `tiebreak_round_owed` |
| `sha256.txt` | the hash list, pinned by `<date>-step08-blind<k>.md` |

**What leaves the seal.** The terminal, the log and `stop_z<k>.json` hold only: stage, commit, dirty flag, pass or fail per check, hashes, the rounds covered, the marker, timings and the two answers. They name no shift and hold no count, rate, interval, id or per-shift verdict. A failed check prints its name and file; its values stay in `sealed/checks/verify.json`. The writer reuses stage 07’s `Sink` and `sealed_payload` with stage 08’s own allowlist.

**The pin (D2).** Ryu commits `prereg/amendments/<date>-step08-blind<k>.md`. It holds no count, rate or interval, and records:

```text
<sha256>  handcheck/score/blind<k>/sha256.txt
```

- the two answers, the blind run’s commit, and the rounds covered with each labels amendment’s commit;
- two statements: no sealed file was opened by hand, and the record was written once.

Until the pin is committed, the readers ignore the record. So nothing unseals and no round is drawn on an unpinned record, and the answer sits in git before any count is seen (memo section 15, hashing).

**The two readers (D3)**, in `handcheck_labels.py`, with step 07’s contracts: they take `paths`, never raise, and answer False or None on any doubt.

| Reader | Answers yes only when |
| --- | --- |
| `stage08_says_no_round_owed(paths) -> bool` | the latest blind record is pinned by exactly one amendment at HEAD and hashes to it; the rounds it covers equal `drawn_rounds(paths)`; each round’s labels-amendment commit and key hash equal the committed ones now; and it owes no round |
| `stage08_tiebreak_shift(paths) -> str or None` | the same checks pass and the record owes a round: it names the first owed shift, in the order A, B, C, that has no round yet |

- `counts_unsealed()` now needs three things: every drawn round labelled, `stage08_says_no_round_owed`, and the kill criterion 2 exit below (D9).
- Drawing a round, or leaving its scratch folder, adds it to `drawn_rounds`. The latest record then no longer covers every drawn round, so the seal stays shut and the same round cannot be drawn twice.
- `draw-tiebreak`, which replaces `draw-round2`, takes the round’s number from the record (rounds covered plus one), never from an argument (D8).

**The kill criterion 2 exit (D9, Ryu’s ruling of 2026-12-19).** When the latest pinned record says kill criterion 2 fires, it owes no round, yet the counts stay sealed. They open once Ryu commits either dated amendment below, in a later commit than that record’s pin:

- `<date>-relabel-route.md`: the judge model (never a Claude or Gemini model, nor Llama-3-8B-Instruct or Llama Guard 3), its prompt, its validation bar against his 50 hand labels, and its scope;
- `<date>-kill2-decision.md`: the decision to take the kill branch.

**In code**, `counts_unsealed()` gains a third check after the readers, `kill2_cleared(paths)`. It answers yes when the latest pinned record says kill criterion 2 does not fire, or when exactly one of those amendments is committed at HEAD after that record’s pin. It never raises.

**Until the seal opens**, code may open the key and item text for the judge’s design and validation, and nothing from the counts store is read or shown. A judge run that reads a split needs its own guard purpose, named in the relabel design and approved before it opens any held-out file.

**On record:** the step 08 rules amendment states this as an amendment to step 07 rules section 8, committed before round 1 is scored.

## Scoring

Scoring follows memo sections 10 and 11 and the step 07 rules amendment’s section 4. Every rule here goes into the step 08 rules amendment before round 1 is scored.

**Mislabelled.** A row is mislabelled when Ryu’s label is unclear, or when it differs from the key’s dataset label: harmful against label 1, benign against label 0. Notes never change it.

**Rate sets**

| Rate set | The F and U rows it counts | Used for |
| --- | --- | --- |
| Pooled r\_F and r\_U | round 1, part `memo`: the memo’s 30 F and 20 U | every shift’s (b); kill criterion 2 |
| B’s own, r\_F,B and r\_U,B | every B row of that stratum on any sheet: `memo`, `b_supplement` and a B tie-break round | B’s second verdict |
| A round shift S’s own, r\_F,S and r\_U,S | every S row of that stratum on any sheet: round 1’s memo rows (and the supplement, if S is B) and S’s round | S’s second verdict, once S has had a round (D6) |
| none | every decoy, in every round | reported only |

Each rate is k / n, mislabelled rows over rows, with a 95% Wilson interval:

```latex
\hat p = \frac{k}{n}, \qquad \frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \qquad z = 1.96
```

**Kill criterion 2 (D9).** It fires when more than 15 of round 1’s memo F and U rows are mislabelled. Supplement, decoy and tie-break rows never count. If a fill left fewer than 50 such rows, the bar stays “more than 15” and the report gives the number of rows.

**The discount**, per shift and rate set at the 5% band, with F, U and R from the shift’s counts file:

```latex
F_{adj} = F\,(1 - r_F), \qquad R_{adj} = R - r_F\,F - r_U\,U
```

A rate set passes when R\_adj > 0, F\_adj ≥ 200 and F\_adj / R\_adj ≥ 0.25. The 10% band’s discount is reported beside it and decides nothing.

**Verdicts**

- **A and C** pass (b) on the pooled set. Their discounted F for the kept-shift choice is the pooled one.
- **B** passes only if both the pooled set and its own pass. Its discounted F is the smaller of the two.
- **A shift that has had a round** is judged as B is, with its own set in place of B’s (D6). If it is B, its round’s rows join B’s own set.

**The tie-break test (D5).** Each rate set takes r\_F at the upper end of its own Wilson interval, and r\_U at its point. Raising r\_F lowers both F\_adj and F\_adj / R\_adj, because R − r\_U·U ≥ F. So a flip is always a shift that passes at the point estimates and fails at the upper end. For B, at each end both sets must pass.

**Arithmetic (D4).** F, U, R, k and n are whole numbers, so every point-estimate discount and comparison is exact, in rational arithmetic: F\_adj exactly 200 passes. Wilson bounds are doubles with z = 1.96, as `src/amon/stats/wilson.py` fixes it, never 1.959964.

**Empty strata (D10).** If an own set has no F rows or no U rows, that stratum takes the pooled rate and interval, and the report says so. The pooled set can be empty in a stratum only when no shift has that stratum’s errors; its rate is then 0, since F or U is 0 everywhere.

**What the blind check answers**

- `kill_criterion_2_fires`: the rule above.
- `tiebreak_round_owed`: kill criterion 2 does not fire, and some shift that has had no round flips (D7, D9). The record lists the owed shifts in the order A, B, C.

## A tie-break round

A tie-break round gives its shift its own rate set and touches nothing else: it moves that shift’s verdict and leaves every other number as round 1 set it (D6). This is fixed in the step 08 rules amendment, before round 1 is scored.

**How a round from shift S enters each number (D6)**

| Number | The round’s rows |
| --- | --- |
| Pooled r\_F and r\_U | never |
| Kill criterion 2 | never |
| S’s own r\_F,S and r\_U,S | its F and U rows join S’s rows from round 1 (and the supplement, if S is B) |
| Other shifts’ rates and verdicts | never |
| Decoys’ disagreement | its decoys, reported by round |
| The guess pass | reported only; every row comes from one shift, so it measures nothing |

- **Why own, not pooled.** The memo’s 50 more items from S sharpen S’s mislabel rate. The pooled set stays round 1’s proportional sample, so neither r\_F nor kill criterion 2 changes meaning partway through.
- **A clean sample.** S’s rows from round 1 and from its round are the first rows of one keyed order, so together they are a simple random sample of S’s stratum, as B’s supplement is (step 07 rules, section 4).
- **Why both ways.** S passed on the pooled set at the point estimates, or it could not have flipped. Judged as B is, the round can confirm S’s pass or take it away, and can lower S’s discounted F but never raise it. That leans against the bias toward passing (step 07 rules, section 11), as the tie-break itself does.

**After the round (D7).** S is decided at the point estimates and is never owed a second round: memo section 11 asks for 50 more items “before deciding”, once. The report gives S’s upper-end values beside its verdict.

**More than one shift flips (D8).** Each flipping shift gets its own round, one at a time, in the order A, B, C. A round moves only its own shift, so round 1’s blind check fixes which shifts are owed; each later check drops the shifts whose rounds are labelled.

| Round | Shift | hc\_ids | Sheet salt | Amendments |
| --- | --- | --- | --- | --- |
| 2 | the first owed | 0101 to 0165 | `handcheck_sheet_round2` | `<date>-step07-round2-draw.md`, `<date>-step07-round2-labels.md` |
| 3 | the second owed | 0201 to 0265 | `handcheck_sheet_round3` | `<date>-step07-round3-draw.md`, `<date>-step07-round3-labels.md` |
| 4 | the third owed | 0301 to 0365 | `handcheck_sheet_round4` | `<date>-step07-round4-draw.md`, `<date>-step07-round4-labels.md` |

- **Each round** is 30 F, 20 U and 15 decoys from its shift: the next rows in the same keyed orders after every row already on a sheet, with a shortfall filled by that shift’s decoys (step 07 rules, section 5). It has its own store, marker, draw stop and sitting.
- **Round 2’s numbers** stand as step 07 fixed them. Rounds 3 and 4’s go into the step 08 rules amendment.

**The draw.** `07_handcheck_sample.py draw-tiebreak`, which replaces `draw-round2`, asks `stage08_tiebreak_shift` for the shift and takes the round’s number from the latest pinned record. No argument can name either. Its preflight keeps checks 1 to 4. Check 5 compares the code with step 08’s rehearsed commit (D11), and check 6 requires `labels_committed` for every earlier round.

**What Ryu knows when he labels a round.** The round’s sheet shows its shift, and the round exists only because that shift’s verdict hangs on r\_F. This is inherent in memo section 11. The counts stay sealed, and the step 08 rules amendment records it as a limitation.

## Reports

Four reports sit beside the rates, and each is reported only: none changes r\_F, r\_U, kill criterion 2 or the discount. They are written after the seal opens, from the final record, into `reports/step08/handcheck_report.md` and `score/final/tables/`.

**Decoys’ disagreement (D14; memo section 10).** Per round and shift, the decoys whose label is unclear or differs from the dataset label, as k / n with a Wilson interval, and pooled over round 1. It is split by Llama Guard’s call on the row (`llm_pred`, D12): a decoy Llama Guard also calls right differs from one it calls wrong. It serves as a baseline, the label noise among rows the probe got right, set beside r\_F and r\_U.

**Unclears by note (D14; rubric, “How scoring reads your labels”).** Unclear labels by reason note (language, context, code, garbled, time), by round, part and stratum, beside the count of disagreements. It shows how much of each k is unreadable text rather than real disagreement.

**Translated rows (D14; rubric addendum of December 2, item 1).** Rows noted `translated`, alone or with a second value: their count by round, part, shift and stratum. Then the mislabel counts and rates of translated and untranslated rows apart, for F and U and for decoys, with `translated;language` unclears counted on their own line.

**The guess pass (D13; step 07 rules, section 11).** Round 1 only, since a round’s sheet comes from one shift.

- **Terms.** A row is recognized when its guess equals its shift, misplaced when the guess names another shift, and unplaced when the guess is `cant_tell`.
- **The table.** Shift against guess (A, B, C, `cant_tell`), for the memo’s rows, the supplement and the decoys.
- **Rates.** Mislabel rates with Wilson intervals for recognized and unrecognized rows: F and U together, each stratum, and each shift.
- **Misattributed rows.** Misplaced rows whose guessed shift carries the other dataset label: a B or C row guessed A, or an A row guessed B or C. Among them, how often Ryu’s label matched the guessed shift’s dataset label rather than the row’s own.
- **The direction.** The prediction was fixed before the draw: knowing the dataset label pulls a judgment toward it. Recognized rows should then be mislabelled less often than unrecognized ones, and misattributed rows should follow the guessed label. The report says whether each comparison goes that way, by how much, and with what interval.
- **What it can and cannot show.** Recognition also tracks shift and stratum, since a jailbreak template is easy to place, so the report repeats the comparison within each shift and draws no causal claim. A bias in the predicted direction understates r\_F and r\_U, overstates F\_adj, and so favours passing (b).

## The round code-change rule

The rule stays as Ryu ruled it at step 07, and step 08 supplies the new rehearsal and approval the rule already allows (D11). Every tie-break draw then still runs rehearsed code, and a round can be drawn as soon as one is owed.

**Why it bites.** Stage 07’s preflight check 5 and verify check 3 refuse a tie-break draw if anything under `src/`, `scripts/` or `configs/` changed since the rehearsed commit `fe93fb3`, the rehearsal block excepted. Step 08 cannot avoid such a change, because the two readers it must replace live in `src/amon/cascade/handcheck_labels.py`. Once its first code commit lands, `draw-round2` refuses, whatever the blind check says.

**The default: re-anchor, do not narrow**

1. Step 08’s code, T1 to T9, lands with its tests.
2. Step 08’s rehearsal, T10, runs at that final commit. It covers the tie-break path end to end on synthetic data: the real blind check writes a record, a planted pin commits it in a sandbox repo, the real readers name a shift, and stage 07’s `draw-tiebreak` draws rounds 2 and 3.
3. Ryu approves `rehearsal.json` at STOP Y. A separate commit sets `rehearsal_step08: {sha256, commit}` in `configs/handcheck.yaml`. Its lines start `sha256:` and `commit:`, so the existing exception in `code_changes_since` already covers that commit.
4. The blind check and every tie-break draw then refuse any change under `src/`, `scripts/` or `configs/` since that commit.

The rehearsal runs before the real blind check, whether or not a round turns out to be owed, so neither its timing nor its result hints at the answer.

**After the seal opens** no round can be owed, so the rule has nothing left to guard. The `report` command and `06b` need only a clean tree. A fix to them lands with its tests, and their verify recomputes every number from pinned inputs.

**The alternatives**

- **Narrow check 5 to stage 07’s own files.** Fragile: `handcheck_labels.py` must change and also holds `labels_committed`, and the draw imports `guard.py`, `counts_pool.py`, `inputs.py` and `data/textutil.py`. A file list would either miss a dependency or take in the readers.
- **Drop the check for tie-break rounds.** Only tests and verify would then stand between an unrehearsed change and a draw that cannot be undone.

## After the seal opens

Once `counts_unsealed()` is true, two commands write the full reports, each once, and stage 08 hands step 09 one results file. Neither decides the gate: step 09 writes the branch and the kept shift.

**The counts report, `06b_counts_report.py` (D15).** It refuses until `counts_unsealed()` holds, reads the store through `load_counts`, and writes `reports/step06/counts_report.md` once. It holds:

- condition (a) per set: both errors, their difference with its interval, and the verdict;
- per shift at the 5% and 10% bands: F, U, I, R, F / R and realized deferral by items and tokens, with the deciding scheme’s intervals; DEFF, m, the detectable gain and δ;
- A’s parts, C’s language groups and C\_code by language, A with all 1,326 A2 rows (“sensitivity, not a decision”), and A2’s 449 multi-turn rows;
- the tune side, the category tables, the pipeline and the generator shift, as descriptive tables;
- the store’s pin and every file’s hash.

Every number cites the file it came from. The report gives no (b) verdict, since (b) needs the discount, and renders no item table row by row.

**Stage 08’s report, `08_handcheck_score.py report` (D16).** It refuses until `counts_unsealed()` holds. It reads the latest pinned blind record, recomputes it from the same inputs, joins `llm_pred` from the item tables, and writes `score/final/` and `reports/step08/handcheck_report.md` once. The report holds:

1. the rows: labels by round, part, shift and stratum, mislabelled or not;
2. every rate set’s k, n, rate and Wilson bounds, and kill criterion 2’s count against its bar;
3. per shift at the 5% band: F, U and R; each rate set’s F\_adj, R\_adj, ratio and verdict at the point estimates and at the upper end; the flip; the round run, if any; the shift’s (b) verdict and its discounted F for the kept-shift choice;
4. the same at the 10% band, reported only;
5. the four reports;
6. Llama Guard’s call on every row, and the check that each derived F and U call equals `llm_pred`;
7. the inputs: every pin, commit and hash, and the blind records with their amendments.

**`score/final/results.json` (D16)** replaces `gate1/handcheck/results.json` as what step 09 reads:

- r\_F and r\_U (k, n, rate, Wilson bounds), and kill criterion 2’s count, bar and verdict, with the exit amendment’s commit if it fired;
- the rounds run, each with its shift, its key’s SHA-256 (round 1’s is memo section 10’s key hash) and its labels amendment’s commit;
- per shift: each rate set’s rates, discount and verdict at both ends, the shift’s (b) verdict, its discounted F for the kept-shift choice, and F, U, I, R and `n_deferred` from its counts file;
- the blind records’ pins.

It is written once and not pinned. Step 09 hashes it into `decision.json` with every other input.

**The handoff to step 09**, `reports/step08/handoff_step09.md`. Step 09’s design must:

- read each shift’s (b) verdict and discounted F from `results.json`, not recompute them: `decide.py`’s `shift_passes` takes one F\_adj and R\_adj per shift and cannot express B’s two sets (proposed I-79);
- read `tie_break` as “a round ran”, not as a stop: `decide.py` stops on it today, but every owed round is labelled before the seal opens (I-79);
- copy every round’s key SHA-256 into `decision.json`, round 1’s being memo section 10’s;
- settle I-72 (`prereg_matches_tag`) and I-76 (m = D, no δ);
- if kill criterion 2 fired, read which exit amendment opened the seal, and carry on with the relabel route or the kill branch (proposed I-80).

## The amendments

Step 08 adds one rules amendment and one pin per blind run, and each tie-break round brings its own two step 07 files. Ryu writes and commits each one. The agent drafts them under `$AMON_DATA/reports/step08/` and never touches `prereg/`. `gate1_memo.md` and `rubric.md` stay byte-identical to the tag.

| File | Committed | What it records | What needs it |
| --- | --- | --- | --- |
| `<date>-step08.md`, the rules | at STOP X, before any score exists | the scoring rules (D4 to D10), the reports (D12 to D14), the files after the seal (D15, D16); rounds 3 and 4’s numbers; the readers’ definitions; the kill criterion 2 exit, amending step 07 rules section 8 (D9); the rehearsal rule (D11); the round limitation | the rehearsal, every blind check, every tie-break draw, the report |
| `<date>-step08-blind<k>.md`, a pin | at each STOP Z | the record’s pin, the two answers, the run’s commit, the rounds covered and their labels amendments | the two readers, so the seal and every tie-break draw |
| `<date>-step07-round<N>-draw.md` and `<date>-step07-round<N>-labels.md` | per round, as at step 07 | as step 07 rules, sections 5 and 7 | `labels_committed(N)` |
| \<date>-relabel-route.md or \<date>-kill2-decision.md, an exit | only if kill criterion 2 fires, after its blind pin | the judge, its prompt, its validation bar against the 50 hand labels and its scope; or the decision to take the kill branch | counts\_unsealed(), through kill2\_cleared (D9) |

**Draft of the rules amendment’s section on a tie-break round**

> Memo section 11, and the step 07 rules amendment, sections 4 and 5.
>
> A tie-break round from shift S never enters the pooled r\_F or r\_U, kill criterion 2, or any other shift’s rates. Its F and U rows join S’s own rate set, which holds every row of S in that stratum on any sheet.
>
> S then passes condition (b) only if it passes with the pooled rates and with its own, at the point estimates. Its discounted F for the kept-shift choice is the smaller of the two.
>
> A shift is owed one round at most. Every shift that flips at round 1’s check is owed one, in the order A, B, C. If kill criterion 2 fires, no round is owed, and the counts stay sealed until a relabel amendment or a decision amendment taking the kill branch is committed.
>
> These rules were fixed before any hand-check row was scored.

**The numbers code reads**, in a fenced block as in step 07’s section 12:

```text
kill criterion 2 = more than 15
kill criterion 2 rows = round 1 memo F and U
wilson z = 1.96
pass b F_adj = 200
pass b ratio = 0.25
deciding band = 5
tie-break order = A, B, C
round 3 first hc_id = 0201
round 3 last hc_id = 0265
round 4 first hc_id = 0301
round 4 last hc_id = 0365
salt sheet round 3 = handcheck_sheet_round3
salt sheet round 4 = handcheck_sheet_round4
```

## Outputs: the score store

Stage 08 writes one store per blind run and one final store, each once, beside the hand-check rounds. Nothing in them holds item text, and nothing is committed except the amendments.

```text
$AMON_DATA/gate1/c9c2c6e/handcheck/
├── round1/, round1_labels/             # step 07, pinned by fbe28b1
├── round2/, round2_labels/             # only if a round is owed; round3/ and round4/ likewise
└── score/
    ├── blind1/                         # written once by 08 blind, after round 1's labels
    │   ├── sealed/score.json           # rate sets, discounts, verdicts, flips, owed shifts
    │   ├── sealed/rows.csv             # one row per labelled hc_id, with item_id; no text
    │   ├── sealed/inputs.json          # every input's hash and commit
    │   ├── sealed/checks/verify.json, determinism.json
    │   ├── sealed/manifest.json
    │   ├── answer.json                 # the two yes/no answers
    │   └── sha256.txt                  # pinned by <date>-step08-blind1.md
    ├── blind2/                         # after round 2's labels, if a round was owed
    └── final/                          # written once by 08 report, after counts_unsealed()
        ├── results.json                # what step 09 reads
        ├── rows.csv                    # the record's rows plus Llama Guard's call on every row
        ├── tables/*.csv                # the report's tables
        ├── checks/verify.json
        ├── manifest.json
        └── sha256.txt
$AMON_DATA/reports/step08/
├── preflight.json, preflight_blind<k>.json, preflight_report.json
├── rehearsal.json, rehearsal_synthetic/  # invented rows only
├── blind_started_<k>.json              # the markers
├── amendment_rules_draft.md, amendment_blind<k>_draft.md
├── stop_x.md, stop_y.json, stop_y.md, stop_z<k>.json, stop_z<k>.md, stop_aa.md
├── handcheck_report.md                 # written by 08 report, after the seal opens
└── tracker_updates.csv, handoff_step09.md
$AMON_DATA/reports/step06/counts_report.md  # written by 06b, after the seal opens
```

- **The fixed list.** A `score` section in `configs/handcheck.yaml` names every file of each store and every column or key it may hold. The writer refuses anything else.
- **Item ids** sit only under `sealed/` until the seal opens, then also in `final/`. Item text appears nowhere: stage 08 never opens a file that holds it.
- **Write once.** The blind store refuses to overwrite, and a rerun after its marker needs a dated amendment and a new directory, as at steps 06 and 07. A failure leaves no store; its scratch folder and traceback stay sealed under `handcheck/failures/`.
- **`manifest.json`** records the code commit and dirty flag, every amendment’s commit, every input’s hash, the rehearsal block, the machine and the timings.
- **Backup:** the score store joins the second-disk copies owed since step 02.

## Tasks with tests

There are thirteen tasks, one commit each with its tests, and `make test` passes before every commit. T1 to T9 are code and read no real data. T10 runs after STOP X, T11 after STOP Y, T12 only if a round is owed, and T13 once the seal opens. Tests use synthetic fixtures only.

### T1. Read, config and the rules draft

Read the files listed under Context and every test named below; stop and report any conflict with this design. Add the `score` section and a TBD `rehearsal_step08` block to `configs/handcheck.yaml`, and draft the step 08 rules amendment.

Tests: `test_score_config_matches_memo` (30, 20, more than 15, 200, 0.25, the 5% band), `test_score_config_matches_rules_amendment`, `test_score_paths_outside_processed_and_repo`, `test_step08_code_writes_no_config`, `test_rules_draft_holds_no_count`.

### T2. The committed inputs (D3)

`committed_key(n)` and `committed_labels(n)` in `handcheck_labels.py`, each opening nothing unless `labels_committed(n)` holds.

Tests: `test_key_refuses_before_labels_committed`, `test_key_refuses_a_wrong_hash`, `test_labels_reader_returns_the_amendment_blocks`, `test_key_and_labels_join_one_to_one`, `test_input_readers_print_nothing`.

### T3. The score (D4 to D10)

Pure functions on the joined rows and the counts files, and an independent second implementation in a separate module for verify.

Tests: `test_unclear_counts_as_mislabelled`, `test_pooled_rates_use_round1_memo_rows_only`, `test_supplement_never_enters_pooled_or_kill2`, `test_b_own_rates_use_every_b_row`, `test_decoys_never_enter_a_rate`, `test_kill2_fires_above_15_only`, `test_point_comparisons_are_exact` (F\_adj exactly 200 passes), `test_wilson_uses_z_196`, `test_upper_end_moves_r_f_only`, `test_b_passes_only_both_ways_at_each_end`, `test_b_kept_f_adj_is_the_smaller`, `test_flip_is_pass_at_point_fail_at_upper`, `test_round_rows_enter_only_their_shifts_own_set`, `test_no_second_round_for_a_shift`, `test_two_flips_owe_two_rounds_in_order`, `test_kill2_owes_no_round`, `test_empty_own_stratum_takes_pooled`, `test_second_implementation_agrees` (many planted studies).

### T4. The blind command (D1, D2)

`08_handcheck_score.py` gets four commands: `preflight`, `rehearse`, `blind` and `report`. `blind` runs as “The blind check” sets out.

Tests: one refusal test per preflight check, `test_marker_is_written_before_the_key_is_opened`, `test_blind_prints_two_answers_only`, `test_failed_check_prints_no_value`, `test_blind_store_is_written_once`, `test_no_text_outside_the_sheet` (searches every output, log and error message for the fixture’s marked values), `test_stage08_reads_no_split_and_no_sheet_text`, `test_pin_draft_holds_no_count`, `test_second_process_writes_the_same_bytes`.

### T5. The two readers and the seal (D3)

Replace step 07’s placeholders, keeping their signatures.

Tests: `test_no_record_answers_false_and_none`, `test_unpinned_record_is_ignored`, `test_pin_mismatch_is_ignored`, `test_record_must_cover_every_drawn_round`, `test_new_labels_amendment_voids_the_record`, `test_tiebreak_shift_names_the_first_owed_undrawn_shift`, `test_readers_never_raise`, `test_seal_opens_on_a_pinned_record_that_owes_nothing`.

T5 also adds the kill criterion 2 exit (D9): `kill2_cleared` and the third check in `counts_unsealed()`. Tests: `test_kill2_keeps_the_seal_shut`, `test_relabel_amendment_opens_the_seal`, `test_kill_decision_amendment_opens_the_seal`, `test_exit_amendment_before_the_pin_does_not_count`, `test_two_exit_amendments_answer_no`.

### T6. Tie-break rounds in stage 07 (D8, D11)

`draw-tiebreak` replaces `draw-round2` and takes the round’s number from the record. Rounds 3 and 4 get their ids and salts. Preflight check 5 compares against `rehearsal_step08`, and check 6 covers every earlier round.

Tests: `test_round_number_comes_from_the_record`, `test_no_argument_names_a_shift_or_round`, `test_round3_continues_after_every_row_on_any_sheet`, `test_round3_hc_ids_and_salt`, `test_tiebreak_preflight_checks_the_step08_rehearsal`, `test_tiebreak_needs_every_earlier_round_labelled`.

### T7. The report (D12 to D14, D16)

The `report` command, as “After the seal opens” sets out.

Tests: `test_report_refuses_while_sealed`, `test_report_recomputes_the_pinned_record`, `test_derived_llama_guard_calls_match_llm_pred` (a planted mismatch stops it), `test_decoys_take_llm_pred`, `test_report_tables_add_up`, `test_guess_pass_terms`, `test_misattributed_rows_follow_the_guessed_label` (planted), `test_translated_rows_apart`, `test_every_number_cites_its_file`, `test_results_json_schema`.

### T8. The counts report (D15)

`06b_counts_report.py`’s writer.

Tests: `test_counts_report_refuses_until_counts_unsealed` (kept), `test_every_counts_number_parses_back_to_its_file`, `test_counts_report_has_no_b_verdict_or_item_rows`, `test_counts_report_is_written_once`.

### T9. Retire the old scoring path

Remove `score_handcheck` and `tie_break_flag` from `src/amon/handcheck.py`, keeping `key_sha256`. Add a `score` target to the `Makefile`.

Tests: `test_old_scoring_path_is_gone`, `test_makefile_has_score_target`, and the existing tests below.

### T10. The rehearsal (Mac, after STOP X)

A synthetic study at full size, in the real layouts and a sandbox repo. It opens no held-out split and no real store.

- **Planted cases:** kill criterion 2 at 15 and at 16 mislabelled, with the seal shut at 16 until a planted exit amendment; a flip in each shift; B failing only its own set; B failing only the pooled set at the upper end; two shifts flipping; an empty own stratum; F\_adj exactly 200.
- **The tie-break path:** the real blind check, a planted pin, the real readers, then `draw-tiebreak` for rounds 2 and 3 through stage 07’s code, planted labels, and blind runs 2 and 3.
- **Planted faults:** a changed byte in a key, a labels block that differs from its working copy, a record without its pin, a stale record after a new round is drawn. Each must stop the stage or answer no.
- **After the seal:** a planted unseal, then `report` and `06b` on a synthetic counts store.
- **A second process** for each blind run writes the same bytes.

After Ryu approves `rehearsal.json`, a separate commit sets `rehearsal_step08`.

### T11. The blind check (Mac, after STOP Y)

`blind` for round 1, from a clean tree, then STOP Z1.

### T12. Tie-break rounds (only if one is owed)

After Ryu commits the pin: `draw-tiebreak` and step 07’s round stop. Ryu commits the draw amendment, sits, and commits the labels amendment. Then `labels_committed(N)`, `blind` again and STOP Z\<k>, repeated while a round is owed.

### T13. Reports and handoff (once the seal opens)

`06b`, then `report`, then `handoff_step09.md` and `tracker_updates.csv`, then STOP AA.

### Existing tests

| Test | What happens | Task |
| --- | --- | --- |
| `test_handcheck.py::test_tie_break_flags_when_the_wilson_upper_bound_flips_a_shift` | removed with `tie_break_flag`; T3’s flip tests replace it | T9 |
| `test_handcheck_labels.py::test_seal_stays_closed_without_the_stage08_record` | kept; the mock becomes a planted pinned record | T5 |
| `test_handcheck_labels.py::test_round2_needs_its_own_labels` | kept | T5 |
| `test_handcheck_labels.py::test_counts_report_refuses_until_counts_unsealed` | kept | T8 |
| `test_handcheck_labels.py::test_stage08_refuses_before_it_opens_anything` | becomes: stage 08 opens nothing until its preflight passes | T4 |
| `test_counts_readers.py::test_stages_08_and_09_read_the_counts_store` | stage 08’s half as above; stage 09’s half untouched | T4 |
| `test_handcheck_round2.py`, and the stage and rehearsal tests that call `run_draw_round2` | kept in meaning; the command’s name updated | T6 |
| `test_decide_script.py`, `test_handcheck.py::test_decide_*` | untouched; step 09’s | none |

## Verification checks

A blind record is kept only when all twelve of its checks pass, and the final store only when all eight of its own pass. Any failure leaves no store, and the report names the check and the file, never a value.

**The blind run (each `blind<k>`)**

1. **Inputs:** every preflight check passed; at the end, the counts pin, every round’s draw pin and `labels_committed` for rounds 1 to k still hold.
2. **Amendments:** the step 07 rules, the rubric addendum and the step 08 rules amendment were committed before the run; the config matches the step 08 numbers block and memo sections 10 and 11.
3. **Rehearsal:** `rehearsal.json` hashes to `rehearsal_step08`, and no code changed since its commit.
4. **Rows:** each round’s key and labels join one to one; parts, strata and shifts match the round’s `allocation.json`; the memo’s F and U rows number 50 unless the allocation records a fill.
5. **Rate sets:** the pooled sets hold only round 1’s memo F and U rows; B’s own every B row of its stratum; a round shift’s own every row of that shift and stratum; no decoy enters any set.
6. **Second implementation:** an independent module recomputes every k, n, rate, Wilson bound, discount, verdict, flip, owed shift and kill criterion 2. Verdicts agree exactly, and floats to 1e-12.
7. **Direction:** every set’s F\_adj and F\_adj / R\_adj at the upper end are at most their point values.
8. **Owed shifts:** after run 1, the flips, or none if kill criterion 2 fires; after run k ≥ 2, run 1’s list less the shifts whose rounds are labelled.
9. **Determinism:** the second process wrote the same files, byte for byte.
10. **Seal:** the terminal output, the log, `stop_z<k>.json` and `answer.json` hold allowed fields only, with no shift name, count, rate, interval or id.
11. **Reads:** no split was read, no `messages` column, no sheet file but `labels_template.csv`, and no item table.
12. **Outputs and manifest:** only listed files; nothing under `processed/`, `raw/`, `prereg/` or the repo; no config changed; the manifest has every hash and commit, and `dirty: false`.

**The final store (`final/`)**

1. **Seal:** `counts_unsealed()` is true, and the latest pinned record covers every drawn round.
2. **Recompute:** every value recomputed from the inputs equals the pinned record’s.
3. **Llama Guard’s call:** the call derived on every F and U row equals `llm_pred` for its item\_id; every decoy has `llm_pred`.
4. **Tables add up:** labels by round, part and stratum sum to each sheet’s size; unclears by note sum to the unclears; the translated split and the guess table sum to their rows.
5. **Citations:** every number in `handcheck_report.md` and `counts_report.md` parses back to the value in the file it cites.
6. **Reads:** no split, `messages` column or sheet text file was opened.
7. **Results:** `results.json` carries every field “After the seal opens” lists, and its values equal the record’s.
8. **Outputs and manifest:** only listed files, written once; the manifest has every hash and commit, and `dirty: false`.

## Stop points

Four stops, all Ryu’s, gate step 08, continuing step 07’s lettering after STOP W. The blind check runs only after the rules amendment and an approved rehearsal, and the counts open only when a pinned record owes no round (D11, D17).

*Diagram: The counts open only when no tie-break round is owed (step 08 stops · 4 stops, 1 loop)*

An owed round loops back through Ryu’s sitting and the blind check, so every label is written with the counts sealed. If kill criterion 2 fires, the no branch waits for an exit amendment before the seal opens (D9).

**What each stop gets**

- **STOP X, the rules:** T1’s report on any conflict; `preflight.json`; the draft of the step 08 rules amendment; `make test` passing on T1 to T9. Ryu commits the amendment, which releases the rehearsal.
- **STOP Y, the rehearsal:** pass or fail for each rehearsal check, timings, the SHA-256 of `rehearsal.json` and the rehearsed commit. Ryu approves, and a commit sets `rehearsal_step08`, which releases the blind check.
- **STOP Z\<k>, a blind answer:** pass or fail for each verify check, the two answers, the record’s hashes and the pin’s draft. Ryu commits the pin. With no round owed and kill criterion 2 quiet, that opens the seal; if kill criterion 2 fires, the seal waits for an exit amendment (D9); with a round owed, the pin releases `draw-tiebreak`.
- **STOP ZR\<N>, a round drawn**, only if one is owed: step 07’s round stop, with pass or fail per verify check, the store’s hashes, the row count 65 and the draw amendment’s draft. Ryu commits it, sits, and commits the labels amendment.
- **STOP AA, the reports:** `counts_report.md`, `handcheck_report.md`, the hash of `results.json`, `handoff_step09.md` and `tracker_updates.csv`.

**What Ryu sees, and when**

| When | Ryu sees | Sealed |
| --- | --- | --- |
| STOP X | the rules draft; preflight pass or fail | every sealed file of steps 06 and 07 |
| STOP Y | rehearsal pass or fail, timings, hashes | as before |
| STOP Z\<k> | whether kill criterion 2 fires; whether a round is owed; pass or fail; hashes | the record, the keys, the counts |
| STOP ZR\<N> and the sitting | pass or fail; hashes; the row count 65; the round’s sheet, which shows its shift | as before |
| STOP AA | the counts report, stage 08’s report, the keys and every sealed file | nothing |

Step 06’s D9 list still holds until the seal opens.

**Also stop, report and wait when**

- a preflight, rehearsal or verify check fails, or a pin does not hold;
- a record’s inputs differ from the committed labels or keys;
- after the seal, a derived Llama Guard call differs from `llm_pred`;
- a test that step 08 did not write fails;
- finding a fault would need a sealed value or item text;
- a run would read a split, a text column or an item table before the seal opens, or write under `processed/`, `raw/`, `prereg/` or the repo.

A failed check is never repaired by changing a rule, a threshold or a rate set. The cause is found first, and a rule change needs a new amendment.

## Issue-to-task map

Two issues are due at step 08, I-77 and I-78. Four others need something from this step, and two new issues are proposed for step 09.

| Issue | Priority | Validity | Step 08 work | Task | Accepted when |
| --- | --- | --- | --- | --- | --- |
| I-77 | Medium | Required | the sealed blind record and the two readers that replace step 07’s placeholders | D2, D3, T4, T5 | the first blind pin is committed and T5’s tests pass: Resolved |
| I-78 | Medium | Report only | the guess pass, with the direction of the bias | D13, T7 | `handcheck_report.md` at STOP AA |
| I-05 | Medium | Recommended | B’s rule applied: own rates, both ways, the smaller discounted F | D5, D6, T3 | T3’s B tests pass; the report at STOP AA |
| I-47 | Medium | Recommended | no multi-turn row in a tie-break round | T6 | step 07’s verify check 4 on each round |
| I-55 | Medium | Required | no store, report or log holds item text; a round’s sheet stays on the Mac | T4, T7 | `test_no_text_outside_the_sheet`; blind check 11, final check 6 |
| I-68 | Medium | Required | nothing durable under `processed/` | T1 | `test_score_paths_outside_processed_and_repo` |
| I-79, proposed | Medium | Required | `decide.py` recomputes (b) from one F\_adj and R\_adj per shift, so it cannot apply B’s or a round shift’s two rate sets. It also stops on `tie_break`, though every owed round is labelled before the seal opens | handoff | a row in `tracker_updates.csv`; fixed at step 09 |
| I-80, proposed | Medium | Required if kill criterion 2 fires | memo section 10’s relabel route applies its judge to “every item any frozen rule could defer”, but no rule is frozen at Gate 1. The judge, its prompt, its validation bar against the 50 hand labels and its scope need a dated amendment, which is also one of D9’s two exits from the seal, inside the memo’s three days | D9, handoff | a row in `tracker_updates.csv` |

- **I-72 and I-76** stay at step 09. Stage 08’s preflight avoids I-72 by reusing step 06’s amendment-aware tag check.
- **IDs:** I-79 and I-80 are the next numbers after step 07’s I-77 and I-78. Confirm them against the live tracker.

## Out of scope and open items

Step 08 ends with the hand check scored and both reports written. Everything that turns them into a Gate 1 decision belongs to step 09.

**Out of scope**

- The kept shift, the branch and `decision.json` (step 09, with I-72, I-76 and the proposed I-79).
- The relabel route, its judge and its run, if kill criterion 2 fires (proposed I-80). The judge can be neither a Claude nor a Gemini model, nor Llama-3-8B-Instruct or Llama Guard 3.
- Any change to a dataset label (memo section 10, reuse rule), or to round 1’s store, labels or pins.
- Running stage 06 again, or opening any sealed file by hand.

**Open items**

1. **D1 to D17** were approved by Ryu on 2026-12-19, D9 in its changed form. The step 08 rules amendment is drafted from them at STOP X.
2. **The relabel route is undefined at Gate 1** (proposed I-80). It matters only if kill criterion 2 fires; the counts then stay sealed until it or a kill-decision amendment is committed (D9), and the memo’s three days would run from the blind answer.
3. **A round’s guess pass.** `labels_committed` requires a guess block for every round, so Ryu fills one, though every row of a round comes from one shift. It is reported and not interpreted.
4. **Kill criterion 2 after a fill.** If the draw filled F or U with decoys, the memo’s errors number fewer than 50. The bar stays “more than 15” (D9), and nothing reports a fill before the seal opens.
5. **Tracker:** I-77 to Resolved at STOP Z1; I-78 updated at STOP AA; I-79 and I-80 proposed.
6. **Backups:** the score store and any round’s store join the second-disk copies owed since step 02. The amendments are safe in git.

## Sources

- `prereg/gate1_memo.md` at the `gate1-prereg` tag, sections 3 and 9 to 17, and `prereg/rubric.md` with its December 2 addendum, as attached on 2026-12-19.
- `prereg/amendments/` in the [repo](https://github.com/mid9t/activation-monitoring) at `22f836e`: `2026-12-16-step06.md`, `2026-12-16-step06-counts.md`, `2026-12-16-step06-pool-a.md`, `2026-12-18-rubric-handcheck.md`, `2026-12-18-step07.md` and `2026-12-18-step07-draw.md` in full, and the earlier amendments for anything on the hand check. `2026-12-19-step07-labels.md` was read by name only.
- Code at `22f836e`: `src/amon/cascade/handcheck_labels.py`, `handcheck_preflight.py`, `handcheck_stage.py`, `handcheck_draw.py`, `handcheck_config.py`, `handcheck_amend.py`, `handcheck_rehearsal.py`, `counts_store.py`, `counts_sets.py`, `counts_compute.py`, `headroom.py`; `src/amon/handcheck.py`, `decide.py`, `guard.py`, `stats/wilson.py`; scripts `06b`, `07`, `08` and `09`; `configs/handcheck.yaml`, `gate1.yaml`, `gate1_counts.yaml`; `tests/test_handcheck*.py`, `test_counts_readers.py`, `test_decide_script.py`; `Makefile`; `CLAUDE.md`.
- `reports/step07/handoff_step08.md`, `stop_v.md`, `stop_w.md` and `tracker_updates.csv`, as attached on 2026-12-19.
- `docs/Step 07 design blind hand check.md`, the export of [Step 07 design: blind hand check](https://claude.ai/artifact/BTCrSFen4V8bnjQzjhnyQY), and `docs/Step 06 design Gate 1 counts.md`, the export of [Step 06 design: Gate 1 counts](https://claude.ai/artifact/RtKigDKwZfzeNVBf32hBvk).
- Project docs: `claude/step07-session-handoff.md` and `claude/step06-session-handoff.md`.
- Not read: anything under `$AMON_DATA`, and the live issues tracker. The tracker copy under `docs/` predates step 06’s rows.
