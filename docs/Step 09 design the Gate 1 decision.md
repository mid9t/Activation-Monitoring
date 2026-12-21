# Step 09 design: the Gate 1 decision

Dec 20, 2026 · @Ryu Kakuta

## Summary

Stage 09 applies the memo’s rules to frozen inputs and writes the Gate 1 decision once. It runs on the Mac’s CPU, opens no held-out split and spends $0 of Modal credit, so the project stays at $12.06 of the $400 cap.

- **Outcome:** a decision store at `gate1/c9c2c6e/decision/`, holding `decision.json` as memo section 12 lists it. A dated amendment pins it before any Gate 2 signal is fit or scored (D11).
- **What the rules give:** on the recorded numbers the branch is `pass` and the kept shift is A, with a discounted F of 11,480.9. Stage 09 still has to write it.
- **The limit on A (D7):** on A, a rule that defers as many items as the band can beat it by at most 78 items, and the detectable gain is 685.5. The memo’s support test misses this because it does not cap the swap at the budget. The branch and the kept shift stand. What the final test can show on A is for step 10 to settle before the Freeze (proposed I-81).
- **I-79 (D1 to D3):** each shift’s (b) verdict and discounted F come from `handcheck/score/final/results.json`, compared on the exact fractions and never recomputed. A tie-break round that ran is recorded and never stops the stage. The dead path goes.
- **I-72 (D4):** the tag check becomes step 06’s `check_prereg_and_amendments`, and `prereg_matches_tag` is removed.
- **I-76 (D5, D6):** m, the detectable gain and δ are copied from the counts store.
- **I-70 and I-80 (D13):** close I-70. The repo’s tracker export already shows I-80 as closed, so it stays closed.
- **Written after the seal opened:** every choice below was made with the counts in view. The step 09 rules amendment says so, and shows that no choice moves the branch, the kept shift, its discounted F or δ (D10).
- **Order:** rules amendment, synthetic rehearsal, the decision, the pin. Three stops, BB to DD (D15).
- **Out of scope:** Gate 2, the Freeze and the final test (step 10).

## Decisions for Ryu

There are fifteen decisions. Ryu approved all of them at their defaults on 2026-12-21. Where this doc cites an earlier step’s decision, it names the step (“step 08’s D16”).

| ID | Decision | Default | Alternative | Basis | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | Where (b) comes from (I-79) | `shifts.<S>.verdict_b` and `shifts.<S>.kept_F_adj` in `score/final/results.json`, compared on `exact`. Stage 09 never applies a rate to F or R | Recompute the discount from the counts and the rates | step 08 rules §5, §12; handoff §2 | Approved |
| D2 | What ties the unpinned `results.json` to git | `configs/gate1_decision.yaml` names its SHA-256 before the run, and its rates, verdicts and discounted F must equal the pinned blind record’s | A pin amendment for `results.json` alone | step 08’s D16; memo §12 | Approved |
| D3 | A tie-break round (I-79) | `tie_break.ran` is true when `rounds` holds a round ≥ 2. It is never a branch. A record that still owes a round makes the stage refuse | Keep the `tie_break` branch | step 08 rules §8, §9; handoff §3 | Approved |
| D4 | The tag check (I-72) | `check_prereg_and_amendments(repo, "run")`. `prereg_matches_tag` and `PreregError` are removed, so one tag check is left | Fix `prereg_matches_tag` in place | handoff §5 | Approved |
| D5 | m, the gain and δ (I-76) | Copied from `gain_detail` in each `counts_<S>.json`. δ is the kept shift’s | Recompute in `decide.py` | step 06 rules §4; memo §12 | Approved |
| D6 | Which F the support test uses | Discounted F against the gain, as step 06’s design says, with raw F beside it, as memo §14 words it. Both give the same answer on every shift | Raw F only | memo §14; step 06 design | Approved |
| D7 | The ceiling at the band’s own deferral | Recorded in `decision.json` under `reported_only`, labelled as defined after the counts were seen. It changes no field that decides. Proposed I-81 sends it to step 10 | Leave it out of `decision.json` and file I-81 only | memo §14, §15; step 06 rules §4 | Approved |
| D8 | The interval for (b) | Three stored ones: the bootstrap intervals of F and F / R, the Wilson intervals of r\_F and r\_U, and the discount at r\_F’s upper end. No new interval is computed | Propagate both sources into one interval for F\_adj | memo §12, §13 | Approved |
| D9 | Where the decision lives | `gate1/c9c2c6e/decision/decision.json`, beside the other stores of this build. The rules amendment records it as the memo’s `gate1/decision.json` | The memo’s flat path | step 06 rules §8 | Approved |
| D10 | A rules amendment before the run | Yes, short: `<date>-step09.md`. It says it was written with the counts in view, and that its readings leave the branch, the kept shift, its F\_adj and δ unchanged | No rules amendment; state the readings in the pin | CLAUDE.md; steps 06 to 08 | Approved |
| D11 | Pinning `decision.json` | `<date>-step09-decision.md` pins the store’s hash list. It is committed before script 10 fits or scores any signal | Unpinned, as `results.json` is | memo §15 (hashing) | Approved |
| D12 | Step 10’s lock | `load_decision` returns the decision only when the pin holds. Script 10’s one read of `decision.json` goes through it; nothing else in script 10 changes | Leave script 10 to step 10’s design | step 06’s D19 | Approved |
| D13 | I-70 and I-80 | Close I-70 as “no fix needed”, and drop the code in script 09 that writes the failed swap prompt. I-80 stays closed | Keep I-70 open for a later swap | memo §12; step 06 counts §3; blind1 §2 | Approved |
| D14 | Markers and seals | No marker and no sealed output. The seal is open, nothing is drawn at random, and the store is written once | A marker, as at steps 06 to 08 | step 08 rules §12 | Approved |
| D15 | Stops | Three: BB for the rules, CC for the rehearsal, DD for the decision | Two, with BB and CC merged | step 08’s D17 | Approved |

## Cost and time estimates

Step 09 spends $0 of Modal credit. Every run reads a few small JSON files and hashes the counts store.

| Work | Size | Estimate |
| --- | --- | --- |
| Code, T1 to T7 | seven tasks, smaller than step 08’s | two to three hours of agent time. Step 08’s ten code commits span 3 h 24 min (`dcbb29d` to `08724b8`) |
| Rehearsal | synthetic stores and a sandbox repo | a few minutes; the rehearsal measures it |
| The decision, with its second process and verify | six counts files, `results.json`, the blind record | under a minute, most of it hashing the counts store |

- **Spend:** the project stays at $12.06 of $400 (step 02 $5.04, step 03 $7.02). The Steps and budget sheet needs no new line.
- **Disk:** under 1 MB.

## Context

Step 08 is merged into main at `818569a`, with a test fix at `ebf5226`. The latest commit read here is `6149f37`, which changes only a tracker export. The blind pin `eb8b63b` says kill criterion 2 does not fire and no round is owed, so `counts_unsealed()` is true.

- **The memo governs.**
  - Section 3: the kept shift is the one with the largest discounted F among shifts that pass (b), ties A then C then B.
  - Section 12: the order is (a), then the labels, then (b), then pass. It lists what `decision.json` records.
  - Section 14: a swap rule counts as active only if it changes at least 10% of the deferred set, and a shift that cannot reach the detectable gain cannot support a positive result.
  - Section 15: δ is the kept shift’s detectable gain in weighted-error units, and each decision is written and hashed before the data that tests it is opened.
- **The step 06 rules amendment**, section 4, fixes m = D + min(F, D), one DEFF per shift, the gain and δ.
- **The step 08 rules amendment**, sections 5, 7 and 9, fixes B’s two rate sets, what a tie-break round does, and when the counts open.

**What the current code does, and what changes**

| Topic | Today, at `6149f37` | This design |
| --- | --- | --- |
| (a) | `condition_a_pass` compares the stored doubles | reads `verdict.pass`, which stage 06 decided in whole numbers |
| (b) | `kept_shift` recomputes it from one F\_adj and R\_adj per shift, in doubles | reads `verdict_b` and `kept_F_adj.exact` (D1) |
| Hand-check results | `gate1/handcheck/results.json` and its `discount` key; neither exists | `gate1/c9c2c6e/handcheck/score/final/results.json` |
| Tie-break | `tie_break` true stops the stage with no kept shift | recorded; only an owed round refuses (D3) |
| Gain and δ | m = D, and no δ | `gain_detail`, copied (D5) |
| Tag check | `prereg_matches_tag` diffs all of `prereg/`, so it refuses at HEAD, where 16 amendments follow the tag | step 06’s check (D4) |
| Input manifests | checked only if someone passes `--manifest` | the three stores’ manifests are always checked |
| After a failed (a) | writes a swap prompt that failed step 03’s format gates (I-70) | writes the branch and nothing else (D13) |
| Output | `gate1/decision.json`, overwritten by a rerun and unpinned | a store written once and pinned (D9, D11) |
| Script 10 | reads `decision.json` with no pin | reads it through `load_decision` (D12) |

## Inputs and reads

Stage 09 opens no held-out split, item table or text, so it needs no guard purpose and `guard.py` does not change. Every input is tied to a commit.

| Input | Read through | Tied to git by | Use |
| --- | --- | --- | --- |
| `counts/condition_a.json` | `load_counts` | the counts pin `4998df7b…0d31f1c`, commit `cbc5383` | (a): values, intervals, verdict |
| `counts/counts_A.json`, `counts_B.json`, `counts_C.json` | `load_counts` | the same pin | F, U, I, R, D, intervals, deferral, m, DEFF, gain, δ |
| `counts/categories.json` | `load_counts` | the same pin | `llm_miss_share_low_recall_strata`, descriptive |
| `counts/manifest.json` | `load_counts` | the same pin | upstream hashes; the dirty flag |
| `handcheck/score/final/results.json` | `load_results`, new | its SHA-256 `4ef76d7d…561aff` in `configs/gate1_decision.yaml`, and equality with the blind record (D2) | (b), rates, kill criterion 2, rounds |
| `handcheck/score/final/sha256.txt`, `checks/verify.json`, `manifest.json` | `load_results` | the list’s SHA-256 `03928545…c76eb` in the same config | the store is whole, verified and from a clean tree |
| `handcheck/score/blind1/` | `latest_pinned` | the blind pin `b546c2a0…7cb`, commit `eb8b63b` | the check on `results.json` |
| `handcheck/round1/sealed/key.csv` | hashed only | the draw amendment, commit `fbe28b1` | memo section 10’s key hash |
| `configs/gate1.yaml`, `handcheck.yaml`, `gate1_decision.yaml` | `load_config` | HEAD | bars, materiality, paths, expected hashes |
| `prereg/` and the tag | git | the tag object and HEAD | the tag’s hashes; every amendment’s path, commit and SHA-256 |

- **`load_results`** refuses unless the store’s `sha256.txt` hashes to the config, every file matches the list, all eight verify checks passed and the manifest says `dirty: false`. It then compares the rate sets, kill criterion 2, `verdict_b`, `kept_F_adj`, `flip` and `round` with the pinned record, reusing step 08’s `results_problems`.
- **Never read:** any split, `items/*.parquet` (`load_counts` hashes them and parses nothing), sheet text, the label blocks beyond what `counts_unsealed()` checks, `handcheck/failures/`, and step 06’s rehearsal folders. Step 08’s `ReadAudit` checks this at the run.

## The decision rule

Three checks run in memo section 12’s order, and the first that fails names the branch. Nothing in the order depends on a value computed at step 09.

*Diagram: On the recorded numbers the checks lead to pass, with A kept (decision order · memo section 12 · 3 checks, 4 branches)*

1\. Does (a) pass? · Llama Guard lower on at least 2 of 4 sets · Recorded: 2 of 4, on A and B\
2\. Do the labels hold? · At most 15 of the 50 errors mislabelled · Recorded: 4 of 50\
3\. Does any shift pass (b)? · verdict\_b, as step 08 stored it · Recorded: A and B pass, C fails\
pass · Keep the largest discounted F · Recorded: A, 11,480.9 against B, 6,199.2\
fail\_a · Swap the second stage once\
kill\_label\_noise · Relabel within three days, or stop\
fail\_b · Null branch: report the headroom\
Gate 2 on the tune pool · Locked until the pin is committed\
no\
no\
no\
yes\
yes\
yes

- **Before any check,** the stage refuses if an input does not hold or if the latest pinned record owes a round. A refusal writes no decision.
- **Kept shift (memo section 3).** Among shifts whose `verdict_b` is true, take the largest `kept_F_adj.exact`, compared as fractions. An exact tie goes to A, then C, then B. The tie-break order for label rounds is A, B, C; the two orders are separate settings.
- **Any branch but `pass`** has no kept shift, no F\_adj and no δ. The per-shift numbers are still written.
- **If kill criterion 2 had fired,** the kill-decision amendment would give `kill_label_noise`, and the relabel amendment would make the stage refuse, because the route has no design. Tests cover both; neither can happen now.

**The recorded numbers.** The counts and DEFF come from `counts_report.md` at the 5% band. The discounted F comes from `handcheck_report.md`, with its exact fraction worked out here from k, n and F. Stage 09 reads the stored fraction.

| Shift | (b) | Discounted F | F | D | DEFF | Detectable gain (items) | δ (weighted error) | Discounted F ≥ gain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | pass | 11,480.93 (172214/15) | 12,301 | 516 | 58.08 | 685.5 | 0.1642 | yes |
| B | pass | 6,199.2 (30996/5), the pooled set; its own set gives 6,376.3 | 6,642 | 976 | 1 | 123.7 | 0.0122 | yes |
| C | fail | 5.6 (28/5) | 6 | 7 | 1 | 10.1 | 0.0252 | no |

Raw F gives the same three answers in the last column (D6).

## What the support test misses on A (D7)

A passes the memo’s support test, yet no rule can reach A’s detectable gain at the band’s own deferral. The test asks whether “every F item” could be swapped in, but a rule that defers D items can swap in at most D.

- **On A,** the probe is wrong on all 516 deferred items, and Llama Guard fixes 438 of them. Any rule that defers 516 items fixes at most 516, so its best net gain over the band is 78 items. The gain needed is 685.5.
- **More deferral does not rescue it.** At 1.5 times the band’s deferral, where memo section 13 starts calling a rule budget-confounded, the best net gain is 336. Reaching 685.5 takes 1,124 deferred items, 2.18 times the band’s.
- **δ is wide for the same reason.** The best net gain of 78 items is 0.0187 in weighted error, against δ = 0.1642. A Null on A would then say little about the signal.
- **B has the room.** Its best net gain is 983 items against a gain of 123.7.

| Shift | Best net gain at the band’s deferral | Best net gain at 1.5 times | Detectable gain |
| --- | --- | --- | --- |
| A | 78 | 336 | 685.5 |
| B | 983 | 1,471 | 123.7 |
| C | 7 | 7 | 10.1 |

With d items deferred by the rule, D by the band, and I the band’s in-band errors, the best net gain is:

```latex
\begin{aligned}
\text{A (probe wrong on every in-band item):}\quad & \min(d,\; F + D - I) - (D - I)\\
\text{B and C (probe right on every in-band item):}\quad & \min(d,\; F) + I
\end{aligned}
```

The counts store says which case holds: `probe_errors_inside_band` is 516 of 516 on A, and 0 on B and C.

- **What this does not say.** The ceiling assumes that items a rule does not defer keep the probe’s call. The gain uses the DEFF of F / N, while the final test uses its own bootstrap interval. A Positive on A is not ruled out; the study’s own power formula says not to expect one.
- **What stays fixed.** The kept-shift rule was tagged before any count existed. Changing it now, with the counts in view, would undo the point of the tag. A stays kept.
- **What is proposed.** Stage 09 records the ceiling as report-only. I-81 asks step 10’s design to settle, by dated amendment before `prereg/freeze.json`, how a result on A is read and what B’s result may support.

## decision.json

`decision.json` holds every item memo section 12 lists, each copied from a named file and key. Stage 09 computes only the branch, the kept shift, the support answers and the report-only ceiling.

| Block | Holds | Source | Memo |
| --- | --- | --- | --- |
| `branch`, `order` | the branch; each check in order with its answer | computed from the blocks below | §12 |
| `kept_shift`, `kept_F_adj` | A, B, C or null; its discounted F as `{exact, value}` | `results.json`: `shifts.<S>.kept_F_adj` | §3, §12 |
| `condition_a` | per set: both errors, their difference, the deciding scheme’s three intervals, the whole numbers, `llm_lower`; then `wins`, `n_wins`, `min_wins`, `pass` | `condition_a.json`: `sets`, `verdict` | §9, §12 |
| `condition_b` | the band and the two bars; `pass` and `passing_shifts`; per shift: `verdict_b`, `kept_F_adj`, each rate set’s discount at the point and at the upper end, F, U, I, R, D and N | `results.json`: `shifts`, `bands`; `gate1.yaml`: `pass_b` | §11, §12 |
| `condition_b.shifts.<S>.interval` | F’s and F / R’s intervals under the deciding scheme (D8) | `counts_<S>.json`: `count_intervals`, `intervals` | §12, §13 |
| `condition_b.shifts.<S>.deferral` | the band’s realized deferral by items and tokens, with intervals | `counts_<S>.json`: `budgets.5`, `intervals` | §13 |
| `labels` | r\_F and r\_U with k, n, rate and Wilson bounds; every rate set; kill criterion 2 | `results.json`: `rates`, `rate_sets`, `kill_criterion_2` | §10, §12 |
| `tie_break` | `ran`; the rounds with shift, key hash and labels commit; each shift’s `flip` | `results.json`: `rounds`, `shifts.<S>.flip` | §11, §12 |
| `section14` | the materiality cutoff 0.10; per shift: D, F, N, m, DEFF, weight, gain, δ and `can_support_positive` (D6) | `gate1.yaml`; `counts_<S>.json`: `gain_detail`, `deff_detail` | §14 |
| `delta` | the kept shift’s δ, its shift and its unit | `counts_<kept>.json`: `delta` | §15 |
| `handcheck_key` | round 1’s `key.csv` SHA-256, `29ceacb6…6db6143` | `results.json`: `rounds[0].key_sha256` | §10, §17 |
| `reported_only` | the ceiling (D7); `llm_miss_share_low_recall_strata` | computed from `counts_<S>.json`; `categories.json` | §7, §14 |
| `inputs` | every file opened, with its SHA-256 and its pin; the upstream hashes in the counts store’s manifest | the files; `counts/manifest.json`: `inputs` | §12 |
| `prereg` | the tag object `9bba1890…c7664` and its commit `f0002124…d07a39`; every file under `prereg/amendments/` with its commit and SHA-256 | git | §12 |

- **Exact values.** A fraction is copied whole, as `{"exact": "p/q", "value": double}`, and compared on `exact`. A double is copied bit for bit.
- **A closed schema.** `configs/gate1_decision.yaml` lists every key. The writer refuses a missing key or an extra one.
- **Same inputs, same bytes.** The file holds no time, machine or commit of the run; those go in `manifest.json`. A second process must write the same bytes.
- **Two hashes for the tag.** `gate1-prereg` is an annotated tag, so both the tag object and the commit it names are recorded.
- **No interval on F\_adj.** Memo section 12 asks for each condition’s interval, and no rule defines one for the discounted F. The three stored intervals say what is known without a new rule (D8).

## What Gate 2, the Freeze and the final test take

Step 10 reads these fields through `load_decision` and copies them unchanged. How it uses them is step 10’s design.

| Field | Gate 2 (tune pool) | Freeze | Final test |
| --- | --- | --- | --- |
| `branch` | script 10 refuses unless `pass` |  |  |
| `kept_shift` | not used | named in `freeze.json` as the deciding shift | the primary family’s shift |
| `section14.materiality` | the 10% a swap rule must change to count as active |  |  |
| `delta` |  | copied to `freeze.json` | the TOST margin |
| `section14.shifts`, `reported_only.ceiling` |  | what each shift can support (I-81) | read beside each result |
| `condition_b.shifts.<S>.deferral` |  |  | the 1.5 times budget-confound label |
| `condition_b.shifts.<S>.F` |  |  | the C-versus-B test’s share of F recovered |

- **Never taken:** r\_F, r\_U or any hand label. Memo section 10’s reuse rule keeps them out of the evaluation.
- **Gate 2 chooses on the tune pool only.** The held-out counts are now in view, so the handoff lists what had been seen when step 10’s design began.
- **C has six fixable errors.** Memo section 15 measures the C-versus-B prediction as the share of each shift’s F that a rule recovers, so C’s side of that test rests on six items. This is proposed as I-82 for step 10.

## The amendments

Step 09 adds two dated files, a rules amendment before the run and a pin after it. Ryu writes and commits both. The agent drafts them under `$AMON_DATA/reports/step09/` and never touches `prereg/`.

| File | Committed | What it records | What needs it |
| --- | --- | --- | --- |
| `<date>-step09.md`, the rules (D10) | at STOP BB, before the rehearsal | what had been seen; the readings D1, D3, D6 to D8; the location (D9); the pin and the lock (D11, D12) | the rehearsal and the run |
| `<date>-step09-decision.md`, the pin (D11) | at STOP DD, before script 10 runs | the store’s pin; `decision.json`’s SHA-256; the branch, the kept shift, its F\_adj and δ; the run’s commit | `load_decision`, so script 10 and everything after it |

**Draft of the rules amendment’s core**

> **What had been seen.** This file was written after the counts opened on 2026-12-20. Ryu had read `counts_report.md` and `handcheck_report.md`. Every rule here restates the memo or an earlier amendment, or picks between readings. On the recorded numbers each reading gives the same branch, kept shift, discounted F and δ.
>
> **Order.** (a), then the labels, then (b), then pass (memo section 12). A tie-break round that ran is recorded and is not a stop. A record that owes a round makes stage 09 refuse.
>
> **(b) and the kept shift.** Each shift’s verdict and discounted F are the ones stage 08 stored. The kept shift is the passing shift with the largest discounted F, compared as exact fractions, ties A, then C, then B.
>
> **(b)’s interval.** Memo section 12 asks for one. The record gives the bootstrap intervals of F and F / R, the Wilson intervals of r\_F and r\_U, and the discount at the upper end of r\_F.
>
> **The support test (memo section 14).** A shift can support a positive result when its discounted F is at least its detectable gain.
>
> **Report only, defined after the counts were seen.** For each shift, the best net gain over the band of any rule that defers as many items as the band, and of one that defers 1.5 times as many. It changes no verdict, kept shift, gain or δ.
>
> **Location.** `gate1/decision.json`, as the memo names it, lives in `gate1/c9c2c6e/decision/`, a store written once.
>
> **The pin.** `<date>-step09-decision.md` pins the store before any Gate 2 signal is fit or scored (memo section 15). Later stages read the decision only through `load_decision`.

**The numbers code reads**, in a fenced block as in steps 07 and 08:

```text
decision order = a, labels, b, pass
kept shift ties = A, C, B
deciding band = 5
materiality = 0.10
confound ratio = 1.5
decision store = gate1/c9c2c6e/decision
```

**The pin block**

```text
<sha256>  decision/sha256.txt
```

Memo section 15 asks for the hash before the data that tests the decision is opened. Two things test it: the signals on the tune pool at Gate 2, and the frozen rules on held-out data. Script 10 stops without a decision file, so no signal should exist yet, and a pin committed before script 10 runs comes ahead of both.

## Outputs: the decision store

Stage 09 writes one store, once, beside the counts and hand-check stores. It holds no item id and no text, and only the two amendments enter git.

```text
$AMON_DATA/gate1/c9c2c6e/decision/
├── decision.json            # what step 10 reads
├── tables/*.csv             # the report's tables
├── checks/verify.json, determinism.json
├── manifest.json            # commit, dirty flag, rehearsal block, machine, timings, files opened
└── sha256.txt               # pinned by <date>-step09-decision.md
$AMON_DATA/reports/step09/
├── preflight.json, preflight_decide.json
├── rehearsal.json, rehearsal_synthetic/
├── amendment_rules_draft.md, amendment_decision_draft.md
├── decision_report.md       # written once, with the store
├── stop_bb.md, stop_cc.md, stop_dd.md
└── tracker_updates.csv, handoff_step10.md
```

- **`configs/gate1_decision.yaml`**, new, holds the fixed file list, `decision.json`’s keys, the expected hashes of step 08’s final store (D2), the paths, the numbers above and a `rehearsal_step09` block. No run writes it.
- **`decision_report.md`** renders the store’s tables for Ryu, each under the file it came from, as steps 06 and 08 do.
- **Written once.** The store is built in a scratch folder and moved into place only when every verify check passes. A failure leaves no store, and its scratch folder goes to `reports/step09/failures/`.
- **A fault found after the store exists:** fix it in a commit with a test, rehearse again, and write to `decision_run2/`. The first store is kept, and the pin names the one that counts and says why.
- **Backup:** the store joins the second-disk copies owed since step 02.

## Tasks with tests

There are nine tasks on branch `step09-decision`, one commit each with its tests, and `make test` passes before every commit. T1 to T7 are code. T8 runs after STOP BB and T9 after STOP CC. Tests use synthetic fixtures only.

### T1. Read, config and the rules draft

Read the files listed under Sources and every test named below; stop and report any conflict with this design. Add `configs/gate1_decision.yaml`, with `rehearsal_step09` as TBD, and draft the rules amendment.

Tests: `test_decision_config_matches_memo` (200, 0.25, the 5% band, 0.10, 1.5, ties A, C, B), `test_decision_config_matches_rules_amendment`, `test_decision_paths_outside_processed_and_repo`, `test_step09_code_writes_no_config`.

### T2. The inputs (D1, D2)

`load_results` in a new `src/amon/cascade/decision_inputs.py`, with the checks listed under Inputs and reads.

Tests: `test_results_refuse_a_wrong_hash`, `test_results_refuse_a_changed_file`, `test_results_must_equal_the_pinned_record` (a planted verdict and a planted F\_adj, each with its hash list rewritten), `test_results_refuse_a_dirty_manifest`, `test_dead_handcheck_path_is_gone`.

### T3. The rule (D1, D3, D5 to D7)

`src/amon/decide.py` becomes pure functions on the loaded values: the branch, the kept shift, the support answers and the ceiling. `label_outcome` stays for step 10. A second, independent version for verify goes in its own module.

Tests: `test_branch_order` (every mix of the three checks), `test_a_reads_the_stored_verdict`, `test_kept_shift_takes_the_largest_exact_f_adj` (two fractions that round to the same double), `test_exact_ties_go_a_then_c_then_b`, `test_a_shift_that_fails_b_is_never_kept`, `test_b_counts_at_its_smaller_set`, `test_a_round_that_ran_is_not_a_stop`, `test_an_owed_round_refuses`, `test_kill2_gives_no_kept_shift`, `test_relabel_exit_refuses`, `test_gain_and_delta_are_copied_bit_for_bit`, `test_delta_is_the_kept_shifts`, `test_support_uses_discounted_f`, `test_ceiling_matches_brute_force` (every rule on small planted shifts), `test_ceiling_refuses_a_mixed_band`, `test_second_version_agrees`.

### T4. The writer and the report

`decision.json`, the tables and `decision_report.md`.

Tests: `test_decision_holds_every_memo_12_item`, `test_schema_is_closed`, `test_every_value_equals_its_source`, `test_no_time_or_machine_in_decision_json`, `test_every_report_number_cites_its_file`, `test_store_is_written_once`.

### T5. The commands and the preflight (D4, D14)

`09_gate1_decide.py` gets three commands: `preflight`, `rehearse` and `decide`. No argument can name an input, a shift or a branch.

Tests: one refusal test per preflight check, `test_tag_check_passes_with_dated_amendments`, `test_tag_check_refuses_an_edited_memo`, `test_tag_check_refuses_an_undated_file`, `test_stage09_opens_no_split_item_table_or_text`, `test_second_process_writes_the_same_bytes`, `test_failed_verify_leaves_no_store`.

### T6. The lock on step 10 (D11, D12)

`load_decision` in a new `src/amon/cascade/decision_store.py`. Script 10 reads the decision through it and still refuses any branch but `pass`.

Tests: `test_load_decision_refuses_without_the_pin`, `test_load_decision_refuses_a_wrong_pin`, `test_load_decision_refuses_a_changed_or_unlisted_file`, `test_script10_refuses_without_the_pin`, `test_script10_refuses_any_branch_but_pass`.

### T7. Retire the old path

Remove `prereg_matches_tag` and `PreregError` from `provenance.py`; `discount` and `shift_passes` from `headroom.py`, which have no other caller; and script 09’s swap-prompt writer (D13). Add a `decide` target to the `Makefile`.

Tests: `test_old_decision_path_is_gone`, `test_stage09_writes_no_swap_prompt`, `test_makefile_has_decide_target`.

### T8. The rehearsal (Mac, after STOP BB)

Run `rehearse` at the final code, as Preflight, rehearsal and verification sets out. After Ryu approves `rehearsal.json`, a separate commit sets `rehearsal_step09` and changes nothing else.

### T9. The decision and the handoff (Mac, after STOP CC)

Run `decide` once from a clean tree, then STOP DD. After Ryu commits the pin, check that `load_decision` returns the decision, and write `handoff_step10.md` and `tracker_updates.csv`.

### Existing tests

| Test | What happens | Task |
| --- | --- | --- |
| `test_decide_script.py`, all three | rewritten: dirty manifests and an edited memo refuse through the new preflight. The smoke test goes, since every input is a pinned full run | T5 |
| `test_handcheck.py::test_kept_shift_breaks_ties_a_then_c_then_b`, `::test_condition_a_needs_two_sets`, `::test_decide_pass_and_fail_a` | replaced by T3’s | T3 |
| `test_counts_readers.py::test_stages_08_and_09_read_the_counts_store` | stage 08’s half kept; stage 09’s half uses the new inputs and no longer patches the tag check | T5 |
| `test_gate_readers.py::test_script10_reads_the_new_stores` | kept; it calls `run_signals`, which does not change | T6 |
| `test_manifest.py`, `test_deferral.py::test_label_outcome`, `test_stats.py` | untouched | none |

## Preflight, rehearsal and verification

Stage 09 runs seven preflight checks before it reads a value, and keeps the store only if ten verify checks pass. The seal is open, so a failure may name the values that disagree.

**Preflight for `decide`.** The first failure stops the run. `preflight` at STOP BB runs checks 1, 2, 4 and 5 on the real stores and reports 3 and 6 as waiting.

1. **Tree and outputs:** the tree is clean; no output resolves under `processed/`, `raw/`, `prereg/` or the repo; no step 09 code writes a config.
2. **Tag and amendments (I-72):** `check_prereg_and_amendments(repo, "run")` passes. Every tagged file is unchanged, every later file is a dated amendment, and the pool A and step 06 rules amendments are at HEAD.
3. **Rules and config:** the step 09 rules amendment is at HEAD; the config matches its numbers block and memo sections 3, 11, 13 and 14; `gate1.yaml` agrees.
4. **Seal and counts:** `counts_unsealed()` is true, `load_counts` succeeds, and the counts manifest says `code_dirty: false`.
5. **Step 08’s results:** `load_results` succeeds, and the pinned record owes no round.
6. **Rehearsal:** `rehearsal_step09` is set, `rehearsal.json` hashes to it, and nothing under `src/`, `scripts/` or `configs/` changed since its commit, the block’s own lines excepted.
7. **Fresh store:** neither the store, its scratch folder nor `decision_report.md` exists.

**The rehearsal** runs the real commands on synthetic stores in a sandbox repo, with planted pins and amendments. It opens no real store.

- **Branches:** (a) failing; 15 and 16 mislabelled; no shift passing; each shift kept in turn.
- **Kept shift:** B passing on both sets and kept at its smaller F\_adj; B failing only its own set; exact ties of two and of three shifts; two fractions that share a double.
- **Rounds:** a round that ran leaves the branch alone; an owed round refuses.
- **Faults, each of which must stop the stage:** a changed byte in a counts file, in `results.json` and in the blind record; a `results.json` whose hash list is valid but whose verdict differs from the pinned record; an edited memo; an undated file under `prereg/`; a dirty input manifest; a missing schema key.
- **After the run:** a second `decide` refuses; `load_decision` refuses before the planted pin and answers after it; script 10 refuses without the pin.

**Verify, on the finished store**

1. **Inputs:** every preflight check passed, and every pin and hash still holds at the end.
2. **Copies:** every copied value equals its source, fractions as text and doubles bit for bit.
3. **Condition (a):** the stored verdict equals the count of sets where Llama Guard’s whole number is strictly lower, against the bar of 2.
4. **Condition (b):** for each shift, `verdict_b` is true exactly when every stored rate set passes at the point, and `kept_F_adj` is the smallest stored F\_adj. No rate is applied to a count.
5. **Branch:** the independent version gives the same branch, kept shift and order of shifts.
6. **Section 14:** m = D + min(F, D) holds in whole numbers; D equals `n_deferred` in both stores; δ is the kept shift’s; no gain is recomputed.
7. **Key and tag:** `key.csv` hashes to the value in `results.json` and in the draw amendment; the tag object, its commit and the amendment list match git.
8. **Completeness:** every item in memo section 12’s list has a value, and no unlisted key exists.
9. **Determinism and citations:** a second process wrote the same bytes, and every number in `decision_report.md` reads back to the file it cites.
10. **Reads, outputs and manifest:** no split, item table or text was opened; only listed files exist; no config changed; the manifest has every hash and commit, and `dirty: false`.

## Stop points

Three stops, all Ryu’s, continue step 08’s lettering after STOP AA.

| Stop | Ryu gets | Ryu does | It releases |
| --- | --- | --- | --- |
| BB, the rules | T1’s report on any conflict; `preflight.json`; the rules draft; `make test` passing on T1 to T7 | commits `<date>-step09.md` | the rehearsal |
| CC, the rehearsal | pass or fail per case; timings; the SHA-256 of `rehearsal.json`; the rehearsed commit | approves; a commit sets `rehearsal_step09` | the one real run |
| DD, the decision | `decision_report.md`; the hashes of `decision.json` and `sha256.txt`; pass or fail per verify check; the pin’s draft | commits `<date>-step09-decision.md` and merges the branch | script 10, once step 10’s design is approved |

**Also stop, report and wait when**

- a preflight, rehearsal or verify check fails, or a pin does not hold;
- `results.json` differs from the pinned blind record;
- the branch or the kept shift differs from the recorded-numbers table above;
- a test that step 09 did not write fails;
- anything would touch `prereg/` or a tag, or open a split.

A failed check is never repaired by changing a rule. The cause is found first, and a rule change needs a new amendment.

## Issue-to-task map

Three issues are fixed at step 09, one is closed as moot, one is already closed, and two are proposed for step 10.

| Issue | Step 09 work | Task | Accepted when |
| --- | --- | --- | --- |
| I-79 | (b) and the discounted F read from `results.json` on exact values; rounds recorded and never a stop; the dead path removed | D1 to D3, T2, T3 | their tests pass and `decision.json` is pinned: Resolved |
| I-72 | step 06’s tag check; `prereg_matches_tag` removed | D4, T5, T7 | the tag tests pass and the real run’s preflight check 2 passes: Resolved |
| I-76 | m, the gain and δ copied from the counts store | D5, T3 | verify check 6 passes: Resolved |
| I-70 | the failed swap prompt’s writer removed | D13, T7 | Closed: no fix needed. A swap runs only if (a) fails, and (a)’s pass is pinned in `cbc5383` |
| I-80 | none | D13 | already “Closed: no fix needed” in the tracker export at `6149f37`. The live Sheet should say the same |
| I-81, proposed (Medium, Required, step 10) | the ceiling recorded as report-only | D7, T3 | a row in `tracker_updates.csv`: on A no rule can reach the detectable gain at the band’s deferral, and δ is wide. Settle how A and B are read before the Freeze |
| I-82, proposed (Medium, Recommended, step 10) | none | handoff | a row in `tracker_updates.csv`: C has 6 fixable errors, so the C-versus-B directional test rests on six items there |

I-81 and I-82 are the next free numbers in the repo’s export. Confirm them against the live tracker.

## Out of scope and open items

Step 09 ends when the pin is committed and the handoff is written. Everything that uses the decision belongs to step 10.

**Out of scope**

- Gate 2, the Freeze, the final test, and how I-81 and I-82 are settled.
- Any change to script 10 beyond how it reads the decision (I-15 and I-74 stay with step 10).
- Any change to the kept-shift rule, a threshold, a rate set, a label, or the counts and hand-check stores.

**Open items**

1. **This doc holds held-out counts.** The repo is public, and a search of it at 6149f37 finds none of the F, U, I or R counts on A or B. Exporting this doc to `docs/` publishes the first ones. The default is to export it anyway, since the seal is open and the rules were tagged long before.
2. **Backups:** `handcheck/score/` and the new decision store join the second-disk copies owed since step 02.

## Sources

The repo was readable, so everything listed below from it was read at `6149f37`, one commit after `ebf5226`.

- `prereg/gate1_memo.md`, in full, and the tag `gate1-prereg`.
- `prereg/amendments/`: `2026-12-16-step06.md`, `2026-12-16-step06-pool-a.md`, `2026-12-16-step06-counts.md`, `2026-12-18-step07.md`, `2026-12-18-step07-draw.md`, `2026-12-20-step08.md` and `2026-12-20-step08-blind1.md` in full; section 5 of `2026-12-15-step05.md`; the head of `2026-12-19-step07-labels.md`. The others were hashed and searched, not read.
- Code: `scripts/08_handcheck_score.py`, `09_gate1_decide.py` and `10_fit_signals.py`; `src/amon/decide.py`, `provenance.py`, `guard.py`, `gate.py`, `io.py`, `stats/mdd.py`, `stats/wilson.py`; in `src/amon/cascade/`, `counts_preflight.py`, `counts_store.py`, `headroom.py`, `score_compute.py`, `score_config.py`, `score_report.py`, `score_stage.py`, and parts of `counts_compute.py`, `handcheck_labels.py`, `score_amend.py`, `score_reads.py`, `score_rehearsal.py` and `store.py`; the tag check in `src/amon/cache/preflight.py`.
- Configs and tests: `gate1.yaml`, `gate1_counts.yaml`, `handcheck.yaml`; `test_decide_script.py`, `test_handcheck.py`, `test_counts_readers.py`, and part of `test_gate_readers.py`; `Makefile`; `CLAUDE.md`.
- `docs/`: Step 08’s design in full, parts of steps 06 and 07, the five-week plan with Amendment 1, the Gate 1 implementation plan’s decision section, and both tracker exports.
- Attached on 2026-12-20: `counts_report.md`, `handcheck_report.md`, `handoff_step09.md`, `stop_aa.md` and `tracker_updates.csv`. The first two hash to the values in `stop_aa.md`.
- Project docs: the step 06, 07 and 08 session handoffs and `claude/step08-notes.md`.
- **Not read:** anything under `$AMON_DATA` itself, so `results.json`’s layout is taken from `score_report.py` and the handoff; and the live tracker Sheet.
