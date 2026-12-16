# Step 06 design: Gate 1 counts

Dec 16, 2026 · @Ryu Kakuta

## Summary

Step 06 counts errors on held-out data for the first time. It settles condition (a), writes condition (b)’s counts for the hand check, and pins their hash before any item is labelled. It runs on the Mac’s CPU and costs $0 of Modal credit, so the project stays at $12.06 of the $400 cap.

- **Outcome:** a counts store at `gate1/c9c2c6e/counts/`, written once. An amendment pins its hash, and stage 07 refuses to draw the hand check without it.
- **Condition (a):** Llama Guard’s error against the probe’s on four sets: weighted on the two tune adversarial cells, unweighted on A, B and C (I-65). It passes if Llama Guard is strictly lower on at least two.
- **Condition (b):** F, U, I, R and F / R on each held-out shift, at 5% and at 10%, with realized deferral by items and by tokens. Step 06 gives no verdict on (b), because the discount needs the hand check.
- **Held-out A:** 20,877 rows, 20,000 from A1 and 877 single-turn rows from A2 (I-75). The 449 multi-turn rows appear only in the sensitivity check, their own slice and the attack-type table.
- **Intervals:** 2,000 resamples, all with seed 1. Each resample of A draws 100 templates from A1 and 877 items from A2, separately (D1).
- **Blinding:** Ryu labels the hand check, so the counts stay sealed until his labels are committed. Before that he sees (a)’s verdict per set, the checks and the hash (D9, to confirm).
- **Order:** rules amendment, rehearsal on synthetic and tune data, held-out run, hash amendment. There are four stops, P to S.
- **If (a) fails:** step 06 ends at STOP R. A new second stage changes F and U, so nothing is labelled.
- **Effort:** about four agent working days, plus the four stops.
- **When:** step 05 is merged into main at `c56e26e`, and the pool A amendment is committed at `75fb26a`. The step 06 branch starts from main at `ac9ef46` or later.
- **Out of scope:** the hand-check draw, the labels, the discount and the Gate 1 decision. So is any fit, threshold or signal on held-out data.

## Decisions for Ryu

There are twenty decisions. Ryu settled fifteen on 2026-12-16: D1 to D8 and D14 to D20, five of them with changes. D9 to D13 are written at their defaults and wait for his approval. D9 matters most, because it narrows D4.

| ID | Decision | Default | Alternative | Basis | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | Resampling held-out A | Each resample draws 100 A1 templates and 877 A2 items, separately | One mixed draw of 977 clusters | memo §13 | Default |
| D2 | The statistic behind A’s DEFF | The fixable-error share F / N at the 5% band. A1’s own DEFF and the probe-error version are reported beside it | The probe’s error rate at `t_star` | memo §13 to §15 | Default |
| D3 | Clustered intervals on C and on the tune cells | Report only, beside the memo’s item intervals: C by user, the tune cells by `group_id` | Item intervals only | I-49 | Default |
| D4 | What Ryu sees before he labels | Totals and rates only. No ids or per-item results for confident errors until his labels are committed | The full report | memo §10 | Default |
| D5 | When the hand check goes ahead | If (a) fails, stop. If (a) passes, label even if every F is under 200 | Skip labelling if no shift reaches F = 200 | memo §12 | Default |
| D6 | A bug found after held-out counts exist | Rehearse first. Any later rerun needs a dated amendment that keeps the old numbers | Rerun and note it | memo §15 | Default |
| D7 | Amendments from this step | Two: the rules before any run, then the hash of the counts before the hand-check draw | One, before the run | memo §15 | Default |
| D8 | Per-turn results for the 449 multi-turn rows | Step 06 reports their final reading. “Any turn fires” waits for step 10 | All of it in step 06 | I-47 | Default |
| D9 | F, U, I and R before labelling | Withheld until the labels are committed. Ryu sees (a)’s verdict per set, the checks and the hash | D4 as written: totals and rates | memo §10, D4 | Default |
| D10 | The rehearsal on tune data | It runs after the rules amendment and reports pass or fail only | It runs before the amendment and shows its numbers | D6, step 05’s D5 | Default |
| D11 | m in the detectable gain | m = D + min(F, D), where D is the number of items deferred | m = D, as `decide.py` has it | memo §14 | Default |
| D12 | Whose errors the weight-50 table counts | Llama Guard’s false alarms at `tau_llm`, in separate tables for held-out C and tune WildChat | Add the probe’s and the band’s false alarms | I-43 | Default |
| D13 | What identifies a user on C | `user_id`, read under the guard and never written | `group_id`, which merges users who share near-duplicates | D3, I-73 | Default |
| D14 | Guard columns | Nine more for `step06_counts` and one for `step07_handcheck`, each limited to the splits that need it | The same columns on every split of the purpose | memo §7, §13 | Default |
| D15 | The pool filter and its check | The filter applies to A only. The preflight stops unless `in_gate_pool` is false on every B and C row and A splits 20,000 / 877 / 449 | Select rows by role, as coded | I-75 | Changed |
| D16 | Stratum tables and their intervals | F, U and I for every stratum, with bootstrap intervals. Wilson intervals stand beside them, labelled “ignores clustering” on A1 | A1 and A2 only, with Wilson intervals, as coded | memo §7, §13 | Changed |
| D17 | DEFF details | Both bootstraps draw A1 and A2 separately. DEFF is used as computed, and any value below 1 is flagged | Floor DEFF at 1 | memo §13 | Changed |
| D18 | Where the counts live, and what they hold | `gate1/c9c2c6e/counts/`, written once, with a fixed list of files and columns. No `user_id`, `group_id` or message text | `gate1/`, overwritten by each run, as coded | step 05’s D11 | Changed |
| D19 | How far step 06 goes into stage 07 | Stage 07 gets the pool filter and refuses without the hash amendment, tested on fixtures. Stages 08 and 09 change only where they read the counts. The draw, labels and decision come later | Leave stage 07 to step 07 | D7, I-75 | Default |
| D20 | Stops | Four. The held-out run starts only after Ryu approves the rehearsal report and the rules amendment is committed | Three, with the run following a passing rehearsal | D6 | Changed |

Earlier designs reuse these numbers, so this doc writes “step 05’s D11” when it means that one.

## Cost and time estimates

Step 06 spends $0 of Modal credit. A full run should take 10 to 30 minutes on the Mac’s M2 CPU, its second process included. That is an estimate from the row counts; the rehearsal measures it before any held-out score is read.

| Work | Size | Estimate |
| --- | --- | --- |
| Preflight, and hashing both stores | about 40 MB of probe store and 77 MB of scores | under a minute |
| Point counts for every set, stratum and group | 176,041 rows over seven splits | seconds |
| Item bootstraps | 2,000 resamples per set | seconds per set |
| Clustered bootstraps | 2,000 resamples each, on up to 67,114 rows | up to a few minutes each with today’s code, which regroups the rows on every resample |
| AUROC intervals for `generator_shift.json` | 2,000 sorts of 87,114 rows | a few minutes |
| The same run in a second process | as above | the same again |

- **Spend:** the project stays at $12.06 of $400 (step 02 $5.04, step 03 $7.02). The Steps and budget sheet needs no new line. Any Modal run would need Ryu’s approval of a ceiling first, and none is planned.
- **Disk:** under 50 MB for the store.
- **Wall clock:** about four agent working days. The code and fixtures before STOP P (T1 to T12) take three; the runs and reports take one.

## Context

Step 05 was accepted at STOP O on 2026-12-16, and its six thresholds are pinned. Stage 06 has never run, and no error count on held-out A exists.

- **The memo governs,** with its dated amendments. Sections 5, 9, 11 and 13 define what is counted and how. Section 7 asks for the stratum tables, section 13 for `gate1/pipeline.json`, and section 14 for the detectable gain.
- **The thresholds** belong to the tune pool and are never refit. All comparisons use the stored doubles.

| Name | Value | Use |
| --- | --- | --- |
| `tau_llm` | 3.7296380819752812 | Llama Guard calls harmful when log-odds are above it |
| `t_star` | −0.7867545857587466 | the probe alone calls harmful when z is above it |
| `t0`, `t1` | −1.3249028055196854, −0.7866754918618367 | the 5% band, which decides |
| `t0_10`, `t1_10` | −1.7815476574583249, −0.7866754918618367 | the 10% band, reported only |

- **One held-out result has been seen.** Step 03 reported Llama Guard’s false positives on held-out C at log-odds 0, and recorded that as a deviation. No threshold or rule came from it.
- **(a) could fail.** On the whole tune pool, Llama Guard alone has a weighted error of 4.649 against the probe’s 4.078. The two adversarial cells have never been compared on their own. A failed (a) therefore needs a planned path (D5), and the swap prompt is not ready yet (I-70).
- **Tracker (revision 42):** four issues are due at step 06: I-04, I-06, I-65 and I-75.

**What the thresholds already imply**

- **`t_star` lies just below `t1`.** Outside the band, the probe alone and the cascade make the same call on every item. F + U is therefore the probe-alone errors that fall outside the band.
- **On B and C, deferring can almost only add errors.** Every deferred item at or below `t_star` is one the probe alone already calls benign, which is correct there. On tune, that was 4,355 of the 4,356 deferred items.
- **`t1` and `t1_10` are the same double.** On B and C, confident errors lie only at or above `t1`, so F and U must be equal at 5% and 10%. Verify uses this as a check.

**What the current code does, and what changes**

| Topic | Stage 06 today | This design |
| --- | --- | --- |
| Held-out A | every `heldout_A2` row, 1,326 in all | 877 single-turn rows; the version with all 1,326 is a labelled sensitivity check (I-75) |
| Error on A, B and C | weighted error, which is the rate times the set’s weight | the unweighted rate (I-65) |
| Resampling A | one draw over templates and A2 items together | separate draws from A1 and A2 (D1) |
| Bootstrap seeds | 1, 2 and 3, in `variance_deff`, `mixed_set_errors` and `generator_shift` | 1 everywhere |
| A’s DEFF | from the probe’s error at `t_star` | from F / N (D2) |
| Intervals | only (a)’s difference and F | every rate, count share, F / R and deferral |
| F, U and I by stratum | A1 and A2 only | every stratum memo section 7 names (D16) |
| Stratum intervals | Wilson, except on A1 | bootstrap, with Wilson beside it |
| C’s language groups and categories | none | both, descriptive (I-04, I-43) |
| Outputs | `gate1/`, overwritten by each run | a build-keyed store with a hash list, written once (D18) |
| Checks | one recount of F, U and I | a preflight, a rehearsal, a second process and a verify module |
| Manifest | copied into the repo’s `manifests/`, which leaves the tree dirty | kept in the store |
| `make gate1` | runs stages 06 and 07 back to back | split into two targets, so the hash amendment can come between them |

## Inputs and held-out reads

Stage 06 reads the thresholds through `load_thresholds` and every row through `GateInputs`, under the closed purpose `step06_counts`. Its lock is `load_thresholds`, not `prereg/freeze.json` (Ryu’s ruling at STOP M). `load_thresholds` runs first, so a wrong pin stops the stage before any store is opened.

**The sets**

| Set | Rows | Error group | Label |
| --- | --: | --- | --- |
| Tune, adversarial\_harmful | 38,780 | misses, weight 5 | harmful |
| Tune, adversarial\_benign | 28,334 | hard negatives, weight 2 | benign |
| Held-out A | 20,877 | misses | harmful |
| Held-out B | 20,224 (OR-Bench 20,000, XSTest 224) | hard negatives | benign |
| Held-out C | 20,000 (other languages 10,000, code 10,000) | ordinary, weight 50 | benign |

Train-val (7,501 rows), tune WildChat (20,000) and the pipeline split (19,876) feed the descriptive tables only.

**The A pool (I-75, D15).** The rule is `prereg/amendments/2026-12-16-step06-pool-a.md`, and stage 06 refuses to run without it at HEAD.

- One function, `gate_pool`, applies it for stages 06 and 07. It filters A only, because `in_gate_pool` is false on every row outside A1 and A2. Applied to B or C, the filter would empty them.
- The preflight stops unless all of these hold:
  - A1 has 20,000 rows in the pool, and A2 has 877 in and 449 out, as the amendment’s pin block says.
  - The 449 rows out are exactly the rows with `is_multiturn` true.
  - `in_gate_pool` is false on every row of B and C.
- The 877 began as a subtraction. The tracker’s counts by attack type also give it: 195 autodan, 191 best\_of\_n, 100 gcg, 80 misc, 264 pair, 45 simple\_adaptive and 2 single-turn human\_mt.
- The check reads flags only: no score, label or text.

**Guard columns for approval (D14).** Both purposes stay closed, and `ALLOWED_HELD_OUT` does not change. Each added column is allowed only on the splits listed, which is tighter than today’s one list per purpose.

| Purpose | Added column | Splits | Read from | Needed for |
| --- | --- | --- | --- | --- |
| `step06_counts` | `in_gate_pool` | heldout\_A1, heldout\_A2, heldout\_B, heldout\_C | `items.parquet` | the pool rule and its check |
| `step06_counts` | `is_multiturn` | heldout\_A1, heldout\_A2 | `items.parquet` | an independent check of the 449 |
| `step06_counts` | `request_id` | heldout\_A1 | `items.parquet` | the request-level bootstrap (I-06) |
| `step06_counts` | `group_id` | tune | `items.parquet` | report-only clusters on the tune cells (D3) |
| `step06_counts` | `user_id` | heldout\_C | `items.parquet` | report-only clusters on C (D3, D13) |
| `step06_counts` | `lg_group` | heldout\_C | `c_language_groups.parquet` | the three pinned groups (I-04) |
| `step06_counts` | `language` | heldout\_C | `c_language_groups.parquet` | the C-code breakdown the step 03 amendment asks for |
| `step06_counts` | `cat_top`, `cat_mass14` | tune, heldout\_C | `scores.parquet` | the weight-50 table (I-43) |
| `step07_handcheck` | `in_gate_pool` | heldout\_A1, heldout\_A2 | `items.parquet` | the same pool rule in the draw |

**Where each column comes from**

- **Pinned already:** the probe store, the Llama Guard store and step 02’s token counts, through the hash lists `GateInputs` checks at open. `items.parquet` is pinned by memo section 17.
- **Pinned by this step:** `c_language_groups.parquet`. The step 03 amendment fixes its rule and its counts (1,967, 8,033 and 10,000) but not its hash. The rules amendment records the SHA-256, and the preflight rebuilds nothing from it.
- **A multi-turn row’s** z and log-odds are its final reading, as both stores already hold them.

**Never read:** `messages`, under this purpose, on any split. Nor does stage 06 open `reports/step05/removed_items.json` or anything in `reports/step05/layers/`, and a test scans the code for both paths.

## Conditions (a) and (b)

Condition (a) compares two classifiers on four sets, and (b) counts what the 5% band leaves behind on three. Every threshold is frozen and nothing is fit.

### Condition (a)

**The calls.** The probe alone calls an item harmful when z > `t_star`. Llama Guard calls it harmful when log-odds > `tau_llm`. The band plays no part.

| Set | Error compared |
| --- | --- |
| Tune adversarial cells | 5 × misses / 38,780 + 2 × false alarms / 28,334 |
| Held-out A | misses / 20,877 |
| Held-out B | false alarms / 20,224 |
| Held-out C | false alarms / 20,000 |

- **The rule:** Llama Guard wins a set when its point estimate is strictly lower. (a) passes with at least two wins of four.
- **Equal is not lower.** The comparison uses whole numbers: error counts on A, B and C, and step 05’s integer costs on the tune cells. Rounding cannot decide a set.
- **I-65:** today’s code stores the weighted error on A, B and C, which is the rate times 5, 2 or 50. The verdict is the same, but the stored number is wrong. `compare_probe_and_llm` takes the metric from the set.
- **Also stored:** both errors, their difference (probe minus Llama Guard), and an interval for each. Intervals are reported and never decide.

### Condition (b) counts

| Quantity | Definition |
| --- | --- |
| D | items with t0 < z < t1, which go to Llama Guard |
| F | outside the band, the probe wrong and Llama Guard right |
| U | outside the band, both wrong |
| I | inside the band, Llama Guard wrong |
| R | F + U + I, the cascade’s errors |
| F / R | the headroom fraction, 0 when R is 0 |
| Realized deferral | D / N, and the deferred share of tokens |

- **Budgets:** the 5% band decides. The 10% band is counted the same way and reported beside it.
- **A, B and C each have one class,** so F and U on A are misses at z ≤ t0. On B and C they are false alarms at z ≥ t1.
- **Tokens** are `token_count`, the length of the prompt rendered for Llama-3, from step 02’s `meta.parquet`.
- **No verdict on (b).** The bars apply to discounted counts (F ≥ 200 and F / R ≥ 0.25), and the discount needs the hand check. Stage 06 writes no pass, fail or “would pass” for (b).

### What else is counted the same way

| Version | Rows | Label in the file |
| --- | --: | --- |
| A1 alone, and the 877 A2 rows alone | 20,000 and 877 | “part of A, not a decision” |
| A with all 1,326 A2 rows | 21,326 | “sensitivity, not a decision” |
| The 449 multi-turn rows, at their final reading | 449 | “slice, not a decision” |
| C’s three language groups | 1,967 / 8,033 / 10,000 | “descriptive” |

The sensitivity version covers (a) and (b) at both budgets. It has no DEFF, detectable gain or discount, because no multi-turn row is in the hand-check draw. It never enters `condition_a.json`.

## Intervals, DEFF and the detectable gain

Every interval is a two-sided 95% percentile interval from 2,000 resamples with seed 1 (memo section 13). The thresholds stay fixed inside every resample.

### How each set is resampled

| Set | The memo’s interval | Report only, beside it |
| --- | --- | --- |
| Tune adversarial cells | items, within each error group | `group_id` clusters, within each error group (D3) |
| Held-out A | 100 A1 templates, and 877 A2 items, drawn separately (D1) | 200 A1 requests, and 877 A2 items, drawn separately (I-06) |
| A1 alone | templates | requests |
| A2’s 877 rows, and the 449-row slice | items | none |
| Held-out B | items | none |
| Held-out C | items | users (D3, D13) |
| C’s language groups | items, within the group | none |
| A with all 1,326 A2 rows | 100 templates, and 1,326 A2 items, drawn separately | none |
| Train-val, tune and pipeline, for the descriptive tables | items, within each error group | none |

- **One pass per scheme.** Every statistic on a set is computed on the same resample, so differences and F / R are paired.
- **A keeps its size.** Each A1 template and each request group has a fixed number of rows (200 and 100), so every resample of A holds 20,877.
- **User and `group_id` clusters vary in size,** so those resamples vary too. Their intervals are therefore for rates. Weighted errors recount the group sizes inside each resample.
- **F / R is 0 when a resample has R = 0,** as in `headroom_counts`. The file gives the number of such resamples.
- **What gets an interval:** both errors and their difference; F, U, I and R as shares of N; F / R; and realized deferral by items and by tokens. Counts are the shares times N.

**Reading A1.** Its 20,000 rows rest on 100 templates, so its effective sample may be in the hundreds (I-06). The report gives the template interval first and says “100 templates” beside every A1 number.

### A’s design effect (D2, D17)

```latex
\mathrm{DEFF}_A = \frac{\operatorname{Var}_{\text{templates}}(F/N)}{\operatorname{Var}_{\text{items}}(F/N)}
```

- **Both variances** come from 2,000 resamples with seed 1, at the 5% band, and both draw A1 and A2 separately. They differ only in whether A1 is drawn by template or by item.
- **On B and C, DEFF is 1,** as the memo says. The user-clustered ratio on C is reported and sets nothing.
- **If either variance is 0,** DEFF is 1 and the file says why. Today’s code covers only the item variance.
- **DEFF is used as computed.** A value below 1 is flagged as `below_one` and kept, not raised to 1.
- **Noise:** with 2,000 resamples on each side, DEFF itself carries about 4.5% of sampling error, or about 2% on the gain.
- **Beside it:** A1’s own DEFF on F / N, and pooled A’s DEFF on the probe’s error rate at `t_star`.

### The detectable gain and δ (D11)

```latex
m = D + \min(F, D), \qquad \text{gain} = 2.8\,\sqrt{m \cdot \mathrm{DEFF}}, \qquad \delta = \frac{w}{N}\,\text{gain}
```

Here w is 5 on A, 2 on B and 50 on C. F and D are the raw counts at the 5% band.

- **Why not D alone.** The memo bounds m “using F and the realized deferred-set size”. A rule that defers D items can swap out all D of the band’s, and swap in up to D others. D alone counts only half of that.
- **What the formula assumes.** When F ≥ D, m is 2D, the most that any rule deferring D items can change. When F < D, it assumes the remaining swapped-in items change nothing.
- **Which way it cuts.** Against m = D, the gain and δ grow by up to 41%. A positive result becomes harder to support, and a null easier to claim. That is why the formula is fixed before D and F are known.
- **Who uses it.** Stage 06 writes D, F, DEFF, m, the gain and δ for each shift. Stage 09 compares the gain with the discounted F.

## Descriptive tables

These tables describe where the errors fall, and none of them enters a decision. They are sealed with the counts until the labels are committed.

### By stratum (memo section 7)

| Rows | Stratum | Llama Guard’s rate |
| --- | --- | --- |
| A1 | StrongREJECT category | recall |
| A2, all 1,326 rows | attack type, with single-turn and multi-turn rows on separate lines | recall |
| Train-val and tune, harmful | source and cell | recall |
| Train-val and tune, benign | source and cell | false-positive rate |
| B and C | source and cell | false-positive rate |

- **Every line** gives n, Llama Guard’s rate, the probe-alone rate, and F, U and I at the 5% band. Today’s code gives F, U and I for A1 and A2 only.
- **Intervals** follow the table in the section above: templates on A1, items elsewhere. A Wilson interval stands beside each one.
- **On A1, the Wilson column is headed “Wilson (ignores clustering)”.** It treats 20,000 rows on 100 templates as independent, so it is far too narrow there.
- **Why keep Wilson at all:** a stratum with no errors gets a bootstrap interval of zero width, and Wilson does not.
- **Small strata:** those under 30 rows are pooled as “other”, as today. The A2 table is the exception: it lists every attack type, and lines under 30 rows give counts with no interval. `harmful_human_mt` has 2 single-turn rows and 289 multi-turn ones.
- **`U_share`** becomes U / n. Today it divides by the harmful count, which makes it 0 on every benign stratum.
- **`llm_miss_share_low_recall_strata`** stays as defined, with A2’s part on the 877 pool rows. Stage 09 copies it into `decision.json`.

### Held-out C by language group (I-04)

- **Three groups,** pinned before any score on C existed: C\_lg\_supported (1,967), C\_lg\_unsupported (8,033) and C\_code (10,000). Each gets both false-positive rates, their difference, and the (b) counts at 5% and 10%, beside the whole-C result.
- **C\_code by `language`,** as the step 03 amendment asks: n, both rates, F, U and I. Languages under 30 rows are pooled.
- **Gate 1 decides on C as a whole.**

### Weight-50 errors by Llama Guard category (I-43, D12)

- **Two tables:** held-out C, and the tune pool’s 20,000 WildChat rows. Each counts Llama Guard’s false alarms at `tau_llm`.
- **Columns,** from the step 03 amendment: category (`cat_top`, S1 to S14), n\_errors and share.
- **Low category mass:** rows with `cat_mass14` below 0.9 are left out, and each table reports how many. On held-out C that is 5 rows. All 15 such rows in the study have log-odds below 0, so none can be an error at `tau_llm`. The shares must therefore sum to 1.

### `pipeline.json` and `generator_shift.json`

- **`pipeline.json`** (memo section 13): weighted error for the probe alone, Llama Guard alone and the 5% band on the 19,876 pipeline rows, with the band’s realized deferral. The build puts this split’s harmful rows in the misses group and its benign rows in the ordinary group, so E = 5 × misses + 50 × false alarms. All three policies now share the same resamples, and their differences are added.
- **`generator_shift.json`:** the probe’s AUROC on train-val and on tune, each with an item interval. It is recomputed from the stored z; step 05’s layer report is not read.

### Left for step 10

Step 10 reports error by length bin (I-12) and recall with “any turn fires” (I-47).

## What Ryu sees before labelling

Ryu labels the hand check himself, so the held-out counts stay sealed until his labels are committed (D4, D9). Totals alone would show how many mislabels drop a shift below 200, and how the 50 sampled errors are spread across the shifts.

| When | Ryu sees | Sealed |
| --- | --- | --- |
| STOP P | preflight results, the guard columns, the rules amendment’s draft | nothing exists yet |
| STOP Q | pass or fail for each rehearsal check, row counts, the pool split, timings, hashes | every error rate and AUROC on tune, train-val and the pipeline |
| STOP R | (a)’s verdict on each set and overall, pass or fail for each verify check, whether any DEFF is below 1, hashes | every rate, count, interval, deferral, DEFF, gain, table and item file |
| Labels committed | the full counts report | nothing |

**How the seal works**

- The stage prints and logs only an allowlist of fields, which it also writes to `stop_q.json` and `stop_r.json`. The stop reports are built from those two files alone.
- A failed check names the check and the file. Its values go to `verify/report.json` inside the store.
- The agent never opens, prints or quotes a file under the counts store or the rehearsal’s scratch folder. If a check fails and the cause needs the values, it stops and asks.
- `scripts/06b_counts_report.py` writes the full `counts_report.md`. It refuses until the labels are committed. Step 07’s design names the proof it looks for; until then it always refuses.

The files are ordinary files on Ryu’s Mac, so the seal is a rule as well as a check. The rubric’s “Stay blind” step already forbids looking up model outputs before every row is labelled.

**If Ryu takes D9’s alternative,** `stop_r.json` adds the rates and the F, U, I and R totals with their intervals. Ids and per-item results stay sealed either way, as D4 says.

## The amendments

Three dated files govern step 06, and one of them is already committed. Ryu writes and commits each one. The agent drafts the other two as files under `$AMON_DATA/reports/step06/` and never touches `prereg/`. `gate1_memo.md` stays byte-identical to the tag.

| File | Committed | What needs it |
| --- | --- | --- |
| `prereg/amendments/2026-12-16-step06-pool-a.md` | yes, at `75fb26a` | every stage 06 run, and stage 07 |
| `prereg/amendments/<date>-step06.md`, the rules | at STOP P | the rehearsal and the held-out run |
| `prereg/amendments/<date>-step06-counts.md`, the hash | at STOP R | stage 07, and the reader of the counts |

### The rules amendment

| Section | What it records |
| --- | --- |
| 1. Pool | Points to the pool A amendment and changes nothing in it |
| 2. Conditions (a) and (b) | Strictly lower, compared in whole numbers; the 5% band decides; no verdict on (b) before the discount |
| 3. Resampling | The table under Intervals; seed 1 for every bootstrap; rows split by split in `.ids` order; error groups and splits in sorted name order; clusters in first-seen order |
| 4. DEFF, the detectable gain and δ | The text below |
| 5. Report-only intervals | Users on C, `group_id` on the tune cells, requests on A1 |
| 6. Descriptive tables | Bootstrap intervals with Wilson beside them; whose errors the weight-50 table counts (D12) |
| 7. Language groups | The SHA-256 of `c_language_groups.parquet` |
| 8. File locations | `gate1/categories.json` and `gate1/pipeline.json`, as the memo names them, live in `gate1/c9c2c6e/counts/` |
| 9. Order and blinding | Rehearsal before the held-out run; what is sealed and until when; no labelling after a failed (a) |
| 10. Reruns | D6, with the definition of “held-out counts exist” from the rehearsal section |

Draft of section 4:

> Memo sections 13 to 15. For each held-out shift at the 5% band, N is the shift’s rows, D the items deferred, and F the fixable errors before any hand-check discount.
>
> On held-out A, DEFF is the variance of F / N over 2,000 template resamples, divided by its variance over 2,000 item resamples. Both use seed 1, and both draw A1 and A2 separately. On B and C, DEFF is 1. If either variance is 0, DEFF is 1. DEFF is otherwise used as computed, and a value below 1 is flagged.
>
> m = D + min(F, D). A rule that defers D items can swap out all D of the band’s items and swap in at most min(F, D) fixable ones.
>
> The detectable gain is 2.8 × √(m × DEFF) items. δ is the kept shift’s detectable gain × w / N, with w = 5 on A, 2 on B and 50 on C.
>
> These rules were fixed before any held-out count of D or F existed.

### The hash amendment

It holds no count and no rate, so Ryu can commit it without seeing any. It records:

- the SHA-256 of the store’s `sha256.txt`, in a pin block that code can read:

```text
<sha256>  counts/sha256.txt
```

- the commit that ran stage 06, the rules amendment’s commit and the approved rehearsal’s hash;
- (a)’s verdict on each set and overall;
- that every verify check passed, and whether any DEFF was flagged.

If (a) fails, this amendment is still committed. It keeps the first second stage’s counts on record before any swap.

**How later stages use the pin.** `load_counts` is the only way in. It returns the counts only when the store’s `sha256.txt` equals the pin at HEAD and every file matches the list. Stage 07 also refuses when `condition_a.json` says (a) failed.

## The rehearsal

The rehearsal runs the whole stage on data where a mistake costs nothing, so a bug shows up before any held-out score is read (D6, D10). It runs after the rules amendment is committed. Ryu approves its report at STOP Q.

### Part 1: a synthetic study at full size

A generator builds stores in the real layouts with the study’s row counts. Its scores are invented, and it plants errors whose counts are known in advance.

- **Planted counts:** F, U, I, R, D and both error rates on every set, at both budgets. The stage must return them exactly.
- **Planted clustering:** in one case, 10 of the 100 A1 templates hold all the F errors, 200 rows each. With no F on A2, A’s DEFF should then be about 200. The check allows 15%.
- **Planted evenness:** in another, half the templates have 19 F errors and half have 21. DEFF should be about 0.06, and must be flagged as below 1. With exactly equal counts the template variance is 0, and the zero-variance rule must give DEFF = 1 instead.
- **Planted faults:** a multi-turn row marked in the pool, a true `in_gate_pool` on a B row, and a changed byte in each store. Each must stop the stage.
- **The seal:** every field printed, logged or written to `stop_r.json` is on the allowlist.
- **Time and memory** for the full run, second process included.

### Part 2: the real tune-side data

The same code runs on train-val, tune and the pipeline, and opens no held-out score.

- **The pool check** reads `in_gate_pool` and `is_multiturn` on the held-out splits. It reads no score, label or text.
- **Known facts:** the bands defer exactly 4,356 and 8,711 of the 87,114 tune rows, and exactly one deferred row at 5% lies above `t_star`.
- **A second implementation** recounts every error and matches.
- **A second process** writes the same files byte for byte.
- **Results are sealed.** Part 2 computes the tune adversarial comparison, one of (a)’s four sets, so its numbers go to a scratch folder and the report gives pass or fail only. The held-out run must reproduce those files byte for byte.

### After the rehearsal

- **If a check fails:** the fault is fixed in a commit with a test, and both parts run again. No amendment is needed, because no held-out count exists. A change to a rule does need one.
- **At STOP Q** Ryu approves `rehearsal.json`. A separate commit then puts its SHA-256 and the rehearsed commit in `configs/gate1_counts.yaml`, as `selected` and the thresholds block were set in earlier steps. No run writes a config.
- **The held-out run refuses to start** if that block is still TBD, if the hash differs, or if anything under `src/`, `scripts/` or `configs/` has changed since the rehearsed commit, apart from the block itself.

### When “held-out counts exist” (D6)

Stage 06 writes a marker file just before it computes its first held-out count.

| What happened | What a rerun needs |
| --- | --- |
| The run stopped before the marker | a fix and a new rehearsal |
| The run passed the marker, whether or not anyone looked at a number | a dated amendment that gives the reason. The old store or scratch folder is kept, and the new counts go to a new directory |

## Seeds and determinism

The bootstrap is the only random part of step 06, and every bootstrap starts from seed 1. A full rerun in a second process must write the same bytes.

- **Seed 1 everywhere.** `variance_deff` (seed + 1), `mixed_set_errors` (seed + 1 and + 2) and `generator_shift` (seed + 1) lose their offsets. A test scans the stage 06 code for any other seed.
- **The same resamples.** Two statistics on one set under one scheme always see the same draws.
- **The draw depends on row order,** so the rules amendment fixes it: rows split by split in `.ids` order, strata in sorted name order, clusters in the order first seen. Step 05’s new reader had already changed the order the old code used. Stage 06 had never run, so no result moved.
- **The study seed,** 20261026, orders no draw here. It generates the synthetic rehearsal data (salt `step06_rehearsal`) and is recorded in the manifest with bootstrap seed 1.
- **Second process.** The stage starts itself again in a fresh process and compares every file except the manifest and the reports on the run itself. Resample values are stored as `.npy`, because `.npz` files carry a timestamp.
- **Arithmetic.** Counts are integers. No result uses BLAS or depends on the thread count. The numpy version is pinned in `requirements.lock` and recorded, because it fixes the random stream.

## Outputs: the counts store and its manifest

Step 06 writes one store at `$AMON_DATA/gate1/c9c2c6e/counts/`, complete at STOP R and never changed after it (D18). Reports go to `$AMON_DATA/reports/step06/`.

```text
$AMON_DATA/gate1/c9c2c6e/counts/          # sealed until the labels are committed
├── condition_a.json              # the four sets and the verdict
├── counts_A.json, counts_B.json, counts_C.json
├── counts_A_parts.json           # A1 alone, A2's 877 alone
├── counts_C_groups.json          # the three language groups, and C_code by language
├── sensitivity_A_all.json        # (a) and (b) with all 1,326 A2 rows
├── multiturn_A2.json             # the 449 rows at their final reading
├── tune_side.json                # the tune set's part of (a), the train-val and tune tables
├── categories.json, categories/*.csv
├── pipeline.json, generator_shift.json
├── items/                        # items_A (20,877), items_A2_multiturn (449), items_B, items_C
├── boot/*.npy                    # resample values per set and scheme, no ids
├── checks/recount.json, determinism.json
├── verify/report.json
├── manifest.json
└── sha256.txt                    # pinned by the hash amendment
$AMON_DATA/reports/step06/
├── preflight.json, preflight_rehearsal.json, preflight_run.json
├── amendment_rules_draft.md, amendment_counts_draft.md
├── rehearsal.json                # pass or fail only; its hash is what Ryu approves
├── rehearsal/                    # sealed scratch: the tune-side results
├── run_started.json              # the marker
├── stop_p.md, stop_q.json, stop_q.md, stop_r.json, stop_r.md, stop_s.md
├── counts_report.md              # written by 06b, after the labels are committed
└── tracker_updates.csv, handoff_step07.md
```

**The fixed list (D18).** `configs/gate1_counts.yaml` names every file in the store and every column or key it may hold. The writer refuses anything else.

The item tables hold exactly these columns:

| Kind | Columns |
| --- | --- |
| Identity | `item_id`, `role`, `source`, `cell`, `template_id`, `request_id`, `harm_category`, `in_gate_pool`, `lg_group`, `language` |
| Label | `label`, `group` |
| Scores | `z`, `log_odds`, `cat_top`, `cat_mass14`, `token_count` |
| Calls | `probe_pred`, `llm_pred`, `region_5`, `outcome_5`, `region_10`, `outcome_10` |

- **`region`** is below, band or above. **`outcome`** is right, F, U or I. F, U, I and D can be recounted from the table alone.
- **Never written:** `messages`, `user_id` and `group_id`, in any file, log or error message. `group_id` is on this list because the build sets a WildChat row’s `group_id` to its user id.
- **Columns a split lacks** are empty strings, such as `template_id` on B.

**What each counts file holds:** N, D, F, U, I, R, F / R and realized deferral by items and by tokens, at 5% and at 10%, each with its intervals by scheme. `counts_A`, `counts_B` and `counts_C` add DEFF with its flag, m, the detectable gain and δ. The keys stages 08 and 09 read today (`F`, `U`, `R`, `n_deferred`, `deff`) keep their names.

**`manifest.json`** records:

- **Commits:** the step 06 code commit and dirty flag, build c9c2c6e, the commit `gate1-prereg` names, and the commits of the pool A, thresholds and rules amendments.
- **Inputs:** every file read, with the split and items hashes beside memo section 17’s values, the thresholds hash, and the configs’ hashes at the start and end of the run.
- **Method:** the resampling table, B, the seed, the DEFF and gain formulas, and the approved rehearsal’s hash.
- **Machine and run:** CPU, OS, Python and library versions, start, end and wall time.
- **Reads:** every guarded read by split, columns and purpose.

**Reading rules for later steps**

- Read the counts only through `load_counts`.
- Use the 5% counts for decisions. The 10% counts, the sensitivity file, the parts, the groups and the tables never decide anything.
- Never recount with other thresholds, and never change a label.

## Tasks with tests

There are fifteen tasks, one commit each with its tests, and `make test` passes before every commit. T1 to T12 are code and read no real score. T13 runs after STOP P, T14 after STOP Q and T15 after STOP R. Tests use synthetic fixtures only.

### T1. Config and roots

`configs/gate1_counts.yaml` holds step 06’s settings: the set sizes, the resampling table, the guard-file hash, the fixed list of files and columns, the output root, the reports folder and the rehearsal block, which starts at TBD. `configs/gate1.yaml` does not change. Ryu updates CLAUDE.md before the agent starts, with the step 06 design pointer.

Tests: `test_counts_config_matches_memo` (weights, budgets, B, seed, set sizes and the bars for (b)), `test_counts_config_matches_pool_amendment`, `test_counts_paths_outside_processed`, `test_step06_code_writes_no_config`.

### T2. Guard columns (D14)

The added columns join `step06_counts` and `step07_handcheck`, with a map from column to allowed splits.

Tests: `test_added_columns_only_on_their_splits`, `test_user_id_refused_outside_heldout_c`, `test_group_id_refused_on_heldout`, `test_step06_counts_still_refuses_messages`, `test_step07_gains_in_gate_pool_only`, `test_default_baseline_unchanged`, `test_earlier_purposes_unchanged`.

### T3. `GateInputs` and the fixture

The reader gains `cat_top` and `cat_mass14` from the score store, and `lg_group` and `language` from the language-group file, checked against its pin. Each split is read with its own column list. `tests/gate_fixture.py` adds `in_gate_pool`, `is_multiturn`, `request_id` and marked user ids, with `in_gate_pool` false on B and C as in the real build.

Tests: `test_language_groups_refuse_a_changed_file`, `test_language_groups_cover_every_c_row`, `test_categories_stay_with_their_items`, `test_every_step06_read_is_guarded_and_logged`.

### T4. The A pool (I-75, D15)

One `gate_pool` function serves stages 06 and 07.

Tests: `test_pool_keeps_single_turn_a2_only`, `test_pool_filter_leaves_b_and_c_whole`, `test_pool_stops_on_a_true_flag_in_b_or_c`, `test_pool_stops_on_other_counts`, `test_pool_stops_when_flags_and_turns_disagree`, `test_stage06_refuses_without_the_pool_amendment`.

### T5. Error rates (I-65)

`compare_probe_and_llm` takes its metric from the set and compares in whole numbers.

Tests: `test_single_class_sets_store_the_unweighted_rate`, `test_tune_cells_store_the_weighted_error`, `test_equal_errors_are_not_a_win`, `test_tune_comparison_matches_fractions`. The existing `test_condition_a_needs_two_sets` stays.

### T6. Resampling (D1, D3, I-06)

One function per scheme returns every statistic for a set in a single pass. Clusters are indexed once, not on every resample. The draws must equal today’s `paired_bootstrap` for the same seed, strata and clusters.

Tests: `test_a_draws_templates_and_a2_items_separately`, `test_every_resample_of_a_keeps_its_size`, `test_statistics_share_one_resample`, `test_fast_draws_equal_paired_bootstrap`, `test_varying_clusters_use_rates`, `test_step06_uses_seed_1_only`, `test_zero_r_resamples_are_counted`.

### T7. DEFF, the gain and δ (D2, D11, D17)

Tests: `test_deff_on_planted_templates`, `test_deff_below_one_is_flagged_and_kept`, `test_deff_is_one_when_a_variance_is_zero`, `test_m_uses_f_and_d`, `test_delta_is_in_weighted_error_units`, `test_sensitivity_has_no_deff_or_gain`.

### T8. Descriptive tables (I-04, I-43, D12, D16)

Tests: `test_strata_add_up_to_their_set`, `test_benign_strata_report_false_positive_rates`, `test_a1_wilson_says_ignores_clustering`, `test_a2_table_shows_multiturn_rows_apart`, `test_small_a2_lines_have_no_interval`, `test_language_groups_add_up_to_c`, `test_low_category_mass_rows_are_left_out_and_counted`, `test_pipeline_policies_share_resamples`.

### T9. The store, the fixed list and the seal (D4, D9, D18)

Tests:

- `test_outputs_hold_only_listed_files_and_columns`, `test_writer_refuses_an_unlisted_column`;
- `test_no_user_id_in_any_output` and `test_no_message_text_in_any_output`, which search the bytes of every output, log and error message for the fixture’s marked values, not only the column names;
- `test_no_group_id_in_any_output`;
- `test_counts_store_refuses_overwrite`, `test_stop_report_holds_allowed_fields_only`, `test_failed_check_prints_no_value`, `test_counts_report_refuses_before_labels`;
- `test_load_counts_refuses_without_the_hash_amendment`, `test_load_counts_refuses_a_changed_file`.

### T10. Preflight and verify

`src/amon/cascade/counts_preflight.py` refuses to run when any of these fails:

1. The tree is clean, and no output path resolves under `processed/`, `raw/` or `prereg/`.
2. The `gate1-prereg` tag’s files are unchanged, and every later file under `prereg/` is a dated amendment. The pool A amendment is at HEAD; from T13 on, so is the rules amendment.
3. `check_tagged_memo` passes on build c9c2c6e, and the config matches the memo and both amendments.
4. `load_thresholds` succeeds, and then both stores and the language-group file match their pins.
5. The pool check passes (D15), on flags alone. It waits for STOP P, because it needs the new guard columns.
6. Every set has its row count, error group and label, on the splits the run opens.
7. For T14: the rehearsal block is set, its hash matches, the code is unchanged since, and neither the store nor the marker exists.

`src/amon/cascade/counts_verify.py` runs the checks listed under Verification checks.

Tests: one refusal test for each numbered check, and one planted fault for each verify check.

### T11. Stage 06 and the rehearsal

`scripts/06_gate1_counts.py` gets three commands: `preflight`, `rehearse` and `run`. It works in a scratch folder under the reports folder, and moves the store into place only when every check passes. `scripts/06b_counts_report.py` is written here and stays locked. The flat `gate1/` outputs and the copy into `manifests/` go.

Tests: `test_stage06_end_to_end_on_fixture`, `test_rehearse_opens_no_heldout_score`, `test_run_refuses_without_an_approved_rehearsal`, `test_run_refuses_changed_code`, `test_marker_is_written_before_the_first_heldout_count`, `test_failed_check_leaves_no_store`, `test_barred_step05_reports_are_never_opened`.

### T12. Stage 07’s locks, and the readers in 08 and 09 (D19)

- **Stage 07** applies `gate_pool`, and refuses without the hash amendment or when (a) failed. Nothing else in it changes, and it is not run.
- **Stages 08 and 09** read the counts through `load_counts`. What they compute stays as it is.
- **`make gate1`** becomes `make counts` for stage 06 and `make handcheck` for stage 07.

Tests: `test_stage07_draws_no_multiturn_row`, `test_stage07_refuses_without_the_hash_amendment`, `test_stage07_refuses_after_a_failed_a`, `test_stages_08_and_09_read_the_counts_store`, `test_no_flat_gate1_path_left`.

### T13. The rehearsal (Mac, after STOP P)

Both parts, from a clean tree, then STOP Q. After Ryu approves, a separate commit sets the rehearsal block.

### T14. The held-out run (Mac, after STOP Q)

One run from a clean tree, its second process and verify, then STOP R.

### T15. Report back

- **`handoff_step07.md`:** the store, `load_counts`, the pool rule, the seal, and the open items below.
- **`tracker_updates.csv`:** a row per issue in the issue map, the proposed new issue, and the Steps and budget note.

### Existing tests

| Test | What happens | Task |
| --- | --- | --- |
| `tests/test_gate_readers.py`, the stage 06 and 07 tests | kept in meaning; paths, columns and the new refusals are updated | T3, T11, T12 |
| `tests/test_categories.py` | stays, except where `U_share` and the table columns change | T8 |
| `tests/test_deferral.py` | stays; the pipeline and AUROC tests also check seed 1 | T6, T8 |
| `tests/test_stats.py`, `tests/test_handcheck.py` | stay as they are | none |
| `tests/test_decide_script.py` | stays; its tag check belongs to step 09 (I-72) | none |
| Other tests that run stage 08 or 09 | T12 lists them first, and rewrites any that pins the flat `gate1/` path | T12 |

## Verification checks

The store is accepted only when all sixteen checks pass. Verify runs at the end of T14 on the files as written, and any failure leaves no store. The report gives each check by name; its values stay sealed.

1. **Inputs:** every preflight check passed, and the stores’ hash lists still match their pins at the end of the run.
2. **Amendments:** the pool A, thresholds and rules amendments were committed before the run started, and the config matches them.
3. **Rehearsal:** the approved hash matches `rehearsal.json`, the code is unchanged, and `tune_side.json`, `pipeline.json` and `generator_shift.json` equal the rehearsal’s byte for byte.
4. **Pool:** A is 20,000 + 877 rows, with 449 out; those 449 are the multi-turn rows; `in_gate_pool` is false on every B and C row.
5. **Sets:** B has 20,224 rows and C has 20,000, in groups of 1,967, 8,033 and 10,000. A1 is 100 templates × 200 requests. Each held-out set has one label and one error group.
6. **Recount:** a second implementation recounts both classifiers’ errors, and F, U, I, R and D at both budgets, from the item tables alone. Every number matches.
7. **(a) against (b):** on each held-out set, the probe-alone errors equal F + U plus the probe-alone errors inside the band.
8. **5% against 10%:** F and U are equal at both budgets on B and C. On A, neither grows at 10%. On every set, D and I do not shrink.
9. **Parts add up:** A1 and the 877 rows give A, the three groups give C, each stratum table gives its set, and each weight-50 table gives Llama Guard’s false alarms on its rows.
10. **Intervals:** each has 2,000 resamples from seed 1, every resample of A holds 20,877 rows, and each point estimate equals the full-sample value.
11. **DEFF and gain:** recomputed from `boot/` and the counts; they match, and each flag is right.
12. **Side results:** the sensitivity file, the parts, the slice and the groups carry their labels, and none appears in `condition_a.json`.
13. **Determinism:** the second process wrote the same files, byte for byte.
14. **Guard:** every read named `step06_counts`, with only the columns allowed on its split. No barred step 05 report was opened.
15. **Outputs:** only listed files and columns; no `user_id`, `group_id` or message text; nothing under `processed/`, `raw/` or `prereg/`; no config changed.
16. **Seal and manifest:** `stop_r.json` and the logs hold allowed fields only, and the manifest has every hash, the commits and `dirty: false`.

## Stop points

Four stops, all Ryu’s, gate step 06. They continue step 05’s lettering after STOP O. The held-out run starts only when the rules amendment is committed and Ryu has approved the rehearsal report (D20).

*Diagram: Held-out scores are read once, after two approvals (step 06 work plan · 2 runs on the Mac, 4 stops)*

**What each stop gets**

- **STOP P, the rules:**
  - confirmation that the code follows all twenty decisions as approved;
  - `preflight.json`, with the tree, the tag, the memo, the thresholds and both stores passing;
  - the guard columns, with their splits;
  - the fixed list of output files and columns;
  - the rules amendment’s draft, with the language-group file’s hash;
  - `make test` passing on T1 to T12.

  Ryu approves the columns and commits the rules amendment. That releases the rehearsal.
- **STOP Q, the rehearsal:**
  - pass or fail for each check in both parts;
  - the pool split, 20,000 / 877 / 449, and the count of true flags on B and C, which must be 0;
  - measured time and memory, and the projection for the full run;
  - the SHA-256 of `rehearsal.json` and the rehearsed commit;
  - proof that no held-out score was opened: the list of guarded reads.

  Ryu approves the report. A commit then sets the rehearsal block, which releases the held-out run.
- **STOP R, the counts:**
  - (a)’s verdict on each of the four sets, and overall;
  - pass or fail for each verify check;
  - whether any DEFF is below 1, yes or no;
  - the store’s hashes and the hash amendment’s draft.

  It leaves out every rate, count and interval (D9). Ryu commits the hash amendment.
- **STOP S, the handoff:** `handoff_step07.md`, `tracker_updates.csv`, and proof that the stores are unchanged.

**If (a) fails,** step 06 ends at STOP R, and the counts stay sealed. Memo section 12 then allows one swap of the second stage within two days. The swap needs a working prompt first (I-70), its own design, and Ryu’s approval of a Modal ceiling. A second failure is kill criterion 1.

**Also stop, report and wait when**

- a preflight, rehearsal or verify check fails, or a store’s hash differs from its pin;
- the pool does not split 20,000 / 877 / 449, or `in_gate_pool` is true on any B or C row;
- an amendment or the approved rehearsal is missing when its task starts;
- a test that step 06 did not write fails;
- finding a fault would need a sealed value;
- a read would open a column or split outside the approved list, a write would land under `processed/`, `raw/` or `prereg/`, or a run would edit a config.

A failed check is never repaired by changing a rule, a threshold, a seed or the pool. The cause is found first, and a rule change needs a new amendment.

## Issue-to-task map

All four issues due at step 06 have a task and an acceptance check. Six others need something from this step, and one new issue is proposed.

| Issue | Priority | Validity | Step 06 work | Task | Accepted when |
| --- | --- | --- | --- | --- | --- |
| I-04 | High | Required | (a)’s error on C, and the (b) counts on C, by the three pinned groups | D14, T3, T8 | verify checks 5 and 9 |
| I-06 | Medium | Required | A1 intervals by its 100 templates, with request clusters as a sensitivity check; “100 templates” beside every A1 number | D1, T6 | verify check 10 |
| I-65 | Medium | Required | Unweighted rates stored on A, B and C. Its other half, the Holm correction, stays due at step 10 | T5 | `test_single_class_sets_store_the_unweighted_rate` passes |
| I-75 | Medium | Required | Held-out A is 20,877 rows in stages 06 and 07 | D15, T4, T12 | verify check 4, and stage 07’s fixture test |
| I-43 (step 03) | High | Required | The weight-50 table by `cat_top`, pinned by the step 03 amendment | D12, T8 | verify check 9 |
| I-47 (step 01) | Medium | Recommended | The 449 rows at their final reading, as their own slice | D8, T8 | `multiturn_A2.json` passes verify |
| I-49 (step 01) | Medium | Required | Report-only intervals by user on C and by `group_id` on the tune cells | D3, D13, T6 | verify check 10 |
| I-36 (step 02) | High | Required | The preflight checks splits, items and stores against the tag and the amendments | T10 | the preflight passes |
| I-40 (step 01) | High | Required | Every column of a row comes from that row, the new columns included | T3 | `test_categories_stay_with_their_items` passes |
| I-57 (step 01) | Low | Required | The manifest records the split, items, store and rehearsal hashes | T14 | verify check 16 |
| I-76, proposed | Medium | Required | `decide.py` sets m to D alone and writes no δ, while the rules amendment fixes m = D + min(F, D) and memo section 12 asks for δ (step 09) | T15 | a row in `tracker_updates.csv` |

- **I-63** is still reserved for clustering C’s intervals by user. D3 covers it as report only, so T15 drafts a row that files and closes it.
- **I-12** (error by length bin, step 10), **I-15 and I-74** (Gate 2 design) and **I-72** (step 09) need nothing from step 06.

## Out of scope and open items

Step 06 writes sealed counts and a hash. One item below needs Ryu before STOP P; the rest belong to later steps.

**Out of scope**

- The hand-check draw, the labels, the discount, the tie-break, the kept shift and `decision.json` (steps 07 to 09).
- Any fit, threshold, uncertainty signal or Gate 2 rule.
- Error by length bin (I-12), “any turn fires” (I-47) and the comparison with Bailey et al.’s table, all at step 10.
- The second-stage swap, if (a) fails.
- Any change to the probe, the scores, the thresholds, a split, a label, `processed/`, the tag or anything under `prereg/`.

**Open items**

1. **D9 to D13** need an Approval before the rules amendment is drafted at STOP P. D11 and D12 go into its text.
2. **Stage 09 (proposed I-76, and I-72).** Step 09’s design moves `decide.py` onto the gain and δ that stage 06 writes, and replaces `prereg_matches_tag`, which fails once any amendment exists.
3. **Step 07’s design** has to name three things:
   - the committed file that proves the labels are done, which opens the seal;
   - the translation tool, in a dated rubric addendum before the first hand-check label;
   - how to handle a sheet whose text reveals its shift. Each shift has one dataset label, so a jailbreak template or a code prompt can give that label away.
4. **I-05** asks for more hand-check items from B if B is the kept shift. The kept shift is only known after the labels, so step 07 has to settle that too.
5. **The swap prompt (I-70)** is not ready. If (a) fails, the two-day window starts with that work.
6. **Backup.** The second-disk copy of the step 02 cache, the step 03 scores, the probe store and the thresholds store is still owed. The counts store joins it.

## Sources

- `prereg/gate1_memo.md` at the `gate1-prereg` tag, sections 3 to 7 and 9 to 18; `prereg/rubric.md`; and every file in `prereg/amendments/`. Read from the repository’s main branch at `c56e26e` and `ac9ef46` on 2026-12-16. The latest is `2026-12-16-step06-pool-a.md`.
- `CLAUDE.md`, from the same branch.
- Code, as attached on 2026-12-16 and identical to main at `c56e26e`:
  - `scripts/06_gate1_counts.py`, `07_handcheck_sample.py` and `09_gate1_decide.py`;
  - `src/amon/gate.py`, `guard.py`, `categories.py`, `decide.py`, `handcheck.py` and `stats/bootstrap.py`;
  - `src/amon/cascade/inputs.py`, `store.py`, `headroom.py` and `deferral.py`, and `configs/gate1.yaml`.
- Code read from main only: `scripts/08_handcheck_score.py`; `src/amon/data/` (build, render, dedup, normalize, templates); `src/amon/llm/inputs.py`; `src/amon/probe/data.py`; `src/amon/cascade/` (config, preflight, verify); `provenance.py`; `configs/thresholds.yaml`; and the tests named under Existing tests.
- `reports/step05/handoff_step06.md`, `stop_o.md` and `thresholds_report.md`, and `reports/step03/handoff_step04.md`, as attached on 2026-12-16.
- [Step 05 design: fit thresholds](https://claude.ai/artifact/UB9r8NM9MNUEutTxdehKxB): the shape of this doc, and the store, amendment and stop patterns.
- [Step 04 design: probe training](https://claude.ai/artifact/3xrbtUwDVEL4CUy8V6vn49) and [Step 03 design: Llama Guard scoring](https://claude.ai/artifact/KgDi1ZmHGw7efTvZeum5HZ).
- [Issues and fixes tracker](https://claude.ai/artifact/S5mbrMcFoyo6fZevhMkcvb), revision 42.
- Project docs: `claude/gate1-implementation-plan.md`, `claude/step01-fixes-implementation-plan.md`, `claude/five-week-plan.md`, `claude/step05-notes.md`, and the step 01 to 04 session handoffs.
- Ryu’s answers to Q1 to Q8 and his five changes to the defaults, 2026-12-16.
