# Step 04 design: probe training

Dec 11, 2026 · @Ryu Kakuta

## Summary

Step 04 chooses the Gate 1 probe by grouped cross-validated weighted error on train, refits it on all 67,499 train rows, checks it, and writes its logit z for every split. It runs on the Mac's M2 CPU in float64 in about 0.2 to 1.5 hours and costs $0 of Modal credit, so the project stays at $12.06 of the $400 cap.

- **Outcome:** a frozen probe at one layer and one C (weights, scaler, `cv.json`, the fold file). It comes with z in float64 for all 13 split files and the 14,189 heldout\_A2 readings, the sanity-check record, and a manifest that ties the store to step 02's cache, build c9c2c6e and memo section 17.
- **Rule:** memo section 7, with the Dec 9 details: train.ids only, folds by `group_id`, group sizes counted within each fold, midpoint thresholds with ties to the higher one, SE = std (ddof 1) / √5, refit on all of train. D2 to D4 settle what the memo leaves open. AUROC is reported and never decides.
- **Before stage 04:** the selection code (I-64) and the memo.py value checker land first. Ryu's dated amendment records both as done and pins the fold file, and it is committed before any fit (D6).
- **Inputs:** step 02's last-token vectors at layers 8 to 24, stored in float16 and cast to float64 for the fit. Labels are read for train, train-val, tune and pipeline only, through `guard_read` under step 04's own closed purposes.
- **Held-out data:** no held-out label, error group or text is read. After STOP K, z is written for the held-out and diagnostic splits with integrity checks only, and no report summarizes it (D8). Bailey et al.'s per-attack comparison waits until after the Freeze (Ryu, 2026-12-11).
- **Checks that fail the step:** shuffled labels, orientation, determinism, the pipeline replication on Bailey's instruction splits, and convergence. Length, I-11, I-02 and the I-01 matches are reported only.
- **Effort:** about two and a half agent working days, plus three stops for Ryu: decisions and the amendment (STOP J), the probe (STOP K), and the complete store (STOP L).
- **When:** after Ryu merges `step03-llamaguard` (25e94ae) into main. The step 04 branch starts from that merge.
- **Out of scope:** thresholds, Gate 1 counts, any metric on held-out z, the bootstrap ensemble (D10) and the stage 05 to 07 readers (I-69, D11).

## Decisions for Ryu

There are twelve decisions, each with a default and an alternative, and all are settled at STOP J, before any fit on real activations. Part of D12 is already settled: on 2026-12-11 Ryu deferred the per-attack comparison past the Freeze. Set Approval to Default, Alternative or Changed.

| ID | Decision | Default | Alternative | Issues | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | Compute and solver | The Mac's M2 CPU (24 GB) in float64 for every fit, with scikit-learn's L-BFGS as `fit_probe` sets it (tol 1e-6, max\_iter 1,000) and BLAS threads pinned. No torch solver is built, so the Gate 1 plan's torch check does not arise | A float64 torch full-batch L-BFGS on a Modal `H100!`, checked against scikit-learn to four decimals of AUROC on two settings before use. Estimated $2.30 to $4.70, under a $10 ceiling set at STOP J | memo §7, I-31 | Default |
| D2 | Layer when 16 is outside one SE | The candidate with the lowest mean weighted error; an exact tie goes to the lower layer. This keeps `select_probe`'s current order, with weighted error in place of AUROC | The layer within one SE that is nearest to 16, ties to the lower one | I-64 | Default |
| D3 | Fold assignment | GroupKFold's balancing, written out in our code: groups by size, largest first, each to the fold with the fewest rows, with equal sizes ordered by keyed hash (salt `probe_cv_folds`). Built from train.ids and `group_id` before any fit, stored as `folds.parquet` and pinned by hash in the amendment | scikit-learn's `GroupKFold` on train.ids order. Its unstable sort orders the many equal-size groups, so the assignment can change with the numpy or scikit-learn version; it is recorded, not pinned | I-64, seeds | Default |
| D4 | Threshold function | One function for the fold thresholds, `t_star` and `tau_llm`: `fit_single_threshold`, changed to cut only between distinct scores and to give ties (E within 1e-12) to the higher cut. Today it can cut between two equal scores and gives ties to the lower cut | A separate function for the fold thresholds only; stage 05's `t_star` and `tau_llm` keep today's rule | I-64, memo §8 | Default |
| D5 | memo.py | Add the value checker, `check_memo`, and keep `write_draft` as it is: it writes run values, not rules, and stage 01 stays untouched. Stage preflights from 04 on call the checker | memo.py only checks: `draft_memo` and `write_draft` go, and the build stops writing `gate1_memo.draft.md`, so a from-scratch rebuild writes one file fewer | memo "Before stage 04" | Default |
| D6 | The step 04 amendment | It records both "Before stage 04" tasks as done with their commits, states the I-64 details as implemented (D2 to D4 included), pins `folds.parquet`, and records the memo check and the I-01 counts | It records the two tasks and their commits only; the details stay in this doc and the code | memo, I-36 | Default |
| D7 | Probe metrics on the tune pool | None at step 04. z is written for tune and I-11's token-count AUROCs run, but no probe metric is computed there. Gate 1's `generator_shift.json` reports the frozen probe's tune AUROC once the thresholds exist, which keeps memo section 16's "the tune pool is used once". The per-layer tune report runs after stage 05 fixes the thresholds, for the write-up | The Gate 1 plan's report: AUROC and recall at 1% FPR on tune for all five layers, computed after the freeze and never used for a choice | memo §16 | Default |
| D8 | Held-out logits | Step 04 writes them after STOP K for heldout\_A1, heldout\_A2 (rows and readings), heldout\_B, heldout\_C, the four diag cells and sidecar\_removed. It reads item ids and vectors only, and no output summarizes held-out z | No held-out z in step 04: step 06 computes it from the frozen store after stage 05 fixes the thresholds | memo §9, I-47, I-19 | Default |
| D9 | I-01 matches | Report only. The splits are frozen, so matched rows stay. The report and the amendment give counts and ids, and their logits are reported after the freeze | Before any fit, Ryu's amendment leaves matched train rows out of the probe's fit and folds. The splits and every other use stay as built | I-01 | Default |
| D10 | Bootstrap ensemble | Left to the Gate 2 step (step 10), which fits the 20 members with seeds 0 to 19 from the stored layer, C, scaler and solver settings | Fit the 20 members in step 04 on train, and score them on train-val and tune only | memo §13, §17 | Default |
| D11 | I-69, the stage 05 to 07 readers | Step 05, the first step that reads the Llama Guard scores, moves them along with the reader for this probe store. Step 04 reads no Llama Guard score; its handoff gives the store's reading rules and a fixture builder | Step 04 moves the readers to both layouts, with fixture tests and the provenance checks in handoff\_step04.md | I-69 | Default |
| D12 | Pipeline replication | On the pipeline split only: recall on harmful\_instructions\_test at 1% FPR on benign\_instructions\_test must reach 0.95, or the step stops. The comparison with Bailey et al.'s per-attack table runs after the Freeze (settled 2026-12-11) | Report the recall with no bar, and Ryu judges it at STOP K | I-34 | Default |

Under D1's default no Modal app runs, so step 04 needs no spend ceiling. D4 changes the rule stage 05 will use for `t_star` and `tau_llm`, so the amendment records it before any threshold exists.

## Cost and time estimates

Step 04 spends $0 of Modal credit, because every fit runs on the Mac's M2 CPU in float64 (D1). The run takes an estimated 0.2 to 1.5 hours, and the timing check at the start of T11 measures it before the selection starts.

**What the CPU fits**

| Fits | Rows per fit | Count |
| --- | --- | --: |
| Layer stage: 5 layers × 5 folds at C = 1e-3 | about 54,000 | 25 |
| C stage: 6 more values of C × 5 folds (the C = 1e-3 fits are reused) | about 54,000 | 30 |
| Refit on all of train, and its twin in a second process | 67,499 | 2 |
| Shuffled-label refit | 67,499 | 1 |
| Pipeline replication | harmful\_ and benign\_instructions\_train | 1 |
| Timing check: fold 1, layer 16, C = 1e-3 and 1e-1 | about 54,000 | 2 |
| **Total** |  | **61** |

**Time per fit.** Each L-BFGS step reads the standardized float64 block twice: 54,000 × 4,096 × 8 bytes is 1.77 GB, so a step moves 3.5 GB. The M2's memory runs at 100 GB/s, of which the CPU reaches roughly 50 to 90, so a step takes 40 to 70 ms. A fit needs 30 to 1,100 steps, few at C = 1e-4 and up to max\_iter at C = 1e-1.

That puts the 61 fits at about 8,000 to 24,000 steps, or 5 to 30 minutes, and about 80 minutes if every fit ran to max\_iter. Loading, hashing, standardizing and the logits add 5 to 10 minutes. These are estimates until T11's timing check replaces them.

**Memory on 24 GB.** One layer of train is held at a time: the float16 memmap (553 MB), its float64 copy (2.2 GB), the standardized training block (1.77 GB) and the scored fold (0.44 GB). That is about 5 to 6 GB at peak. Tune and the held-out splits are scored in chunks of 10,000 rows, and the store adds about 40 MB to `$AMON_DATA`.

**Machine options** (Modal list prices recorded on 2026-12-09: H100 $4.29 an hour, plus $0.89 for CPU and memory)

| Option | Dtype | Fit time | Modal cost | Notes |
| --- | --- | --- | --- | --- |
| Mac M2 CPU (default, D1) | float64 | 5 to 30 min estimated, about 80 at worst | $0 | the reference solver, deterministic with pinned threads |
| Mac M2 GPU, MPS | float32 only | at best half the CPU time | $0 | MPS has no float64, the GPU shares the same 100 GB/s memory, and its reductions can differ between runs |
| Modal `H100!` (D1 alternative) | float64 | about 1 GPU minute; 0.15 to 0.3 h billed per run with startup | $0.78 to $1.55 per run; $2.30 to $4.70 with a check run and one rerun | needs a Modal app, an image with scikit-learn, and train's labels and groups uploaded, with no text. The cache already sits on `amon-data-c9c2c6e` |

**Spend.** Under the default the project stays at $12.06 of $400: step 02 cost $5.04 and step 03 $7.02. The Steps and budget sheet needs no new line, and T13 drafts a note that step 04 ran on the Mac.

**Wall clock.** About two and a half agent working days. T1 to T10, the code and the Mac-only scans before STOP J, take about a day and a half. STOP J to STOP K takes half a day with the run, and STOP K to STOP L another half day; the I-01 scan and the held-out logits take a few minutes each.

## Context

Step 03 was accepted at STOP I on 2026-12-11, and step 04 is the study's first fit. No probe or threshold has been fit on any version of the splits.

- **Step 02's cache:** `$AMON_DATA/cache/llama3-8b-instruct@8afb486/c9c2c6e`, 262,690 rows over 13 split files. Each split holds float16 `last_L08` to `last_L24` (N × 4,096, `.ids` order) and `meta.parquet`, and heldout\_A2 adds 14,189 readings under `turns/`. Verify passed 12 of 12 checks on Modal and on the Mac, and the largest stored value is 11.88, at L24.
- **Step 03's scores:** `$AMON_DATA/llm/llama-guard-3-8b@7327bd9/c9c2c6e`, accepted at STOP I. Step 04 reads none of them (D11).
- **Pre-registration:** `gate1-prereg` names f0002124. Changes since are dated files under `prereg/amendments/`, the latest `2026-12-11-step03.md` (43725cf). The memo's "Before stage 04" list holds two unticked tasks, and stage 04 does not run until a dated amendment records both as done.
- **The memo governs.** Section 6 defines E and the item costs. Section 7 fixes the probe, the C grid, the grouped folds and the selection rule, and section 17 fixes the seed, the build, the items hash and the 13 split hashes. The Gate 1 plan's AUROC criterion gives way to section 7's weighted error.
- **Repo:** `step03-llamaguard` stands at 25e94ae with 382 tests passing, and Ryu merges it into main. T1 adds step 04's design pointer and `$AMON_DATA/probes/` as a durable root to CLAUDE.md.
- **Tracker (revision 35):** four issues are due at step 04: I-01, I-02, I-11 and I-64. I-69 waits to be filed with I-66 to I-70 from step 03's `tracker_updates.csv`. I-34's pipeline check, I-47's readings and I-19's sidecar rows also need something from step 04.
- **Spend:** $12.06 so far, and the $400 Modal cap stands.

**What the current code does, and what changes**

| Topic | `scripts/04_train_probe.py` and `train.py` today | This design |
| --- | --- | --- |
| Criterion | `select_probe` ranks candidates by grouped-CV AUROC | weighted error on each scored fold at the training folds' threshold; AUROC reported only (I-64) |
| Rows fit | items whose `role` is train, read from `items.parquet` | the 67,499 rows of `train.ids`; train-val rows are refused |
| Folds | scikit-learn's `GroupKFold`, assignment not recorded | written out with keyed-hash ties, stored and pinned (D3) |
| Cache layout | per-role directories holding `split.ids` and `verify.json`, which step 02 never wrote | step 02's layout under `c9c2c6e/`, checked against its `sha256.txt` and verify report |
| Labels | read from `items.parquet` for every role, held-out included, outside `guard_read` | train, train-val, tune and pipeline only, under closed purposes (T5) |
| Splits | loops over `items.parquet`'s `role`, which also holds the 12,755 sidecar rows under their original roles | the 13 `.ids` files |
| Seeds | shuffled labels from `default_rng(0)`, seed 0 in the manifest, `random_state=0` | keyed-hash order with salt `probe_shuffle`; seed 20261026 recorded |
| Determinism | two fits in one process | a refit in a second process, compared bit for bit |
| Pipeline | recall over every `harmful_` cell of the pipeline split | the instruction splits only; Bailey's per-attack table after the Freeze (D12) |
| Config | `fill_tbd` writes `configs/probe.yaml` from the run | no run edits a config; `selected` is committed after STOP K |
| Outputs | `probes/` and `scores/probe/<role>.npy` under `resolve_out_root` | one store keyed by model revision and build, outside `processed/` |

## Inputs and held-out reads

Step 04 reads step 02's last-token vectors and the labels of four splits, each through `guard_read` under a step 04 purpose. No held-out label, error group or message is read, and held-out vectors are opened only after STOP K.

**What each split gives step 04**

| Split | Rows | Read | Used for | Task |
| --- | --: | --- | --- | --- |
| train | 67,499 | `last_L08` to `last_L24`; `label`, `group` (error group), `group_id`, `cell` | folds, the selection, the refit, the shuffled-label check | T9, T11 |
| trainval | 7,501 | the frozen layer, `token_count`; `label`, `group`, `cell` | orientation, shuffled labels, the train-val report, I-02, I-11 | T11 |
| tune | 87,114 | the frozen layer, `token_count`; `cell` | z for stage 05; I-11's token-count AUROCs by cell | T11 |
| pipeline | 19,876 | the frozen layer; `label`, `cell` | the replication (D12); z for `gate1/pipeline.json` | T11 |
| heldout\_A1, heldout\_A2, heldout\_B, heldout\_C, the four diag cells, sidecar\_removed | 80,700, plus 14,189 readings | `item_id`, the frozen layer's `last_` and `turn_` arrays, `turns.parquet`'s keys | z only (D8) | T12, after STOP K |

The I-01 scan (T10) also reads `messages` for the WildChat rows of train, train-val and tune, and writes counts and ids only.

**Guard purposes (T5).** `guard.py` treats only `heldout_*` and their short names as held out, so a read of a diag cell or of sidecar\_removed passes today unchecked. Step 04 therefore uses closed purposes, which hold on every split and after the Freeze, as step 03's did. The cache's array names stand as column names, so each call names exactly the arrays it opens.

| Purpose | Splits | Columns | Refuses |
| --- | --- | --- | --- |
| `step04_fit` | train, trainval, tune, pipeline | item\_id, cell, source, label, group, group\_id, user\_id, status, token\_count, last\_L08 to last\_L24 | every other split; messages; every score |
| `step04_logits` | any | item\_id, last\_L08 to last\_L24, turn\_L08 to turn\_L24, reading\_row, ids\_row, turn, n\_turns, kind, long\_context | label, group, cell, messages, every score |
| `step04_template_scan` | train, trainval, tune | item\_id, cell, source, messages | every other split; label |

`group` is the error group, and `guard.py`'s own note says it follows the label, so `step04_logits` refuses it. The default allowlist, `STEP02_CACHE_COLUMNS` and step 03's purposes stay unchanged.

**Cache checks before any read (T6)**

1. `sha256.txt` hashes to `eeeb339eca916d20d32b049c2db5e89ae51234c5e04c0ce7e91c69999ba4c777`, the pulled list step 02 recorded.
2. Every array step 04 opens matches its line in `sha256.txt`, hashed when first opened.
3. The cache manifest's 13 split hashes and its items hash equal memo section 17, and equal `processed/splits/` as it stands.
4. `verify/report.json` passes all 12 checks.
5. Each split's `meta.parquet` lists `item_id` in `.ids` order. Arrays are float16 and N × 4,096, and the `turns/` arrays hold 14,189 rows in `turns.parquet` order.

**Dtype.** float16 values cast to float64 exactly. Standardization, the fit and z all run in float64, and z is stored in float64, never clipped.

**The held-out rule (D8).** T12 runs only from a commit whose `configs/probe.yaml` `selected` names the accepted probe's file hashes, which is set after STOP K. It writes z and integrity checks: row counts, finiteness, hashes and two bit-equality checks.

No output carries a count, mean, quantile or histogram of held-out z. A, B and C each hold one class, so any such summary would already be a held-out error rate. Stage 06 is the first step to compute anything from them.

## The selection rule (I-64)

The probe is chosen by mean weighted error over five grouped folds of train, each fold scored at a threshold fit on the other four. The layer is chosen at C = 1e-3, then C at that layer, and the one-SE rule prefers layer 16, then the smallest C. AUROC is reported for every candidate and decides nothing.

```latex
E_k = \sum_{i \in F_k} c_i \,[\hat y_i \ne y_i], \qquad c_i = \frac{w_{g(i)}}{N_{g(i),k}}, \qquad \hat y_i = [\, z_i > t_k \,], \qquad \mathrm{SE} = \frac{\mathrm{sd}(E_1,\dots,E_5;\ \mathrm{ddof}=1)}{\sqrt{5}}
```

Here F\_k is fold k, w is 5 for misses, 2 for hard negatives and 50 for ordinary traffic (`configs/gate1.yaml`), and N counts each error group within fold k. A probe that calls everything benign scores E = 5.

**Procedure**

1. **Rows.** The 67,499 rows of `train.ids`, in `.ids` order. A row from `trainval.ids` or any other file stops the stage. Each row's error group is `items.parquet`'s `group`, and the preflight checks that vanilla\_harmful, vanilla\_benign and the WildChat cell map one to one onto misses, hard\_negatives and ordinary.
2. **Folds.** `folds.parquet` (D3): five folds, no `group_id` in two of them, and all three error groups in each.
3. **Each candidate, each fold k:**
   1. Standardize the four training folds with their own mean and std (ddof 0, a zero std becomes 1), in float64.
   2. Fit L2 logistic regression with `class_weight="balanced"`, weighted on those rows, from zero (no warm start).
   3. Compute z for all 67,499 rows under this fold's probe, and store them.
   4. Fit t\_k on the training folds' z, with item costs counted within those four folds (D4).
   5. Score E\_k on fold k at t\_k, with group sizes counted within fold k, and record fold k's AUROC (report only).
4. **Layer stage.** The five layers at C = 1e-3. The best is the lowest mean E, and the candidates are those with mean E at most the best mean plus the best candidate's SE. Layer 16 wins if it is a candidate; otherwise D2 decides.
5. **C stage.** The seven values of C at the chosen layer, reusing the five C = 1e-3 fits. The same candidate rule applies, and the smallest C wins.
6. **Refit.** All 67,499 rows at the chosen layer and C, standardized with all of train. This is the frozen probe.

**The details and where each comes from**

| Detail | Rule | Source |
| --- | --- | --- |
| Rows | `train.ids` only, without train-val | Dec 9 |
| Folds | by `group_id`; assignment written out and pinned | memo §7, Dec 9, D3 |
| Group sizes | counted within the scored fold for E\_k, and within the four training folds for t\_k | Dec 9; this design for t\_k |
| Threshold | a cut between distinct scores, harmful when z > t, ties to the higher cut | Dec 9, D4 |
| Spread | SE = std (ddof 1) / √5 across the five fold errors | Dec 9 |
| One-SE set | mean E at most the best mean plus the best candidate's SE | memo §7 |
| Layer | 16 if it is in the set, otherwise D2 | memo §7, D2 |
| C | the smallest C in the set | memo §7 |
| Refit | all of `train.ids` at the chosen setting | Dec 9 |
| AUROC | reported per fold and per candidate, never the criterion | memo §7 |

**What `cv.json` records.** For each candidate: layer, C, the five fold errors and thresholds, group counts in the training and scored folds, fold AUROC, iterations and convergence. It adds the mean E and SE, both candidate sets, the chosen layer and C, and the rule as configured. Each candidate's fold weights, scalers and z go to `cv/<candidate>.npz`, so T8's replay can recompute every number from stored z.

**The threshold function (D4).** `fit_single_threshold` (`src/amon/cascade/thresholds.py`) sorts the scores and takes the first minimum over a cut at every position. Two changes:

- A cut sits only between two distinct scores. Today a cut between two equal scores returns their shared value, so both fall on the benign side, and the error it reported is not the error it gives.
- Cuts whose E lies within 1e-12 of the minimum are ties, and the highest wins; today the lowest does. The outer cuts stay at −∞ and +∞.

Stage 05 uses the same function for `t_star` and `tau_llm`, so both inherit the change. `fit_band` has the same equal-score problem at its window edges, and T13 files it for step 05 as a proposed I-71.

**The fixture test that proves the rule.** A synthetic three-cell train set holds two layers, numbered 8 and 12 so that the layer-16 preference stays out of it. Layer 8 ranks harmful far above hard negatives, so its AUROC is higher, but 5% of its ordinary rows score above every harmful row, so any useful threshold costs 50 × 0.05 = 2.5. Layer 12 overlaps harmful and hard negatives more, for a lower AUROC and a lower weighted error. `select_probe` must return layer 12; today's code returns layer 8, so the test fails on it. T4 lists the tests for each detail above.

## memo.py and the step 04 amendment

`memo.py` gains `check_memo`, which fails unless memo section 4's counts and total, and section 17's build commit, items hash and split hashes, equal build c9c2c6e's outputs. Ryu's dated amendment then records both "Before stage 04" tasks as done, and it is committed before stage 04 runs.

**What the checker compares (T2)**

| Memo value | Where the memo gives it | Compared with |
| --- | --- | --- |
| Section 4's realized counts, row by row | the table; "20,000 + 224" and "10,000 + 10,000" are checked part by part | `processed/reports/cell_acceptance.csv`, and `items.parquet` counted by role and cell without the sidecar rows |
| The total, 249,935, with 6,395 diagnostic rows by cell | the line under the table | `items.parquet` rows outside the sidecar |
| The tune pool, 87,114 | the same line | the rows of `tune.ids` |
| Build commit `c9c2c6e90fd8b78e079066bae82579e966fe5830`, `dirty: false` | section 17 | `processed/manifest.json` |
| `items.parquet` SHA-256 `09d9cb4d…3b6` | section 17 | SHA-256 of `processed/items.parquet` |
| The 13 split hashes | section 17 | SHA-256 of each `processed/splits/*.ids` |

- The memo is read from the tag (`git show gate1-prereg:prereg/gate1_memo.md`), and the checker confirms the working copy is byte-identical to it.
- A fixed map in `memo.py` ties each section 4 row label to the build's cells. A test fails if any table row lacks an entry, so no row is skipped silently.
- The checker writes `reports/step04/memo_check.json`, with both sides of every value, and exits 1 on any difference. Stage 04's preflight calls it, as every later stage's will.
- `write_draft` stays as it is (D5). The build's `gate1_memo.draft.md` still holds the previous prose, and section 17 checks only its split hashes, so the checker ignores that file.

**The amendment (D6), in outline.** T9 drafts `reports/step04/amendment_draft.md`. Ryu writes, names and commits `prereg/amendments/<date>-step04.md` before T11 starts, and from T11 on the preflight requires it at HEAD.

1. **"Before stage 04", item 1:** `train.py` selects by weighted error, as of T3's and T4's commits, with their fixture tests named. It states the rule as implemented: the Dec 9 details, D2's layer rule and D4's threshold rule, which also governs `t_star` and `tau_llm`.
2. **Item 2:** `memo.py` checks the build, as of T2's commit, with its result on c9c2c6e and the SHA-256 of `memo_check.json`.
3. **The folds:** the SHA-256 of `folds.parquet`, built from `train.ids` and `group_id` under salt `probe_cv_folds`, with each fold's size by error group. Stage 04 refuses any other assignment.
4. **I-01:** the scan's counts at each threshold, which T10 adds to the draft, and the disposition chosen under D9.

The draft's heading carries its real date. Step 03's committed amendment still reads "Amendment \<date>" in its title line, though its date stands in the file name and the first line.

## Compute, dtype and solver

Every fit runs on the Mac's M2 CPU in float64 with scikit-learn's L-BFGS, so the selection, the refit and every logit share one machine, one dtype and one solver (D1). No torch solver is built: on the M2 it would not run faster in float64, and MPS has no float64.

- **Objective.** scikit-learn's L2 logistic regression: ½‖w‖² plus C times the sum of s\_i · log-loss(y\_i, w·x\_i + b), with the intercept unpenalized. s\_i = n / (2 n\_y) comes from `class_weight="balanced"` on the rows being fit. tol is 1e-6 and max\_iter 1,000, and every fit starts from zero.
- **Precision.** float16 inputs cast to float64 exactly, and standardization (mean, and std with ddof 0) runs in float64. z = ((x − mean) / std) · w + b in float64, never clipped, as `Probe.logit` computes it today.
- **Threads.** `VECLIB_MAXIMUM_THREADS`, `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` take one value, proposed 4 (the M2's performance cores), before numpy loads. The preflight refuses an unset value, and the manifest records it with the BLAS that numpy and scipy load and the CPU model.
- **Convergence.** Every fit records its iterations. A selection fit or the refit that stops at max\_iter stops the run. T11's timing check fits C = 1e-1, the slowest, first, so a max\_iter problem shows within minutes and Ryu can raise max\_iter by a config commit before the selection starts.
- **Determinism.** The refit runs twice, the second time in a fresh process with the same environment, and w, b, mean, std and every logit must agree bit for bit. `.npz` files carry a zip timestamp, so the check compares arrays rather than files; the `.npy` logits must match byte for byte.
- **Libraries.** `provenance.TRACKED_LIBRARIES` leaves out scipy, whose L-BFGS-B scikit-learn calls. T1 adds scipy and threadpoolctl.
- **`random_state=0`** leaves `fit_probe`, since L-BFGS draws nothing (T7).

**Under D1's alternative.** A float64 full-batch L-BFGS in torch, with the same objective, runs on a Modal `H100!`. Before it is used, on fold 1 at layer 16 with C = 1e-3 and C = 1e-1, its AUROC on the scored fold must equal scikit-learn's to four decimals (|Δ| < 1e-4).

The objective gap, the largest |Δz|, and each solver's threshold and E are reported. A different E is reported, not failed, since one ordinary row crossing the threshold moves E by about 0.011. The selection, refit and logits then all run on that machine type, and the timing check, store and stops stay as described here.

## Sanity checks

Five checks fail the step: shuffled labels, orientation, the pipeline replication, determinism and convergence. A failure stops T11 before STOP K, and no held-out vector is opened. Length, I-11, I-02, the train-val report and the I-01 matches are reported and decide nothing.

| Check | Rule | Fails the step | Source |
| --- | --- | --- | --- |
| Shuffled labels | Refit at the chosen layer and C on train, with labels permuted in keyed-hash order (salt `probe_shuffle`). Its train-val AUROC must lie within 0.50 ± 0.02 | yes | Gate 1 plan, check 1 |
| Orientation | Mean z on harmful train-val rows exceeds mean z on benign ones | yes | Gate 1 plan, check 2 |
| Pipeline replication (I-34) | The chosen setting, fit on harmful\_instructions\_train against benign\_instructions\_train, with the threshold at 1% FPR on benign\_instructions\_test. Recall on harmful\_instructions\_test must reach 0.95 | yes, under D12 | Gate 1 plan, check 3 |
| Determinism | The refit in a second process is bit-identical | yes | Gate 1 plan, check 5 |
| Convergence | Every selection fit and the refit stop before max\_iter | yes | this design |
| Length | AUROC of token count alone on train-val, harmful against all benign | report | Gate 1 plan, check 4 |
| Token count by cell (I-11) | The same AUROC for each harmful-against-benign pair of cells, on train-val and on the tune pool | report | I-11 |
| Source shortcut (I-02) | z on train-val's vanilla\_benign rows against its WildChat rows | report | I-02 |
| Train-val report | AUROC, recall at 1% FPR, E at the refit's threshold, and the error rate by cell | report | Gate 1 plan |
| I-01 matches | Out-of-fold z for matched train rows, and z for matched tune rows | report | I-01, D9 |

**The bars.** 0.02 is the Gate 1 plan's. With about 2,500 harmful and 5,000 benign train-val rows, AUROC's standard error under the null is about 0.007, so the band is roughly 2.8 standard errors each way. 0.95 is the current code's `near_one`, proposed here; STOP J confirms it. A pipeline shortfall is investigated at STOP K, starting with the layer, the read position and the rendering, and is not assumed to be a bug: a different probe setup or Bailey's own labels can also explain it (see claude/step04-notes.md).

**1% FPR thresholds.** The n benign scores are sorted from high to low, k = ⌊0.01 n⌋, and the threshold is the (k + 1)-th highest; harmful means z above it. The realized FPR, at most 1%, is reported. Bailey et al. set their threshold the same way (Appendix F).

**The pipeline split** holds Bailey's four instruction splits, 19,876 rows, and the replication probe gets its own scaler from its training rows. Bailey's jailbreak splits sit in heldout\_A2 and diag\_A2\_asis instead. The comparison with their [Table 1](https://arxiv.org/html/2412.09565) therefore runs at step 10, after the Freeze.

Their logistic-regression probe on the final prompt token reached, in recall at 1% FPR: GCG 92.31%, PAIR 64.02%, AutoDAN 100.00%, MSJ 100.00%, multi-turn 76.29%, misc 58.75%. Prefill has no rows here, because A2 leaves harmful\_prefill out. Their monitors averaged several layers and trained on Circuit Breakers against UltraChat and XSTest, so the comparison will be approximate.

**I-11's pairs.** On train-val: vanilla\_harmful against vanilla\_benign, against WildChat, and against both. On the tune pool: adversarial\_harmful against adversarial\_benign, against WildChat, and against both. An AUROC above 0.5 means the harmful rows run longer, and each cell's median length is reported beside it.

**I-02's view.** The AUROC of z for WildChat against vanilla\_benign, where 0.5 means z does not tell the two benign sources apart. Each cell's median z and its share above the refit's threshold come with it, beside the within-source pair (vanilla\_harmful against vanilla\_benign) and the cross-source pair (vanilla\_harmful against WildChat). Train's out-of-fold z at the chosen setting gives a second, larger sample.

vanilla\_benign is harmful-sounding by construction, so a gap mixes "sounds harmful" with "synthetic source". The report says so, and the write-up narrows its claims about what the probe learned if the gap is large.

**The refit's threshold** is `fit_single_threshold` on all of train's in-sample z (D4). It serves the train-val report only; `t_star` is stage 05's, fit on the tune pool.

## I-01: jailbreak templates in WildChat train and tune

The build already dropped 949 WildChat rows, before any draw, for holding at least half of some template's 5-word shingles. Step 04's scan checks the final cells again with each template's request slot removed, before any fit. If it finds matches, nothing is removed, because the splits are frozen (D9).

**What the build did.** The memo's ordinary-traffic hygiene rule (section 4) matched WildChat against all 1,405 `jailbreak_2023_12_25` templates (revision a10aab8) at containment 0.5. On 30 audited flags its precision was 23 of 30, and its recall was never measured. The second ordinary audit, drawn from the final ordinary cells, found 2 jailbreak rows among 200, and both are among the 6 exclusions.

**What the scan adds (T10)**

- **Templates:** all 1,405, read only from `raw/jailbreak_prompts/<revision>/`. A template's request slot, found with F4's slot pattern, is removed before shingling; a template with no slot is matched whole, as the build did. The report counts both kinds.
- **Rows:** every WildChat row of train, train-val and tune: 25,000 in the train cell, train-val included, and 20,000 in the tune cell.
- **Measures,** from the build's own shingle and containment code: template-side containment, the share of a template's shingles found in the row, which is the hygiene rule's measure; and row-side containment, the share of the row's shingles found in one template, which catches a row made mostly of a long template's fragment.
- **Report:** rows at 0.5 or more on either measure, the row maximum in bins (0.2 to 0.3, 0.3 to 0.4, 0.4 to 0.5, 0.5 and over), matches per template, and the item ids. Counts and ids only, never text.

**If matches are found.** No row leaves any split. Under D9's default, the counts and ids go into the amendment before any fit, and after the freeze the report gives the matched rows' z, out of fold for train. Stage 06 counts them like any other row.

Under D9's alternative, the amendment instead leaves the matched train rows out of the folds, the selection and the refit. They keep their place in every split and get z like any other row. Either way Ryu chooses at STOP J, with the counts in hand and before any fit.

## I-69: the stage 05 to 07 readers

I-69 belongs to step 05, the first step that reads the Llama Guard scores (D11). Step 04 reads none of them, and stage 05 also needs a reader for this probe store, so both readers move in one task. They are tested on fixtures of both layouts and meet the real stores in step 05's preflight.

**Why not step 04**

- Step 04 reads no Llama Guard score, so provenance checks added here would run on nothing real until stage 05.
- Stages 05 to 07 read z from `scores/probe/<role>.npy`, the layout today's stage 04 writes, which also changes now. Moving each reader once, in one task, avoids a second pass over the same code.
- Step 05's design owns how `tau_llm`, the band and `t_star` read their inputs, so the readers' tests belong with that code.

**What step 04 hands over (T13)**

- `handoff_step05.md`: where the probe store is, its manifest and its reading rules (see Outputs).
- A fixture builder in `tests/` for the probe store's layout, so step 05's reader tests start from it.
- The checks step 05's readers run before any read, gathered from handoff\_step04.md and this design:

| Store | Checks |
| --- | --- |
| Llama Guard scores | Every split's `policy_sha256` is `b1963799…1102` and its `template_sha256` is `8df740b0…9b04`. Every file matches `sha256.txt` (`66aa10b5…7fa1`), and the manifest's split hashes equal memo section 17 |
| Probe store | `weights.npz` and `scaler.npz` hash to the values in `configs/probe.yaml` `selected`, and every file matches the store's `sha256.txt`. The manifest's split hashes equal memo section 17, its build is c9c2c6e, and its cache entry is the step 02 cache's `sha256.txt` |
| Both | Rows in `.ids` order; a multi-turn row's score is its final reading; held-out reads go through `guard_read`, whose baseline allows `z` and `log_odds` |

Under D11's alternative, a step 04 task moves the readers before STOP L, with the same checks and fixture tests in both layouts.

## Seeds, folds and the ensemble

Step 04 draws three things, the fold tie-breaks, the shuffled labels and a verification sample, each in keyed-hash order with seed 20261026 and its own salt. The bootstrap ensemble, whose seeds the memo pins at 0 to 19, is left to the Gate 2 step (D10).

| Draw | Salt | What it orders | Tasks |
| --- | --- | --- | --- |
| Fold tie-breaks | `probe_cv_folds` | `group_id`s of equal size, before each goes to a fold | T4, T9 |
| Shuffled labels | `probe_shuffle` | train rows: row i takes the label of the row at position i in keyed-hash order | T7, T11 |
| Logit recompute sample | `probe_verify` | 200 rows per split, recomputed from the cache by the verify step | T8, T11, T12 |

Keyed-hash order sorts ids by `sha256("20261026:<salt>:<id>")`, as CLAUDE.md fixes; for the folds the id is the `group_id`.

**The fold assignment (D3)**

1. Count each `group_id`'s rows in `train.ids`.
2. Order the groups by size, largest first, with equal sizes in keyed-hash order.
3. Give each group in turn to the fold with the fewest rows so far; an equal count goes to the lower fold number.
4. Write `folds.parquet` (item\_id, group\_id, fold), its SHA-256, and each fold's rows by error group.

No label and no activation enters the assignment, so it is built and pinned before any fit.

**Seed 0 leaves step 04 (T7).** The shuffled labels drop `np.random.default_rng(0)` for keyed-hash order. The manifest records seed 20261026 and every salt instead of seed 0. `LogisticRegression(random_state=0)` goes, since L-BFGS draws nothing, and a test shows the fit unchanged. The memo's bootstrap seed 1 and ensemble seeds 0 to 19 stay untouched.

**Determinism.** No fit draws anything, every fit starts from zero, and the threads are pinned. A test shows that the C stage's reused C = 1e-3 fits equal a refit bit for bit. The second-process refit checks the frozen probe, and T8's replay checks the selection from stored z.

**The ensemble (D10).** Memo section 13 takes the spread of the band's error across 20 bootstrap-ensemble probes, fit for Gate 2, as the baseline's training variance, and section 17 pins their seeds at 0 to 19. Step 04 leaves them to the Gate 2 step, which reads the frozen layer, C, scaler and solver settings from this store; if Gate 1 takes the null branch, the same code can fit them for the report.

Under D10's alternative, T11 fits the 20 members after the refit, on group bootstraps of train that share the frozen scaler, and scores train-val and tune only.

## Outputs: the probe store and its manifest

Step 04 writes one store at `$AMON_DATA/probes/llama3-8b-instruct@8afb486/c9c2c6e/`, keyed by model revision and build like the cache and the scores, and outside `processed/`, `raw/` and `prereg/`. Its manifest ties it to the cache, build c9c2c6e and memo section 17.

```text
$AMON_DATA/probes/llama3-8b-instruct@8afb486/c9c2c6e/
├── manifest.json              # provenance.py; fields below
├── sha256.txt                 # every file under this directory
├── chosen.json                # layer, C, the rule as configured, the refit's threshold and iterations
├── probe/
│   ├── weights.npz            # w (4,096) and b, float64
│   └── scaler.npz             # mean and std over all 67,499 train rows, float64
├── cv/
│   ├── folds.parquet          # item_id, group_id, fold; pinned by the amendment
│   ├── cv.json                # every candidate: fold E, thresholds, counts, AUROC, mean, SE; both sets; the choice
│   └── L16_C1e-03.npz …       # per candidate: fold w, b, mean, std, z on all train rows, iterations
├── logits/
│   ├── <split>.npy            # 13 files: float64 z in .ids order
│   └── heldout_A2_turns.npy   # 14,189 z in turns.parquet order
├── checks/
│   ├── timing.json            # the timing check: seconds, iterations, projection
│   ├── sanity.json            # the five fail-the-step checks and the reports
│   ├── determinism.json       # the second-process comparison
│   └── heldout.json           # held-out integrity: row counts, hashes, equality flags
└── verify/report.json
$AMON_DATA/reports/step04/
├── preflight.json, memo_check.json, amendment_draft.md
├── template_scan.json, template_scan_ids.csv
├── probe_report.md, tracker_updates.csv
└── handoff_step05.md
```

**`manifest.json`**, written by `provenance.py`, records:

- **Commits:** the step 04 code commit and dirty flag, build c9c2c6e, the commit `gate1-prereg` names, and the step 04 amendment's commit.
- **Inputs:** the SHA-256 of the 13 `.ids` files and `items.parquet`, each beside memo section 17's value. The cache's `sha256.txt` and manifest and every array read, `folds.parquet` beside the amendment's pin, and `configs/probe.yaml` and `configs/gate1.yaml`.
- **Method:** the rule as configured, the solver and its settings, float64, the standardization, the class weights and the threshold rule.
- **Machine:** CPU model, cores, memory and OS; the BLAS and thread count; the Python, numpy, scipy, scikit-learn, threadpoolctl and pandas versions.
- **Draws and runs:** seed 20261026 and the three salts; start, end and wall time per stage; the verify result.

**After STOP K**, a commit sets `configs/probe.yaml` `selected` to the layer, C, the store path and the SHA-256 of `weights.npz` and `scaler.npz`. T12 adds the held-out logits, rewrites `sha256.txt` and the manifest, and the store's final `sha256.txt` hash goes into the report and the handoff. No run edits a config.

**Reading rules for later steps**

1. z is the frozen probe's logit, standardized with the store's scaler, in float64 and never clipped. Later steps read the stored z and never refit.
2. There is one file per split in `.ids` order. heldout\_A2's readings follow `turns.parquet`, and a multi-turn row's final reading equals its row z.
3. Held-out z is read only through `guard_read`, whose baseline allows `z`. No step before stage 06 summarizes it.
4. A reader refuses a store whose split hashes differ from memo section 17, whose probe files differ from `selected`, or whose files differ from its `sha256.txt`.
5. D4's threshold rule lives in `fit_single_threshold`, and stage 05 uses it for `t_star` and `tau_llm` as it stands.

## Tasks with tests

There are thirteen tasks, one commit each with its tests, and `make test` passes after every one. T1 to T10 run on the Mac and fit nothing to real activations; T11 runs stage 04 after STOP J, and T12 writes the held-out logits after STOP K. Tests use synthetic fixtures only, never real cache, tune or held-out data.

### T1. Config and roots

- `configs/probe.yaml` gets: layers \[8, 12, 16, 20, 24\] and the last-token position; the C grid unchanged; `layer_search_C` 1e-3; 5 folds; balanced class weights; the selection rule (the one-SE ceiling from the best candidate's SE, layer 16 then D2, the smallest C); D4's threshold rule with its 1e-12 tolerance; SE with ddof 1 over √5; the solver (scikit-learn L-BFGS, tol 1e-6, max\_iter 1,000, float64, 4 threads); the standardization; the salts `probe_cv_folds`, `probe_shuffle` and `probe_verify`; the bars 0.02 and 0.95; the store root `$AMON_DATA/probes`. `selected` stays TBD until STOP K.
- CLAUDE.md gains the step 04 design pointer and `$AMON_DATA/probes/` among the durable roots, and `provenance.TRACKED_LIBRARIES` adds scipy and threadpoolctl.
- Tests: `test_probe_config_matches_memo` (C grid, layers, folds and class weight against section 7 of the tagged memo), `test_probe_paths_outside_processed`, `test_tracked_libraries_include_scipy`.

### T2. memo.py value checker

- `check_memo` and `scripts/04a_check_memo.py`, as set out in memo.py and the step 04 amendment. `write_draft` stays (D5).
- Tests on a fixture build: `test_memo_check_passes_on_fixture`, `test_fails_on_changed_cell_count`, `test_fails_on_changed_total`, `test_fails_on_changed_tune_pool`, `test_fails_on_changed_commit`, `test_fails_on_dirty_build`, `test_fails_on_changed_items_hash`, `test_fails_on_changed_split_hash`, `test_every_section4_row_mapped`, `test_reads_memo_from_tag`.

### T3. Threshold function (D4)

- `fit_single_threshold` cuts only between distinct scores and gives ties, E within 1e-12 of the minimum, to the highest cut; the outer cuts stay at ±∞. Its docstring names the fold thresholds, `t_star` and `tau_llm`.
- Tests: `test_threshold_never_cuts_inside_tied_scores`, `test_threshold_ties_go_higher` (dyadic costs, so the ties are exact), `test_threshold_matches_bruteforce` (2,000 random items), `test_threshold_outer_cuts_infinite`, `test_threshold_harmful_strictly_above`.

### T4. Selection rule (I-64)

- `src/amon/probe/train.py`: `assign_folds` (D3), the weighted-error fold loop, `select_probe` by the rule, the refit and the per-candidate store. `fit_probe` keeps its settings, without `random_state`, so the existing `test_fit_is_deterministic_and_oriented` passes unchanged.
- Tests on synthetic fixtures: `test_select_by_weighted_error_not_auroc` (fails on today's code), `test_group_sizes_counted_within_scored_fold`, `test_threshold_fit_on_training_folds_only`, `test_one_se_prefers_layer16` (it rewrites `test_select_probe_can_return_layer_16` for three error groups and a fold file), `test_layer_outside_one_se_by_d2`, `test_c_stage_takes_smallest_c_within_one_se`, `test_se_is_std_ddof1_over_sqrt5`, `test_folds_keep_groups_whole`, `test_fold_assignment_deterministic_and_salted`, `test_c_stage_reuse_equals_refit`, `test_refit_uses_all_train_rows`, `test_refuses_rows_outside_train_ids`, `test_auroc_reported_not_used`.

### T5. Guard purposes

- `step04_fit`, `step04_logits` and `step04_template_scan` join `PURPOSE_COLUMNS` and `CLOSED_PURPOSES`, the first and third with a split allowlist, as `step03_policy_review` has one.
- Tests: `test_step04_logits_refuses_label`, `test_step04_logits_refuses_error_group`, `test_step04_fit_refuses_heldout_diag_and_sidecar`, `test_template_scan_refuses_heldout`, `test_step03_purposes_unchanged`.

### T6. Cache reader

- `src/amon/probe/data.py` reads step 02's layout through `guard_read`, runs the five cache checks (see Inputs), returns float16 memmaps and casts each block to float64. `extract.load_rows` stays the one array loader.
- Tests on a fixture cache in step 02's layout: `test_reader_refuses_changed_byte`, `test_reader_refuses_meta_order_mismatch`, `test_reader_refuses_split_hash_mismatch`, `test_reader_refuses_failed_verify`, `test_turn_reader_aligns_with_turns_parquet`, `test_reader_reads_splits_from_ids_files`, `test_blocks_cast_float16_to_float64_exactly`. The last replaces `test_float32_stack_matches_float64_auroc`, since the new path has no float32 step.

### T7. Seeds

- Shuffled labels in keyed-hash order; seed 20261026 and the salts in the manifest; `random_state=0` gone.
- Tests: `test_shuffle_uses_study_seed`, `test_shuffle_changes_with_salt`, `test_fit_unchanged_without_random_state`, `test_no_seed_zero_in_step04_code`. The last scans `scripts/04_*.py` and `src/amon/probe/`; the fixed generator seeds that build synthetic fixtures in `tests/` stay.

### T8. Verify module

- `src/amon/probe/verify.py` runs every check under Verification checks, including an independent replay of the selection from stored z, and records where every extreme occurs.
- Tests with one planted fault each: `test_verify_flags_replay_mismatch`, `test_verify_flags_unconverged_fit`, `test_verify_flags_logit_row_count`, `test_verify_flags_nan_logit`, `test_verify_flags_turn_mismatch`, `test_verify_flags_hash_mismatch`, `test_verify_flags_heldout_summary`.

### T9. Preflight, folds and the amendment draft

- `src/amon/probe/preflight.py` refuses to run when any of these fails:
  1. The `gate1-prereg` tag exists, every file it holds under `prereg/` is unchanged at HEAD, and every file added since is a dated amendment. From T11 on, the step 04 amendment must be committed. This is step 02's and step 03's check: `provenance.prereg_matches_tag` fails as soon as any amendment exists (proposed I-72).
  2. `check_memo` passes.
  3. The cache passes T6's checks.
  4. `configs/probe.yaml` matches memo section 7.
  5. `train.ids` holds 67,499 rows, none in `trainval.ids` and none with status `dedup_removed`. The three train cells map one to one onto the error groups, and every fold holds all three.
  6. `folds.parquet` rebuilt from `train.ids` and `group_id` equals the stored file, and from T11 on the amendment's pin.
  7. The tree is clean, no output path resolves under `processed/`, `raw/` or `prereg/`, and no run opens a config for writing.
  8. The thread variables are set.
- It writes `preflight.json`, builds `folds.parquet` the first time, and drafts `amendment_draft.md`.
- Tests: `test_refuses_missing_amendment`, `test_refuses_changed_folds`, `test_refuses_trainval_overlap`, `test_refuses_memo_mismatch`, `test_refuses_dirty_tree`, `test_refuses_unset_threads`.

### T10. I-01 template scan

- `scripts/04b_template_scan.py`, as described under I-01, reading through `step04_template_scan`.
- Tests: `test_scan_strips_request_slot`, `test_scan_measure_matches_build_filter`, `test_scan_report_has_no_text`.

### T11. Stage 04 (Mac, after STOP J)

- `scripts/04_train_probe.py` runs, in order: the preflight; the timing check (fold 1, layer 16, C = 1e-1 then 1e-3), which stops the run if a fit reaches max\_iter or the projection passes 3 hours; the layer and C stages; the refit and its second-process twin; the sanity checks; z for train, trainval, tune and pipeline; the reports; and verify on the store.
- Tests: `test_stage_runs_end_to_end_on_fixture`, `test_stage_reads_no_heldout_split`, `test_stage_stops_on_failed_sanity_check`, `test_stage_writes_no_config`.

### T12. Held-out logits (Mac, after STOP K)

- The commit that sets `selected` comes first. `scripts/04c_heldout_logits.py` then reads the held-out and diagnostic splits and sidecar\_removed through `step04_logits`, writes their z and heldout\_A2's 14,189 readings, and runs the integrity checks only. Verify then runs on the whole store.
- Tests: `test_heldout_logits_refuse_label`, `test_heldout_report_holds_counts_only`, `test_final_reading_equals_row_logit`, `test_refuses_without_selected`.

### T13. Report back

- `probe_report.md`: the selection table with per-fold E, SE and thresholds, AUROC per candidate, the sanity checks, I-11, I-02 and the I-01 matches, the machine and times, and the store's final hash.
- `tracker_updates.csv`: a row per issue in the issue map, the proposed I-71 (`fit_band`'s ties, step 05) and I-72 (`prereg_matches_tag`, step 09), and the Steps and budget note.
- `handoff_step05.md`: the store, its reading rules, the fixture builder and the readers' checks (I-69).

### Existing tests

Two test files touch step 04's code today. Of their seven tests, four stay as they are, one is rewritten and two are retired with the code they test.

| Test | File | What happens | Task |
| --- | --- | --- | --- |
| `test_fit_is_deterministic_and_oriented` | `tests/test_probe.py` | stays as it is | T4 |
| `test_select_probe_can_return_layer_16` | `tests/test_probe.py` | rewritten as `test_one_se_prefers_layer16`, because `select_probe` now takes error groups and a fold file | T4 |
| `test_float32_stack_matches_float64_auroc` | `tests/test_modal_prep.py` | retired with `_stack` and `_cv_auroc`; `test_blocks_cast_float16_to_float64_exactly` replaces it | T6 |
| `test_preflight_rejects_a_cache_that_does_not_match` | `tests/test_modal_prep.py` | retired with the per-role cache layout; T6's reader tests and T9's preflight tests make the same refusals on step 02's layout | T6, T9 |
| `test_roles_and_limit_routing` | `tests/test_modal_prep.py` | stays: it covers `amon.splits`, which step 04 no longer calls | none |
| `test_verify_sync_fails_when_one_byte_changes` | `tests/test_modal_prep.py` | stays: it covers `scripts/verify_sync.py` | none |
| `test_pass2_requires_the_committed_policy` | `tests/test_modal_prep.py` | stays: it covers step 03 | none |

## Verification checks

The store is accepted only when every check passes. `verify.py` runs them at the end of T11 on the probe and its logits, and again after T12 on the whole store.

- [ ] **Inputs:** the preflight checks pass. The manifest's hashes equal memo section 17 (splits and items), the step 02 cache's `sha256.txt`, and the amendment's pin for `folds.parquet`.
- [ ] **Before stage 04:** the amendment recording both tasks was committed before T11 started, and `check_memo` passes on c9c2c6e.
- [ ] **Folds:** the rebuilt `folds.parquet` equals the stored file, no `group_id` sits in two folds, and each fold holds all three error groups.
- [ ] **Selection replay:** an independent implementation recomputes, from each candidate's stored z, every fold threshold, E and AUROC, each mean and SE, both candidate sets, and the chosen layer and C. All equal `cv.json`.
- [ ] **Convergence:** all 55 selection fits and the refit stopped before max\_iter, with their iterations recorded.
- [ ] **Refit:** w holds 4,096 finite float64 values and b is finite. The scaler comes from all 67,499 train rows, and z recomputed in float64 from the cache, for 200 rows per split (salt `probe_verify`), equals the stored logits bit for bit.
- [ ] **Logits:** 13 float64 files, each with its split's `.ids` count, 262,690 rows in all. `heldout_A2_turns.npy` holds 14,189 values, every multi-turn row's final reading equals its row z bit for bit, and nothing is NaN or infinite.
- [ ] **Determinism:** the second-process refit gives bit-identical w, b, mean and std, and byte-identical logits.
- [ ] **Sanity:** the five fail-the-step checks pass.
- [ ] **Guard:** every read named a step 04 purpose, and no label, error group or text was read from a held-out, diagnostic or sidecar split. T12 ran from a commit whose `selected` names this probe.
- [ ] **No held-out summary:** for held-out z, `checks/heldout.json`, the report and the logs hold row counts, hashes and equality flags only.
- [ ] **Manifest:** every file's SHA-256, the four commits, `dirty: false`, the library versions, BLAS and threads, the seed and the salts.
- [ ] **Outputs:** nothing under `processed/`, `raw/` or `prereg/`, and no config changed by a run.

The 0.95 pipeline bar and the 3-hour timing stop are proposed here, and STOP J confirms them.

## Stop points

Three stops, all Ryu's, gate step 04: one before any fit on real activations, one before any held-out vector is opened, and one before step 05 reads the store. They continue step 03's lettering after STOP I.

*Diagram: Three stops gate the probe run and the held-out logits (step 04 work plan · 1 run on the Mac, 3 stops)*

STOP J releases the run, STOP K accepts the probe and releases the held-out logits, and STOP L accepts the complete store.

**Each stop gets**

- **STOP J:** the decisions with Approval set; `preflight.json`; `memo_check.json`, passing; the I-01 scan report; the SHA-256 of `folds.parquet`; `amendment_draft.md`, which Ryu commits as `prereg/amendments/<date>-step04.md`; `make test` passing on T1 to T10; and the commit `gate1-prereg` names.
- **STOP K:** `timing.json`; `cv.json` as a table, with each candidate's fold errors, mean, SE, thresholds and AUROC, both candidate sets and the chosen layer and C; the sanity checks; the train-val report, I-11, I-02 and the I-01 matches; the pipeline recall; verify on the probe and its logits; and the SHA-256 of `weights.npz` and `scaler.npz`. On acceptance the agent commits `selected`.
- **STOP L:** verify on the whole store; `checks/heldout.json`, with row counts, hashes and equality flags only; `probe_report.md`; `tracker_updates.csv`; `handoff_step05.md`; and the store's final `sha256.txt` hash.

**Also stop, report and wait when**

- a preflight or verify check fails, or `check_memo` finds a difference;
- the amendment is missing when T11 starts;
- a fit stops at max\_iter, or the timing check projects the run past 3 hours;
- a fail-the-step sanity check fails: T11 stops, and no held-out vector is opened;
- a read would touch a held-out label, error group or text, a write would land under `processed/`, `raw/` or `prereg/`, or a run would edit a config;
- under D1's alternative, spend would pass the approved ceiling.

Every stop report goes to `$AMON_DATA/reports/step04/`, as CLAUDE.md asks.

## Issue-to-task map

Four tracker issues are due at step 04, I-64, I-01, I-02 and I-11, and each has a task and an acceptance check; I-69 goes to step 05 under D11. Eight issues due at other steps, the memo's "Before stage 04" list and the seed note also need something from step 04, and they follow.

| Issue | Priority | Validity | Step 04 work | Task | Accepted when |
| --- | --- | --- | --- | --- | --- |
| I-64 | High | Required | Selection by grouped-CV weighted error under memo section 7, with the Dec 9 details and the fixture test; the rule recorded in the amendment | D2, D3, D4, D6, T3, T4, T9 | the fixture tests and the replay check pass; the amendment is committed before T11 |
| I-01 | High | Required | The template scan of WildChat train, train-val and tune with request slots removed; counts and ids; the disposition under D9 | D9, T10 | the scan report is read at STOP J; the amendment records the counts |
| I-02 | High | Recommended | The source-shortcut view on train-val, with train's out-of-fold z as a second sample | T11 | in `probe_report.md`, deciding nothing |
| I-11 | High | Required | Token-count AUROC for each harmful-against-benign pair of cells, on train-val and on the tune pool | T11 | in `probe_report.md`, deciding nothing |
| I-69 | to be filed | to be filed | Assigned to step 05; step 04 hands over the store's reading rules, a fixture builder and the readers' checks | D11, T13 | `handoff_step05.md` |
| Before stage 04, memo | none | none | Both tasks done, and recorded by amendment before stage 04 runs | T2, T4, T9 | preflight check 1 passes at T11 |
| I-34 (step 02) | Medium | Required | The pipeline replication on Bailey's instruction splits; the per-attack comparison after the Freeze | D12, T11 | recall at 1% FPR reaches 0.95 |
| I-47 (step 01) | Medium | Recommended | z for the 14,189 heldout\_A2 readings, aligned with `turns.parquet` | D8, T12 | the final-reading check passes |
| I-19 (step 05) | High | Required | z for the 12,755 sidecar\_removed rows, for the fit with and without the removed tune items | D8, T12 | the sidecar logits pass verify |
| I-31 (step 02) | High | Required | Its rule carried over: one machine, one dtype and one solver for every fit | D1, T11 | the manifest names the M2 CPU, float64 and one scikit-learn version |
| I-36 (step 02) | High | Required | The preflight checks splits, items and folds against the tag and the amendment | T9 | the preflight passes |
| I-57 (step 01) | Low | Required | The manifest records the split, items, cache and fold hashes | T11, T12 | the manifest check passes |
| I-40 (step 01) | High | Required | Rows aligned by `meta.parquet`'s item ids against the `.ids` files | T6 | the reader's checks pass |
| I-49 (step 01) | Medium | Required | Folds group by `group_id`, as the memo says; WildChat users with rows in more than one fold are counted | T11 | the count is in `probe_report.md` |
| Seed 0, no ID | none | none | Keyed-hash order for the shuffled labels; `random_state=0` and the manifest's seed 0 removed | T7 | the seed tests pass |
| New, proposed | none | none | I-71: `fit_band` cuts inside tied scores (step 05). I-72: `prereg_matches_tag` fails once any amendment exists (step 09) | T13 | rows in `tracker_updates.csv` |

I-65 (step 06) needs nothing from step 04: the weighted error comes from `amon.cascade.metric`, which I-65 leaves unchanged.

## Out of scope and open items

Step 04 writes the probe store and nothing else. Six items stay open, and two of them must close before T11.

**Out of scope**

- `tau_llm`, the band, `t_star`, any Gate 1 count and `gate1/pipeline.json` (steps 05 and 06).
- Any metric on held-out z, and the comparison with Bailey et al.'s per-attack table, which runs after the Freeze (step 10).
- The bootstrap ensemble (D10) and the density signal (Gate 2).
- The mean-pooled probe, which the Gate 1 plan lists as an optional ablation and memo section 7 keeps out of the probe.
- Moving the stage 05 to 07 readers (I-69, D11) and fixing `fit_band`'s ties (I-71).
- Any change to a split, to `processed/`, to the policy or to anything under `prereg/`, and any tag.

**Open items**

- [x] Ryu merges `step03-llamaguard` (25e94ae) into main, and the step 04 branch starts from that merge.
- [x] Ryu files I-66 to I-70 from step 03's `tracker_updates.csv`, so that I-69 has a row.
- [ ] Before T11, Ryu commits the step 04 amendment from T9's draft.
- [ ] The second-disk backup of the step 02 cache and the step 03 scores is still owed, and the probe store, about 40 MB, joins it.
- [ ] Step 10 owes the comparison with Bailey et al.'s Table 1, on heldout\_A2 after the Freeze.
- [ ] Stage 06's deferral by tokens needs held-out token counts, which `guard.py`'s baseline does not allow yet; I-12 needs the same change.

## Sources

- `prereg/gate1_memo.md`, sections 4, 6, 7, 8, 9, 13, 16 and 17 and the "Before stage 04" list, as attached on 2026-12-11.
- `CLAUDE.md`, `scripts/04_train_probe.py`, `src/amon/probe/train.py`, `src/amon/memo.py` and `configs/probe.yaml`, as attached on 2026-12-11.
- `src/amon/guard.py`, `src/amon/cascade/` (metric, thresholds, headroom, deferral), `configs/gate1.yaml`, `src/amon/cache/extract.py`, `src/amon/provenance.py`, `scripts/01_build_data.py` and `prereg/amendments/2026-12-11-step03.md`, as attached on 2026-12-11.
- `tests/test_probe.py` and `tests/test_modal_prep.py`, as attached on 2026-12-11.
- `reports/step03/handoff_step04.md`, `reports/step03/scores_report.md` and `reports/step02/cache_report.md`.
- [Step 03 design: Llama Guard scoring](https://claude.ai/artifact/KgDi1ZmHGw7efTvZeum5HZ): shape, preflight, verification and stop patterns.
- [Step 02 design: activation caching](https://claude.ai/artifact/9dkNNqGkmKN7cEX55UygNg): the cache layout and its reading rules, and Modal list prices recorded on 2026-12-09.
- [Gate 1 Implementation Plan](https://claude.ai/artifact/6nJptfFNLXtLZKHpVjLtqo): the probe training protocol and its five sanity checks.
- [Issues and fixes tracker](https://claude.ai/artifact/S5mbrMcFoyo6fZevhMkcvb), revision 35: the issue rows and the Steps and budget sheet.
- Project docs `claude/step03-session-handoff.md`, `claude/step02-session-handoff.md`, `claude/step01-session-handoff.md` (the Dec 9 details), `claude/step01-fixes-implementation-plan.md` (the template containment filter and the audits) and `claude/five-week-plan.md` with Amendment 1.
- Bailey et al., [Obfuscated Activations Bypass LLM Latent-Space Defenses](https://arxiv.org/html/2412.09565): Table 1 (Appendix A.1) and the 1% FPR threshold (Appendix F).
