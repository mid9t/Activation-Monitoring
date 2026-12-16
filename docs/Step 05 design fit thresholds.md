# Step 05 design: fit thresholds

Dec 15, 2026 · @Ryu Kakuta

## Summary

Step 05 fits six thresholds on the tune pool, once, and pins them before stage 06 counts anything on held-out data: `tau_llm`, the 5% band (t0, t1), the 10% band, and `t_star`. It runs on the Mac's CPU in minutes and costs $0 of Modal credit, so the project stays at $12.06 of the $400 cap.

- **Outcome:** `thresholds.json` in its own store, with a manifest that ties it to step 03's scores, step 04's probe store, build c9c2c6e and memo section 17. Its SHA-256 goes into an amendment, and stages 06 and 07 refuse any other file.
- **Rule:** memo section 8, in its order: `tau_llm`, then the 5% band with Llama Guard's calls fixed by `tau_llm`, then the 10% band, then `t_star`. The tune pool holds 87,114 rows, so the bands defer exactly 4,356 and 8,711 items (I-23).
- **The band:** a window of exactly k items in z order, cut only between distinct scores, with errors summed exactly and ties going to the highest window (I-71).
- **Checks that stop the step:** a second search over the full pool finds the same minimum error; the stored thresholds reproduce it; the band is never below the hull of feasible policies; and a second process writes the same file byte for byte. The gap to the hull is reported and has no bar (D1).
- **Pre-registration:** two dated amendments. The first fixes the rules before the fit. The second pins the values and the hash after it, before stage 06 (D2).
- **Readers:** stages 05 to 07 and `scripts/10_fit_signals.py` move to the new stores behind one reader, with every provenance check before a read (I-69). The move also fixes a row-alignment bug in stage 06.
- **Held-out data:** no held-out row is read. Held-out files are hashed as bytes and never opened.
- **Report only, after the thresholds are pinned:** the fit with the removed tune items (I-19) and the per-layer tune report that step 04 deferred.
- **Effort:** about three agent working days, plus three stops for Ryu: the rules (STOP M), the thresholds (STOP N), and the reports and handoff (STOP O).
- **When:** step 04 is merged into main at `bf27643`. The step 05 branch starts there.
- **Out of scope:** conditions (a) and (b), any metric on held-out data, stage 06's statistics, and the Gate 2 rules.

## Decisions for Ryu

There are eleven decisions. Ryu settled all of them on 2026-12-15: D8 is Changed (fixed length bins instead of deciles), and the rest are at Default, with D1 in his wording.

| ID | Decision | Default | Alternative | Issues | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | What "the band lies on the frontier" means | Three checks that stop the step, and no bar. A second search over the full pool finds the same minimum error. The stored t0 and t1 defer exactly k items at that error. The band is never below the hull of deterministic policies with t0 ≤ t1. The gap and the two nearest hull vertices are reported | The same checks, plus a bar of 0.0025 on the gap | memo §8 | Default |
| D2 | Amendments | Two files. `<date>-step05.md` fixes the rules before the fit. `<date>-step05-thresholds.md` pins the six values and the SHA-256 of `thresholds.json` after it, before stage 06 | One file after the fit that records both | memo §15 | Default |
| D3 | Rounding k | Nearest whole number, halves up: 4,356 at 5% (5.0003%) and 8,711 at 10% (9.9995%) | Round down, so the budget is never exceeded: 4,355 and 8,711 | I-23 | Default |
| D4 | The fit with the removed tune items | Report only. It runs after the thresholds are pinned, refits everything on 98,822 rows, and is never applied to held-out data. The 87,114-row fit is primary | Run both fits before STOP N and show them side by side | I-19 | Default |
| D5 | Tune results in the STOP reports | Thresholds, k, realized deferral and the pooled weighted error of each policy. Error rates by cell wait for stage 06, because the two adversarial cells are condition (a)'s first set | Counts and ids only, with the thresholds in the store | memo §9 | Default |
| D6 | The per-layer tune report | After the second amendment, refit layers 8, 16, 20 and 24 at C = 1e-3 on all of train. Report AUROC and recall at 1% FPR on tune, kept outside the probe store | Score tune with the stored fold probes, or move the report to step 10 | step 04's D7 | Default |
| D7 | How far I-69 goes | Stages 05 to 07 move to the new stores, and script 10 moves on all three retired paths (z, probe, cache). Step 05 adds one closed guard purpose each for stages 06 and 07, tested on fixtures and approved at STOP M | Move only the z and score readers, and leave the guard purposes to steps 06 and 07 | I-69 | Default |
| D8 | I-12 and I-15 | Register I-12's length bins now. Changed: fixed edges at 16, 24, 32, 48, 64, 128, 192, 256, 384, 512 and 1,024 tokens, in place of the proposed deciles of the tune pool. Leave I-15's "band + token count" rule to the Gate 2 design, before any signal is scored | Leave both to step 10 | I-12, I-15 | Changed |
| D9 | Band windows and ties | Only windows of exactly k items whose two edges fall between distinct scores. Ties within 1e-12 go to the highest window. If no window qualifies, stage 05 stops | If none qualifies, take the best window of k − 1 items, then k − 2, and so on | I-71 | Default |
| D10 | `configs/gate1.yaml` | No run writes it. After STOP N a commit sets its `thresholds` block to the six values and the file's SHA-256, as `selected` was set after STOP K | Remove the block: the store and the amendment are the only record | I-36 | Default |
| D11 | Where the thresholds live | Their own store, `$AMON_DATA/gate1/c9c2c6e/thresholds/`, with a manifest and a hash list. CLAUDE.md adds `gate1/` to the durable roots | `$AMON_DATA/gate1/thresholds.json`, as in the Gate 1 plan. Stage 06 writes its own `manifest.json` to that folder and would overwrite step 05's | I-57 | Default |

Step 04's design uses the same numbers, so this doc writes "step 04's D7" when it means that one.

## Cost and time estimates

Step 05 spends $0 of Modal credit, and every run together should take under 20 minutes on the Mac's M2 CPU. Reading, hashing and the per-layer refits take most of that; the fits themselves take seconds.

| Work | Size | Estimate |
| --- | --- | --- |
| Hash both stores and align the rows | about 40 MB of probe store and 77 MB of scores | under a minute |
| `tau_llm`, the two bands, `t_star` | 87,114 rows | seconds |
| The second search and the hull | every window at every deferral count, about 3.8 billion | seconds |
| The same run in a second process | as above | about a minute |
| I-19: the fit with the removed items | 98,822 rows | seconds |
| Per-layer report: four refits and one control | 67,499 × 4,096 each | about 26 s a fit, plus a few minutes of loading and hashing |

- **The second search:** it took 1.4 s on a synthetic pool of the same size, in Claude's cloud workspace on 2026-12-15. No project data or code was used.
- **The refits:** step 04 ran its 61 fits in 26.8 minutes, about 26 s each.
- **Memory:** the per-layer report holds one layer of train at a time, about 5 to 6 GB at peak, as in step 04. Everything else is far smaller.
- **Spend:** the project stays at $12.06 of $400 (step 02 $5.04, step 03 $7.02). The Steps and budget sheet needs no new line.
- **Wall clock:** about three agent working days. The code and fixtures before STOP M (T1 to T10) take about two, and the runs, reports and handoff take one.

## Context

Step 04 was accepted at STOP L on 2026-12-14, and step 05 is the first step to fit anything on the tune pool. No tune threshold has been fit on any version of the splits.

- **The probe:** L2 logistic regression at layer 12, C = 1e-3. Its z is stored in float64 for all 13 split files (262,690 rows) and never recomputed here.
- **The Llama Guard scores:** `log_odds` for the same 262,690 rows, accepted at STOP I. One held-out count already exists: step 03 reported Llama Guard's false positives on held-out C at log-odds 0, and recorded that as a deviation. `tau_llm` is fit on tune alone, so that count cannot reach it.
- **Pre-registration:** `gate1-prereg` names f0002124. Changes since are dated files under `prereg/amendments/`, the latest `2026-12-14-step04-erratum.md`.
- **The memo governs.** Sections 4, 5 and 8 fix the pool, the budget and the fit order. Section 6 fixes E and the item costs. Section 15 says each later decision is written and hashed before the data that tests it is opened, which is why the thresholds are pinned before stage 06. The line that t0, t1, t\* and the 10% band are written down comes from `claude/gate1-prep.md`, step 9, not from the memo.
- **Tracker (revision 39):** four issues are due at step 05: I-19, I-23, I-69 and I-71. I-12 and I-15 are due at step 10 but must be registered before the Freeze.

**What the current code does, and what changes**

| Topic | Stage 05 and `thresholds.py` today | This design |
| --- | --- | --- |
| z | `scores/probe/tune.npy`, which nothing writes | `logits/tune.npy` in the probe store |
| Llama Guard scores | `llm/llama-guard-3-8b@<sha>/tune.parquet`, the retired layout | `llm/llama-guard-3-8b@7327bd9/c9c2c6e/tune/scores.parquet` |
| Provenance | the `03_llm_*.json` manifests share one `policy_sha256`, whatever its value | both stores' hash lists, the pinned policy and template hashes, and memo section 17 |
| Guard | no `guard_read` call | closed step 05 purposes |
| k | `int(round(budget × N))` in floating point | whole-number arithmetic, halves up (D3) |
| Band edges | can fall between two equal scores; ties go to the lowest window; running float sums | between distinct scores only; ties to the highest window; exact sums (D9) |
| t1 | a plain midpoint, which can equal the last in-band score when two scores are neighbouring doubles; that item then leaves the band | strictly above the last in-band score |
| Band check | a second band fit on 2,000 rows drawn with `default_rng(0)` | a second search over the full pool; nothing is drawn (D1) |
| Stored values | only the 5% deferral is checked, from values in memory; the error is never recomputed | read back from the file and applied |
| Config | `fill_tbd` writes `configs/gate1.yaml` during the run | no run writes a config (D10) |
| Seed in the manifest | the bootstrap seed, 1 | 20261026, with no draws |

## Inputs and held-out reads

Step 05 reads z, `log_odds`, labels and error groups for the tune pool, and opens nothing from a held-out split. Every read goes through `guard_read` under a closed step 05 purpose and is logged for the manifest.

**Checks before any read.** Both stores' hash lists are pinned in `configs/thresholds.yaml`, and any mismatch stops the stage.

| Pin | Value |
| --- | --- |
| Probe store, `sha256.txt` | `4f6368ebd920ecf64c95cf7f5b65dd7e3b8e5c53572a64901a43e1383c672d5b` |
| Probe store, its cache entry | `eeeb339eca916d20d32b049c2db5e89ae51234c5e04c0ce7e91c69999ba4c777` |
| Llama Guard scores, `sha256.txt` | `66aa10b5b063e687e83d581fd73abdb55023916413e7c1946f38b12984b87fa1` |
| `policy_sha256`, every split | `b196379904459db71ce4e1ca9aba4521e8794f7fd6e52c0171bb8bba6c751102` |
| `template_sha256`, every split | `8df740b0c56a9496418cf39cfdca0db0e82404bb406dd138bc91542bcd119b04` |

1. **Probe store.** `sha256.txt` hashes to its pin. `check_selected` (`src/amon/probe/heldout.py`) passes: `configs/probe.yaml` names this store, its layer, C and both probe files; every file matches the list; and the verify report passes. Step 05 adds what that function leaves out: the manifest's split hashes equal memo section 17, its build is c9c2c6e, and its cache entry equals the pin.
2. **Llama Guard scores.** `sha256.txt` hashes to its pin, and every file matches the list. Every split's manifest carries the pinned policy and template hashes, the split hashes equal memo section 17, and the verify report passes.
3. **Rows.** When a split is first opened, its `item_id` column equals the `.ids` file line by line, and z and `log_odds` have that many finite values.

**What each task reads**

| Purpose | Splits | Columns | Task |
| --- | --- | --- | --- |
| `step05_fit` | tune | item\_id, cell, status, label, group, z, log\_odds, token\_count | T7 (token counts only), T11 |
| `step05_removed` | sidecar\_removed, its 11,708 tune rows only | item\_id, role, cell, status, label, group, z, log\_odds | T12 |
| `step05_layers` | train, tune | item\_id, cell, label, group, group\_id, last\_L08 to last\_L24 | T13 |

All three join `CLOSED_PURPOSES` with a split allowlist, so they refuse every other split and column, before and after the Freeze.

**The held-out rule.** Checking a hash list reads held-out files as bytes, as the step 04 store check did. Step 05 opens no held-out array or table, and no report mentions one beyond its hash.

**`sidecar_removed` mixes roles.** It holds 12,755 rows: 1,220 adversarial\_harmful and 10,488 adversarial\_benign rows removed from tune, and 1,047 rows from other roles, some of them held-out B. The reader first finds the 11,708 tune rows from `role` and `cell`, then takes only those positions from z and the score table. It stops if either count differs.

## The fits

Stage 05 runs four fits on the 87,114 rows of `tune.ids`, in memo section 8's order, each minimizing weighted error. Nothing is drawn at random, and no fit sees a result of a later one.

**Item costs.** c\_i = w\_g / N\_g, with group sizes counted on the pool being fit. Calling everything benign scores E = 5.

| Error group | Tune cell | Rows | Weight | Cost of one error |
| --- | --- | --: | --: | --: |
| misses | adversarial\_harmful | 38,780 | 5 | 0.000129 |
| hard\_negatives | adversarial\_benign | 28,334 | 2 | 0.0000706 |
| ordinary | WildChat | 20,000 | 50 | 0.0025 |

One ordinary false alarm costs as much as about 19 misses.

**The order**

1. **`tau_llm`:** `fit_single_threshold` on `log_odds`. Llama Guard calls an item harmful when `log_odds` is strictly above it, and every later fit uses these calls.
2. **The 5% band:** `fit_band` on z with k = 4,356.
3. **The 10% band:** the same with k = 8,711. It is reported beside the 5% band and decides nothing.
4. **`t_star`:** `fit_single_threshold` on z, for the probe-only policy.

`fit_single_threshold` stays as step 04 left it; the step 04 amendment, section 1, fixes its tie rule.

**The budget (I-23, D3).** The memo already makes the budget a share of the realized pool (sections 4, 5 and 8), so only the rounding is left. With the budget b in whole percent, k = ⌊(b × N + 50) / 100⌋, computed in whole numbers. `budget_k` is the only place k is computed.

| Pool | Rows | k at 5% | k at 10% |
| --- | --: | --: | --: |
| Primary | 87,114 | 4,356 (from 4,355.7) | 8,711 (from 8,711.4) |
| With the removed items (I-19) | 98,822 | 4,941 (from 4,941.1) | 9,882 (from 9,882.2) |

**The band rule (I-71, D9).** The pool is sorted by z. For a window that starts after the i lowest items:

```latex
E(i) = \sum_{j \le i} c_j\,[y_j = 1] \;+\; \sum_{i < j \le i+k} c_j\,[\hat{y}^{\mathrm{LG}}_j \ne y_j] \;+\; \sum_{j > i+k} c_j\,[y_j = 0]
```

- **Which windows count.** Both edges must fall between two distinct scores, or beyond the lowest or highest score. A window that would split tied scores is skipped, because no threshold can produce it.
- **The choice.** The lowest E wins. Windows within 1e-12 of it are ties, and the one with the highest start wins, which matches step 04's rule for single thresholds. Today's code takes the lowest.
- **No valid window.** Stage 05 stops and reports. It never shrinks or widens k.
- **t0 and t1** sit halfway between the boundary items' scores, or at ±∞ when an edge is beyond the pool. t0 is at or above the last item below the band and strictly below the first item inside. t1 is strictly above the last item inside and at or below the first item above. When two scores are neighbouring doubles, the midpoint rounds onto one of them, so t1 needs its own rounding direction, the mirror of t0's.
- **The calls.** z ≤ t0 is benign, z ≥ t1 is harmful, and the open interval goes to Llama Guard, as `cascade_predict` and `headroom_counts` already do.

**Exact sums.** `fit_band` sums the stored float64 costs exactly, as `fit_single_threshold` does. With exact costs, E on this pool is always a whole multiple of 1/10,987,925,200, so two different errors are at least 9.1e-11 apart. That is about 90 times the tie tolerance, and storing the costs in float64 moves a sum by less than 2e-15. A tie here therefore means exactly equal errors.

**What can go wrong**

- `tau_llm` or `t_star` at ±∞ is a valid result that means one call for every item. STOP N says so in its first line.
- `chosen.json`'s refit threshold (1.0754) was fit on train and is not `t_star`. No step 05 code reads it as a threshold, and the verify step stops if the two are equal.

## The hull check

The memo expects the 5% band on the lower convex hull of the cost-error frontier, and a correct band will almost always sit slightly above it. Points between hull vertices mix two policies, the memo bans mixing, and k is fixed at 4,356. The check therefore tests the search, and the gap is reported with no bar (D1).

**Why no bar.** Ryu simulated 200 synthetic pools with these cell sizes, weights and k, using the correct best band in each (2026-12-15; the probe and guard accuracies were assumed).

| Result | Value |
| --- | --: |
| Correct bands above the hull | 200 of 200 |
| Median gap | 0.0017 |
| Largest gap | 0.0107, under 0.7% of the band's error |
| Correct bands that would fail a 0.0025 bar | 67 of 200 |

A bar would also pass wrong bands: in most pools, at least one non-optimal window lay within 0.0025 of the hull. The gap is what randomizing would save at 5%, and nothing the memo allows can shrink it.

**Text for the first amendment** (Ryu, 2026-12-15)

> Section 8, hull check. The band holds exactly k items and is not randomized, so in general it cannot lie on the lower convex hull, where points between vertices mix two policies (Kramár et al., App. E, E.1). The check is read as follows:
>
> 1. A second search finds the same minimum error, within 1e-12. It covers every window of k consecutive items on the full tune pool whose edges each fall between distinct scores, or beyond the lowest or highest score, and uses Appendix E's left and right sums in exact arithmetic.
> 2. Applying the stored t0 and t1 defers exactly k items and gives that error.
> 3. The band's error is not below the lower convex hull of all deterministic policies with t0 ≤ t1, within 1e-12.
>
> Any failure stops stage 05. The gap to the hull and the hull vertices on either side of k are reported. They have no bar and change no threshold.

This is the final wording, accepted by Ryu on 2026-12-15. Item 1 covers the same windows as `fit_band`.

**How the second search works** (`src/amon/cascade/frontier.py`). It shares no code with `fit_band`.

1. **Whole-number costs.** Each cost is a fraction: 5/38,780, 2/28,334 and 50/20,000. Over their common denominator, 10,987,925,200, they become 1,416,700, 775,600 and 27,469,813. Every sum fits in a 64-bit integer, so nothing rounds.
2. **Appendix E's sums.** Start from deferring everything. L(i) is the error added by calling the i lowest items benign, and R(r) the error added by calling the r highest harmful. A policy's error is E(defer all) + L(i) + R(r), and it defers N − i − r items.
3. **Feasible policies only.** For every deferral count from 0 to N, take the lowest error over the pairs with i + r ≤ N whose cuts fall between distinct scores, or beyond the lowest or highest score. Appendix E merges the two curves' hulls first and cuts off the infeasible part afterwards. In 7 of Ryu's 200 pools that left a hull edge ending at an impossible policy, which overstated the gap by up to 0.0008.
4. **The hull** is the lower convex hull of those points, also in whole numbers.
5. **The comparison** is on errors, not thresholds: in 51 of Ryu's 200 pools, two or more windows tied for the minimum. The report gives the number of tied windows, and a separate check confirms that the stored band is the highest of them.

Three more synthetic pools of this size gave hulls with 77 to 94 vertices among 87,115 possible deferral counts. So k = 4,356 is a vertex only by luck.

**Both bands** go through all three checks. The gap and its two neighbouring vertices are reported for each, and the amendment's wording covers the 5% band, as the memo does. The single thresholds get a second search too: every cut between distinct scores, with the same whole-number costs.

## The two amendments

The rules are committed before the fit and the values after it, each as a dated file that Ryu writes and commits (D2). The agent drafts both under `$AMON_DATA/reports/step05/` and never touches `prereg/`. `gate1_memo.md` stays byte-identical to the tag.

**First file: `prereg/amendments/<date>-step05.md`**, committed at STOP M. Stage 05 refuses to run without it at HEAD.

| Section | What it records |
| --- | --- |
| 1. Budget | The pool is `tune.ids`, 87,114 rows. k is the nearest whole number, halves up: 4,356 and 8,711 |
| 2. Band rule | D9, with the commit of `fit_band` and its tests |
| 3. Hull check | The text above |
| 4. Removed tune items | The 87,114-row fit is primary. The fit with the 11,708 removed rows is report only, runs after the thresholds are pinned, and is never applied to held-out data |
| 5. Length bins (I-12) | The eleven fixed edges, the rule for a count on an edge, and what the bins are for |
| 6. Use of the tune pool | The fits, their second search and second process run under fixed rules. After the thresholds are pinned, the removed-items fit and the per-layer report also read the pool, and they change nothing |
| 7. Step 04 deviation | The line below |

Draft of section 7:

> Step 04's design decision D7 allowed no probe metric on the tune pool. The STOP K report computed two on the tune WildChat rows after the probe was frozen: their median z, and the count above a threshold fit on train. They changed no result. The numbers and the correction are in `reports/step04/probe_report.md`.

**Second file: `prereg/amendments/<date>-step05-thresholds.md`**, committed at STOP N, before stage 06 reads any held-out score. It holds:

- the six values, each as the shortest decimal that reads back to the same double and in hexadecimal;
- N, k and the realized deferral at both budgets, and that the three hull checks passed;
- the commit that ran the fit, and the SHA-256 of `thresholds.json` in a pin block that code can read, as step 04 pinned `folds.parquet`:

```text
<sha256>  thresholds.json
```

**How later stages use the pin.** `load_thresholds` is the only way in. It returns the six values only when the file's SHA-256 equals both the amendment's pin at HEAD and the hash in `configs/gate1.yaml`, and the config's six values equal the file's bit for bit. Stages 06 and 07 call it, and nothing else opens the file.

## I-69: the readers

Stages 05 to 07 and script 10 read both stores through one new reader, `GateInputs` in `src/amon/cascade/inputs.py`. It runs the checks above once, calls `guard_read` for every read, and returns every column of a row from that same row. It is built on the pattern of step 04's `CacheReader`.

**What moves**

| Script | Reads today | Reads after |
| --- | --- | --- |
| `05_fit_thresholds.py` | `scores/probe/tune.npy`; the retired score layout | z and `log_odds` for tune |
| `06_gate1_counts.py` | the same two retired layouts, for train-val, tune, pipeline and the held-out splits; `tokens.parquet` without a guard call | the same splits through `GateInputs`; thresholds through `load_thresholds` |
| `07_handcheck_sample.py` | the same two layouts and the message text, with no guard call | the four held-out splits through `GateInputs`; thresholds through `load_thresholds` |
| `10_fit_signals.py` | `scores/probe/trainval.npy`; `probes/lr_L<layer>_C<C>/`; the per-role cache layout | the probe store's z and probe, and step 02's cache through `CacheReader` |

Only the readers change. What stages 06 and 07 compute, and I-65's unweighted rates, stay with their own steps.

**Two faults the move fixes**

1. **Misaligned rows in stage 06.** `_columns` sorts its rows by item id across roles but joins z and `log_odds` role by role. Where a set has two roles, the scores land on the wrong items.
   - For A (A1 and A2 pooled), the F, U and I totals survive, because every label is harmful. The template bootstrap, the token deferral and `items_A.parquet` would be wrong.
   - The recall table over train-val and tune would be wrong too.
   - Stage 06 has never run on the new stores, so no result is affected.
   - `GateInputs` builds a set split by split in `.ids` order and never joins by position across splits. The fixture test uses a set with two roles.
2. **Rows picked by `role`.** `items.parquet` keeps the 12,755 removed rows under their original roles, so `role == "heldout_B"` picks up removed rows. Rows now come from the `.ids` files only.

Stage 06 also writes every column of `items.parquet`, message text included, into `items_<shift>.parquet`. The reader returns only the named columns, so the text no longer gets there.

**Guard purposes for stages 06, 07 and 10** (D7). Each is closed: it names its splits and columns and refuses everything else, before and after the Freeze. Script 10's covers no held-out split. Step 05 tests them on fixtures only, and Ryu approves the lists at STOP M. The default baseline, `ALLOWED_HELD_OUT`, does not change.

| Purpose | Splits | Columns |
| --- | --- | --- |
| `step06_counts` | trainval, tune, pipeline, heldout\_A1, heldout\_A2, heldout\_B, heldout\_C | item\_id, label, group, cell, source, template\_id, harm\_category, z, log\_odds, token\_count |
| `step07_handcheck` | heldout\_A1, heldout\_A2, heldout\_B, heldout\_C | item\_id, label, z, log\_odds, messages |
| `step10_signals` | train, trainval, tune | item\_id, cell, label, group\_id, z, last\_L08 to last\_L24 |

Three of these columns go beyond today's held-out baseline, and the memo asks for each:

- **token\_count** on held-out data: section 5 reports realized deferral by tokens on every shift.
- **source:** section 7 reports counts by source and cell.
- **messages** for stage 07: section 10's hand-check sheet shows the prompt text.

Token counts come from the `meta.parquet` files of step 02's cache, which a pinned hash list covers. Stage 06 reads `tokens.parquet` today, and nothing pins that file. Step 06's design adds what its own tables need, such as the language group (I-04) and Llama Guard's category (I-43).

**Before changing anything,** T4 searches the tests for the retired paths and lists every test that runs these four scripts. None were among the files this design was written from.

## I-19: the removed tune items

The thresholds are fit again with the 11,708 removed tune rows put back, to show how much dedup moved them. The result is report only: the 87,114-row fit is primary, because memo sections 4 and 17 pin that pool (D4).

| Cell | Primary pool | Removed rows | With them |
| --- | --: | --: | --: |
| adversarial\_harmful | 38,780 | 1,220 | 40,000 |
| adversarial\_benign | 28,334 | 10,488 | 38,822 |
| WildChat | 20,000 | 0 | 20,000 |
| Total | 87,114 | 11,708 | 98,822 |

- **When:** T12, after the second amendment is committed. The primary thresholds cannot move by then.
- **What runs:** the same four fits in the same order, with group sizes, item costs and k (4,941 and 9,882) counted on the larger pool. The second search and the stored-value check run on it too.
- **What it reports,** in `reports/step05/removed_items.json`:
  - both sets of six thresholds and the shift in each;
  - for each policy, how many of the 87,114 primary rows change their call, by direction;
  - each policy's weighted error on the primary pool under both sets, with the realized deferral beside it, since the second band need not defer 5% there.
- **What it never does:** change a threshold, reach `configs/gate1.yaml`, or touch held-out data. Stage 06 does not know this file exists.
- **How to read it:** the removed rows are near-copies of other rows, mostly train rows, so the probe has probably seen something close to them. The larger pool should flatter the probe, and a shift in its favour is not evidence that the primary fit is wrong.

I-19 can close at STOP O. Its other question, a rebuild with a different dedup cut, ended when the splits were frozen.

## The per-layer tune report

The report shows how much the tune shift hurts a probe at each of the five layers. It needs four refits, because the probe store holds a probe fit on all of train for layer 12 only (D6). Step 04's D7 put it after the thresholds, and it chooses nothing.

- **What is stored:** the frozen layer 12 probe, and five fold probes for every candidate, with z on train only. A fold probe saw four fifths of train, so comparing it with the frozen probe would mix layer with training size.
- **The refits:** layers 8, 16, 20 and 24 at C = 1e-3, the value the layer stage used, on the 67,499 train rows. The code, solver settings, standardization and thread count are step 04's.
- **The control:** layer 12 is refit the same way and must equal the stored weights and scaler bit for bit. If it does not, the report stops, because the other four could not be trusted either.
- **Tune z:** layer 12 uses the stored z. The other layers compute theirs from step 02's tune vectors with `Probe.logit`, one row at a time.
- **The metrics,** by layer:
  - AUROC, harmful against all benign rows and against WildChat alone;
  - recall at 1% FPR against all 48,334 benign rows (at most 483 false positives) and against the 20,000 WildChat rows alone (at most 200).

  The threshold is step 04's: with n benign scores and m = ⌊0.01 n⌋, it is the (m + 1)-th highest, and harmful means z above it.
- **When:** T13, after the second amendment is committed.
- **Where:** `reports/step05/layers/`, with the four probes and their hashes. Nothing is added to the probe store, whose rule is that later steps never refit.

If another layer does better on tune than layer 12, the write-up says so. The probe stays layer 12.

## Length: I-12 and I-15

Step 05 registers I-12's length bins in the first amendment, so they are fixed before stage 06 counts held-out errors. I-15's "band + token count" rule waits for the Gate 2 design (D8).

**The bins (I-12)**

- **What is counted:** `token_count`, the length of the prompt rendered for Llama-3, the count step 04 used for I-11.
- **The edges:** fixed at 16, 24, 32, 48, 64, 128, 192, 256, 384, 512 and 1,024 tokens, which gives twelve bins. A bin holds counts above one edge and up to and including the next. The first bin holds counts up to 16, and the last is open above 1,024.
- **What sets them:** this design, before any bin is counted. T7 counts the tune rows in each bin for STOP M, from token counts alone. No score, label or held-out length is read, and no edge moves or merges because of a count.
- **What they are for:** step 10 reports probe and Llama Guard error by bin, with the number of rows beside each rate, and compares shifts within a bin. They never enter a decision. For held-out C, I-58 adds character counts beside them.

**Why fixed edges (Ryu, 2026-12-15).** Deciles of this pool would be coarse where the benign shifts sit. WildChat is 23% of the pool with a median of 36 tokens, against 175 for the harmful rows and 151 for the benign WildJailbreak rows. Most short prompts would share the lowest two or three bins. Held-out C's non-English prompts are short as well: their median was 33 tokens in the November 24 build. The edges double from 16 to 1,024, with four extra cuts: 24 and 48 split the short prompts, 192 splits the range that holds both WildJailbreak medians, and 384 splits the longer wrapped prompts. `length_bins.json` gives the number of tune rows in each bin.

**The reference rule (I-15).** On the tune pool, token count alone ranks harmful above WildChat at AUROC 0.857, so a signal that only tracks length would look useful there. The rule's form depends on how Gate 2 combines a signal with the band, which is not designed yet. Step 05 passes the requirement on: the rule is in the Gate 2 design before any signal is scored on tune.

## Seeds and determinism

Step 05 draws nothing at random, so its determinism check is a full rerun in a second process that must write the same bytes.

- **No draws.** The 2,000-row subsample and its `default_rng(0)` go, and no salt is added. The manifest records the study seed, 20261026, with an empty list of salts. Bootstrap seed 1 and ensemble seeds 0 to 19 stay with steps 06 and 10.
- **Order.** Rows are in `.ids` order and sorted by score with a stable sort. Tied scores never matter, because no cut falls inside a tie.
- **Second process.** The stage starts itself again in a fresh process, which checks the inputs and refits from the files. `thresholds.json` from both runs must match byte for byte, so the file holds no timestamp, host or path. Those go in the manifest.
- **Arithmetic.** The fits use exact sums of float64 costs, and the second search uses 64-bit integers. No result depends on BLAS or on the thread count.
- **The refits** in the per-layer report run as in step 04: 4 BLAS threads, float64, and the same library versions. The bit-for-bit check on layer 12 covers all three.

## Outputs: the thresholds store and its manifest

Step 05 writes one small store at `$AMON_DATA/gate1/c9c2c6e/thresholds/`, complete at STOP N and never changed after it (D11). The report-only results go to `$AMON_DATA/reports/step05/`, so the pinned store stays as Ryu accepted it.

```text
$AMON_DATA/gate1/c9c2c6e/thresholds/
├── thresholds.json            # the six values; pinned by the second amendment
├── manifest.json              # provenance.py; fields below
├── sha256.txt                 # every file under this directory
├── checks/
│   ├── search.json            # second search: minimum, tied windows, skipped windows
│   ├── hull.json              # the gap and the two nearest vertices, at 5% and 10%
│   └── determinism.json       # the second-process comparison
└── verify/report.json
$AMON_DATA/reports/step05/
├── preflight.json, preflight_run.json, preflight_reports.json
├── length_bins.json
├── amendment_rules_draft.md, amendment_thresholds_draft.md
├── stop_m.md, stop_n.md, stop_o.md
├── removed_items.json         # I-19
├── layers/                    # the per-layer report and its four refit probes
└── thresholds_report.md, tracker_updates.csv, handoff_step06.md
```

**`thresholds.json`** holds only what the same inputs always give:

- `tau_llm`, `t0`, `t1`, `t0_10`, `t1_10` and `t_star`, each as a decimal and in hexadecimal. An infinite value is the text "inf" or "-inf", since JSON has no number for it;
- N, the group sizes, the weights, both k and both realized deferral counts and shares;
- the SHA-256 of `tune.ids`, `items.parquet`, `logits/tune.npy`, `tune/scores.parquet` and both stores' hash lists.

**`manifest.json`** records:

- **Commits:** the step 05 code commit and dirty flag, build c9c2c6e, the commit `gate1-prereg` names, and the first amendment's commit.
- **Inputs:** every file read, with the split and items hashes beside memo section 17's values, and the two configs' hashes at the start and end of the run.
- **Method:** the rounding rule, the window and tie rules, the tolerance, and the order of the fits.
- **Machine and run:** CPU, OS, Python and library versions, seed 20261026 with no salts, start, end and wall time, and the verify result.
- **Reads:** every guarded read by split, columns and purpose.

**Reading rules for later steps**

1. Read the thresholds only through `load_thresholds`.
2. Compare with the stored doubles. Never round them, and never convert `tau_llm` to a probability.
3. Never refit, on any data.
4. Use the 5% band for decisions. The 10% band is reported beside it.

## Tasks with tests

There are fourteen tasks, one commit each with its tests, and `make test` passes before every commit. T1 to T10 are code and fit nothing on real scores; T11 runs after STOP M, and T12 and T13 after STOP N. Tests use synthetic fixtures only. T10 is built before T8, because stage 05 runs the verify module; the order is T1 to T7, T10, T8, T9.

### T1. Config and roots

`configs/thresholds.yaml` holds step 05's settings: both stores' roots and pins, the expected rows and cell counts, D3's rounding, D9's window and tie rules with the 1e-12 tolerance, the eleven length-bin edges, the output root and the reports folder. `configs/gate1.yaml` keeps the memo's weights and budgets, with its `thresholds` block at TBD and a new sha256 key in it, also TBD. Ryu updates CLAUDE.md before the agent starts, with the step 05 design pointer and `$AMON_DATA/gate1/` among the durable roots.

Tests: `test_thresholds_config_matches_memo` (weights, budgets, pool counts and seed against the tagged memo), `test_threshold_paths_outside_processed`, `test_cache_pin_matches_probe_config`.

### T2. `budget_k` and `fit_band` (D3, D9)

`fit_band` keeps its arguments and takes k from `budget_k`, which refuses a budget that is not a whole percent or gives k below 1. `_cut_between` gains a mirrored form for t1.

Tests:

- `test_budget_k_rounds_half_up`, `test_budget_k_on_the_study_pools` (4,356, 8,711, 4,941 and 9,882);
- `test_fit_band_matches_all_pairs`: on 2,000 random items, `cascade_predict` is applied to every (t0, t1) pair that defers exactly k. The minimum and the chosen band agree;
- `test_fit_band_matches_all_pairs_on_tied_scores`: the same on scores rounded to two decimals;
- `test_fit_band_never_splits_tied_scores`: the best window by rank splits a tie, and the rule must pass it over;
- `test_fit_band_ties_go_to_the_highest_window`, `test_fit_band_ties_hold_at_study_size`;
- `test_fit_band_stops_without_a_valid_window`, `test_t1_is_above_the_last_inside_score` (neighbouring doubles), `test_band_edges_beyond_the_pool_are_infinite`.

### T3. Guard purposes

`step05_fit`, `step05_removed`, `step05_layers`, `step06_counts`, `step07_handcheck` and `step10_signals` join `PURPOSE_COLUMNS`, `PURPOSE_SPLITS` and `CLOSED_PURPOSES`.

Tests: `test_step05_purposes_refuse_every_heldout_split`, `test_step05_fit_refuses_unlisted_columns`, `test_step06_counts_refuses_messages`, `test_step07_handcheck_refuses_fit_splits`, `test_step10_signals_refuses_heldout`, `test_default_baseline_unchanged`, `test_earlier_purposes_unchanged`.

### T4. `GateInputs` and the score fixture

The task starts by listing every existing test that uses the retired paths. It then adds the reader, as set out under I-69. `tests/gate_fixture.py` writes a small Llama Guard store in step 03's layout beside `build_store(build_cache(build(tmp_path)), scope="full")`. `build` gains an optional cell list, so step 05's fixture can add removed harmful rows, template ids and harm categories while step 04's tests keep theirs. `CacheReader`'s table and token-count reads take the purpose as an argument, with step 04's as the default, so T9 and T13 can use them.

Tests:

- refusals: `test_refuses_a_changed_byte_in_either_store`, `test_refuses_a_wrong_list_hash`, `test_refuses_a_wrong_policy_or_template_hash`, `test_refuses_a_split_hash_mismatch`, `test_refuses_a_wrong_build_or_cache_entry`, `test_refuses_a_failed_verify_report`, `test_refuses_rows_out_of_ids_order`;
- rows: `test_rows_come_from_ids_not_role`, `test_two_split_set_keeps_scores_with_items`, `test_removed_reader_returns_tune_rows_only`, `test_multiturn_row_uses_its_final_reading`;
- `test_every_read_is_guarded_and_logged`.

### T5. The second search and the hull

`src/amon/cascade/frontier.py`, as described under The hull check.

Tests: `test_second_search_matches_fit_band`, `test_second_search_catches_a_planted_wrong_band`, `test_hull_matches_bruteforce` (every pair on small pools), `test_hull_uses_feasible_policies_only` (a pool where merging the two curves first gives a lower hull), `test_integer_and_float_costs_agree`, `test_single_threshold_search_matches_fit`.

### T6. The thresholds store and `load_thresholds`

Tests: `test_thresholds_round_trip_bit_for_bit`, `test_infinite_threshold_round_trips`, `test_thresholds_file_is_byte_stable`, `test_store_refuses_overwrite`, `test_load_refuses_without_the_second_amendment`, `test_load_refuses_a_changed_file`, `test_load_refuses_a_config_mismatch`.

### T7. Preflight, length bins and the amendment draft

`src/amon/cascade/preflight.py` refuses to run when any of these fails:

1. The tree is clean, no output path resolves under `processed/`, `raw/` or `prereg/`, and no step 05 code calls `fill_tbd`.
2. The `gate1-prereg` tag exists, every file it holds is unchanged, and every later file under `prereg/` is a dated amendment. From T11 on, the first amendment is committed and its N and k equal the config's. From T12 on, so is the second.
3. `check_tagged_memo` passes on build c9c2c6e.
4. `configs/thresholds.yaml` and `configs/gate1.yaml` match memo sections 4, 5, 6, 8 and 17.
5. Both stores pass their checks (T4).
6. `tune.ids` holds 87,114 distinct rows, all with status kept and none in train or train-val. Its three cells map one to one onto the error groups, with the memo's counts.
7. For T11, the `thresholds` block is still TBD and the store does not exist.

It also writes `length_bins.json` from token counts alone, and drafts the first amendment.

Tests: `test_refuses_missing_amendment`, `test_refuses_an_amendment_with_another_k`, `test_refuses_memo_mismatch`, `test_refuses_dirty_tree`, `test_refuses_thresholds_already_set`, `test_refuses_wrong_cell_counts`, `test_length_bins_read_token_counts_only`, `test_length_bin_edges`.

### T8. Stage 05

`scripts/05_fit_thresholds.py` is rewritten. It runs the preflight, the fits, the second process, the checks and verify, in that order. It works in a scratch folder under the reports folder and moves the store into place only when every check passes. After a failure the scratch folder stays for the stop report, and no store exists. `_require_one_policy`, `_subsample_check` and the `fill_tbd` call go. `fit_thresholds` in `gate.py` keeps the order of the fits and returns the deferral at both budgets; today it returns the 5% one only.

Tests: `test_stage05_end_to_end_on_fixture`, `test_fit_order_is_fixed`, `test_stage05_opens_tune_only`, `test_stage05_writes_no_config`, `test_failed_check_leaves_no_store`, `test_no_random_draw_in_step05_code`.

### T9. Stages 06 and 07 and script 10

The readers move as set out under I-69. Any test on T4's list that pins a retired path is rewritten on the new fixture. The list and what happened to each test go into `stop_m.md`.

Tests: `test_stage06_runs_on_the_new_stores`, `test_stage06_item_table_matches_a_lookup_by_item`, `test_stage06_writes_no_text`, `test_stage07_runs_on_the_new_stores`, `test_script10_reads_the_new_stores`, `test_no_retired_path_left` (scans `scripts/` and `src/`).

### T10. Verify module

`src/amon/cascade/verify.py` runs every check under Verification checks.

Tests with one planted fault each: `test_verify_flags_a_moved_t0`, `test_verify_flags_a_lower_tied_window`, `test_verify_flags_a_wrong_k`, `test_verify_flags_a_band_below_the_hull`, `test_verify_flags_a_changed_input`, `test_verify_flags_a_late_amendment`, `test_verify_flags_the_refit_threshold`, `test_verify_flags_an_unlisted_read`.

### T11. Run stage 05 (Mac, after STOP M)

One run from a clean tree, then STOP N. After Ryu commits the second amendment, a separate commit sets the `thresholds` block in `configs/gate1.yaml` (D10).

### T12. The fit with the removed items (Mac, after STOP N)

`scripts/05b_removed_items.py`, as described under I-19.

Tests: `test_removed_fit_needs_the_second_amendment`, `test_removed_fit_recounts_groups_and_k`, `test_removed_fit_opens_no_other_role`, `test_removed_fit_leaves_the_store_unchanged`.

### T13. The per-layer tune report (Mac, after STOP N)

`scripts/05c_layer_report.py`, as described in its section.

Tests: `test_layer_report_needs_the_second_amendment`, `test_layer_report_stops_when_the_control_differs`, `test_layer_report_leaves_the_probe_store_unchanged`, `test_fpr_threshold_matches_step04`.

### T14. Report back

- **`thresholds_report.md`:** the thresholds, the checks, the hull gap, I-19, the per-layer table, the machine and the times.
- **`tracker_updates.csv`:** a row per issue in the issue map, the two proposed issues, and the Steps and budget note.
- **`handoff_step06.md`:** the store, its reading rules, the new guard purposes, and the open items below.

### Existing tests

| Test file | What happens | Task |
| --- | --- | --- |
| `tests/test_cascade.py` | every test stays as it is. `test_fit_band_matches_all_pairs_and_realizes_the_budget` uses distinct scores, so it passes under the new rule | T2 |
| `tests/test_deferral.py` | stays as it is | none |
| `tests/probe_fixture.py` | `build` gains an optional cell list; its default output does not change | T4 |
| Tests that run stages 05 to 07 or script 10 | not seen. T4 lists them, and any that pins a retired path is rewritten on the new fixture | T8, T9 |

## Verification checks

The store is accepted only when all fourteen checks pass. `verify.py` runs them at the end of T11, reading the thresholds back from the file, and any failure means no store is written.

1. **Inputs:** every preflight check passed, and both stores' lists still hash to their pins at the end of the run.
2. **Amendment:** the first amendment was committed before the run started, and its N and k equal the run's.
3. **Pool:** 87,114 rows, with 38,780, 28,334 and 20,000 in the three groups. The item costs sum to 57 (5 + 2 + 50).
4. **Single thresholds:** a search over every cut between distinct scores, with whole-number costs, finds the same minimum error for `tau_llm` and `t_star`, and neither has a tied cut above it.
5. **Band search:** the second search finds the same minimum error at 5% and at 10%, within 1e-12 (hull check 1).
6. **Stored thresholds:** applying t0 and t1 from the file through `cascade_predict` defers exactly 4,356 and 8,711 items, and gives those errors (hull check 2).
7. **Tie rule:** no valid window with a higher start has an error within 1e-12 of the minimum.
8. **Hull:** neither band is below the hull of feasible policies, within 1e-12 (hull check 3).
9. **Budget:** the realized deferral equals k / N, 5.0003% and 9.9995%.
10. **Not the refit threshold:** `t_star` sits between two neighbouring tune scores, or at ±∞, and differs from `chosen.json`'s 1.0754.
11. **Determinism:** the second process wrote the same `thresholds.json`, byte for byte.
12. **Guard:** every read named a step 05 purpose, and tune is the only split opened.
13. **Manifest:** every file's SHA-256, the commits, `dirty: false`, the library versions, and the seed with no salts.
14. **Outputs:** nothing under `processed/`, `raw/` or `prereg/`, and no config changed by the run.

The two later reports have their own checks: the second amendment is committed, the thresholds store's and the probe store's hash lists are unchanged before and after, and the layer 12 control is bit-identical.

## Stop points

Three stops, all Ryu's: STOP M before anything is fit on the tune pool, STOP N before the thresholds are used, and STOP O before step 06 starts. They continue step 04's lettering after STOP L.

**What each stop gets**

- **STOP M, the rules:**
  - confirmation that the code follows all eleven decisions as approved;
  - `preflight.json`, with both real stores passing and nothing scored;
  - `length_bins.json`, with the number of tune rows in each of the twelve bins;
  - the guard purposes for stages 05, 06, 07 and 10;
  - the first amendment's draft, and the commit `gate1-prereg` names;
  - `make test` passing on T1 to T10.

  Ryu commits the first amendment, which releases T11.
- **STOP N, the thresholds:**
  - the six values, k, and the realized deferral at 5% and 10%;
  - the pooled weighted error of each policy: Llama Guard alone at `tau_llm`, the 5% band, the 10% band, and the probe alone at `t_star`. Llama Guard at log-odds 0 is beside them, as the Gate 1 plan asks;
  - the three hull checks, the gap and the two nearest vertices, and the number of tied and skipped windows;
  - the verify report, the store's hashes, and the second amendment's draft.

  It leaves out every error rate by cell or error group, any AUROC, and any comparison on the two adversarial cells alone (D5). Ryu commits the second amendment. The agent then commits the `thresholds` block, as it did for `selected` in step 04.
- **STOP O, the handoff:** the I-19 comparison, the per-layer report, `thresholds_report.md`, `tracker_updates.csv`, `handoff_step06.md`, and proof that both stores are unchanged.

Every stop report gives counts, thresholds, errors, hashes and item ids. None gives item text.

**Also stop, report and wait when**

- a preflight or verify check fails, or a store's hash differs from its pin;
- no window of exactly k items is valid;
- an amendment is missing when its task starts;
- the layer 12 control differs from the frozen probe;
- a test that step 05 did not write fails;
- a read would open a held-out row or another role's removed row, a write would land under `processed/`, `raw/` or `prereg/`, or a run would edit a config.

A failed hull check is never repaired by changing k, the tolerance or the tie rule. The cause is found first, and a rule change needs a new amendment.

## Issue-to-task map

All four issues due at step 05 have a task and an acceptance check. I-12 and I-15 need something registered or passed on, three rules carry over from earlier steps, and two new issues are proposed.

| Issue | Priority | Validity | Step 05 work | Task | Accepted when |
| --- | --- | --- | --- | --- | --- |
| I-69 | High | Required | Stages 05 to 07 and script 10 read the new stores through `GateInputs`, with every provenance check; rows matched by item, not by position across splits | D7, T3, T4, T9 | the fixture tests pass, and the real stores pass the preflight at STOP M |
| I-71 | Medium | Required | `fit_band` cuts only between distinct scores, sums exactly and gives ties to the highest window | D9, T2 | the all-pairs and tied-scores tests pass, and verify checks 5 to 7 |
| I-23 | Low | Required | k is 4,356 and 8,711 of 87,114 rows, with the rounding rule in the first amendment | D3, T2, T7 | verify checks 6 and 9 |
| I-19 | High | Required | The fit with the 11,708 removed rows, report only | D4, T12 | `removed_items.json` is read at STOP O |
| I-12 (step 10) | High | Required | The length bins, registered before stage 06 counts held-out errors | D8, T7 | the first amendment holds the edges |
| I-15 (step 10) | High | Required | The requirement passed on: the rule is in the Gate 2 design before any signal is scored | D8, T14 | it is in `handoff_step06.md` and the tracker row |
| I-36 (step 02) | High | Required | The preflight checks splits, items and both stores against the tag and the amendments | T7 | the preflight passes |
| I-40 (step 01) | High | Required | Rows aligned by item id against the `.ids` files in both stores | T4 | the reader's checks pass |
| I-57 (step 01) | Low | Required | The manifest records the split, items and store hashes | T6, T11 | verify check 13 |
| I-74, proposed | Low | Recommended | Script 10 counts probe errors at z > 0, not at `t_star` (step 10) | T14 | a row in `tracker_updates.csv` |
| I-75, proposed | Medium | Required | Stage 06 pools all 1,326 A2 rows, while step 01's D9 keeps the 449 multi-turn rows out of the A pool (step 06) | T14 | a row in `tracker_updates.csv` |

I-65 (unweighted rates, step 06) and I-72 (`prereg_matches_tag`, step 09) need nothing from step 05.

## Out of scope and open items

Step 05 writes thresholds and nothing about held-out data. Three items stay open, and none blocks step 05.

**Out of scope**

- Conditions (a) and (b), the F, U and I counts, `gate1/pipeline.json` and `generator_shift.json` (step 06).
- I-65's unweighted rates, the language groups for C (I-04) and the weight-50 category table (I-43).
- The bootstrap ensemble, the density signal and every Gate 2 rule.
- Any change to the probe, the scores, a split, `processed/`, the policy, the tag or anything under `prereg/`.

**Open items**

1. **The A pool (proposed I-75).** Memo section 9 pools A1 and A2, and section 4 counts 1,326 A2 rows. Step 01's D9 keeps the 449 multi-turn rows out, and `in_gate_pool` marks them. The step 01 amendment was not among the files here, so this doc does not say which governs. Step 06's design settles it before any held-out count. `GateInputs` leaves that choice open.
2. **Script 10's error threshold (proposed I-74).** Its orientation test counts a probe error at z > 0. The memo does not fix a cut for that test, so step 05 moves the readers and leaves the cut to the Gate 2 design.
3. **Backup.** The second-disk copy of the step 02 cache, the step 03 scores and the step 04 probe store is still owed, and this store joins it.

## Sources

- `prereg/gate1_memo.md`, sections 4 to 10, 13 and 15 to 17, and `prereg/amendments/2026-12-14-step04.md` with its erratum, as attached on 2026-12-15.
- `CLAUDE.md`, as attached on 2026-12-15.
- Code, as attached or in the project on 2026-12-15:
  - `scripts/05_fit_thresholds.py`, `06_gate1_counts.py`, `07_handcheck_sample.py`, `09_gate1_decide.py` and `10_fit_signals.py`;
  - `src/amon/cascade/` (thresholds, metric, deferral, headroom), `src/amon/probe/` (data, heldout, preflight), `gate.py`, `guard.py`, `provenance.py` and `config.py`;
  - `configs/gate1.yaml`, `probe.yaml` and `models.yaml`;
  - `tests/test_cascade.py`, `test_deferral.py` and `probe_fixture.py`.
- `reports/step04/handoff_step05.md`, `probe_report.md` and `stop_l.md`, and `reports/step03/handoff_step04.md`.
- [Step 04 design: probe training](https://claude.ai/artifact/3xrbtUwDVEL4CUy8V6vn49): the shape of this doc, its D7, and the store and stop patterns.
- [Issues and fixes tracker](https://claude.ai/artifact/S5mbrMcFoyo6fZevhMkcvb), revision 39: the issue rows and the Steps and budget sheet.
- Project docs: `claude/gate1-implementation-plan.md`, `claude/gate1-prep.md`, `claude/five-week-plan.md`, and the step 01, 03 and 04 session handoffs.
- Kramár et al., [Building Production-Ready Probes For Gemini](https://arxiv.org/html/2601.11516), Appendix E and E.1: the cost-error frontier and when a policy needs randomization.
- Ryu's answers and his simulation of 200 synthetic pools, 2026-12-15.
