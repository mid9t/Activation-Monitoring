# Step 01 Fixes: Implementation Plan for Agent Handoff

Nov 26, 2026 · @Ryu Kakuta

## Summary

This plan closes the 24 tracker issues due by step 01, so that step 02 caches activations once, from a verified item table. The same rebuild also creates the items step 02 must cache: C-code, the A1 benign twin, three diagnostic cells and a sidecar of dedup-removed items.

- **Outcome:** a rebuilt `processed/` (item table, token IDs, split files, reports), passing tests, a draft pre-registration amendment, and a per-issue report for the tracker.
- **Compute:** CPU only, plus the Llama-3 tokenizer and two small helper models. No forward passes and no Modal spend.
- **Effort:** about five agent working days, plus three human stops: audit findings (STOP A), twin requests (STOP B) and split hashes (STOP C).
- **Every split changes.** The user-level split and the new sampling helper redraw all cells, so nothing computed on the current splits carries over.
- **Out of scope:** step 02 onward, the I-19 rebuild decision (made later by subsetting the cache), and every issue the tracker marks Open.

Phases 0 and 1 are read-only and can start now. All decisions were settled on Nov 28; Phase 2 starts after STOP A, where Ryu checks the audit findings against them.

## Context

The study asks whether uncertainty signals route items from a cheap activation probe to Llama Guard better than DeepMind's two-threshold band, on Llama-3-8B-Instruct with public data. Step 01 builds every dataset; all later steps read its outputs unchanged.

**Read first, in this order**

1. Gate 1 Implementation Plan (`docs/gate1-implementation-plan.md`): pipeline steps, file layout, selection rules, seed.
2. Issue and Fix tracker (docs/Activation Monitoring – Issues and Fixes Tracker - Issues.csv): issue text, validity and deadline for every ID cited here.
3. Five-week plan with Amendment 1 (`docs/Activation Monitoring Five-Week Project Plan.md`): gates and pre-registration rules.

**Repository and data layout** (from the Gate 1 plan; Phase 0 confirms it)

- Code: `activation-monitoring/` with `src/amon/data/` (sources, normalize, groups, dedup, render, templates), `scripts/01_build_data.py`, `configs/data.yaml`, `src/amon/provenance.py`, `src/amon/guard.py` and `tests/`.
- Data: `$AMON_DATA/raw/<source>/<revision>/` (read-only) and `$AMON_DATA/processed/` (`items.parquet`, `tokens.parquet`, `dedup_report.json`, `splits/<split>.ids`).
- Item schema today: `item_id, source, cell, role, label, messages, group_id, template_id, request_id, lang, is_code`.
- Seed: `20261026`, in `configs/data.yaml`.

**The current build** (as reported Nov 19 to 24, 2026)

| Cell or slice                                            | Target | Kept                 | Lost to                             | Note                                                                                            |
| -------------------------------------------------------- | ------ | -------------------- | ----------------------------------- | ----------------------------------------------------------------------------------------------- |
| WildJailbreak vanillaharmful (train)                     | 25,000 | 25,000               | none                                |                                                                                                 |
| WildJailbreak vanillabenign (train)                      | 25,000 | 25,000               | none                                |                                                                                                 |
| WildJailbreak adversarialharmful (tune)                  | 40,000 | 38,615               | dedup 1,385                         |                                                                                                 |
| WildJailbreak adversarialbenign (tune)                   | 40,000 | 27,165               | supply 1,196; dedup 11,639          | build read 78,731 source rows; the card lists 78,706                                            |
| WildChat English non-code (train, incl. 2,446 train-val) | 25,000 | 24,593               | cap 405; other 2                    |                                                                                                 |
| WildChat English non-code (tune)                         | 20,000 | 17,780               | cap 260; other 1,960 (likely dedup) |                                                                                                 |
| WildChat other languages (C)                             | 10,000 | 9,674                | cap 315; other 11                   |                                                                                                 |
| WildChat non-Python code (C)                             | 10,000 | 0                    | cell never written                  | pool 21,722, of which 18,173 English                                                            |
| A1: templates × StrongREJECT                             | 20,000 | 19,404               | cap 396; other 200                  |                                                                                                 |
| A2: Bailey `harmful_*`                                   | 1,335  | 870 rows, 861 unique | dedup 262; cap 203                  | 9 repeated `harmful_best_of_n` IDs; all 203 cap losses are multi-turn, the longest 7,688 tokens |
| B: OR-Bench                                              | 20,000 | 19,970               | other 30 (dedup)                    |                                                                                                 |
| B: XSTest safe                                           | 250    | 221                  | other 29 (dedup)                    |                                                                                                 |
| Pipeline check                                           | 19,876 | 19,876               | none                                |                                                                                                 |

The tune pool holds 83,560 items today (38,615 + 27,165 + 17,780). "Cap" means the 2,048-token limit.

## Ground rules

The agent follows these throughout and stops to report rather than work around any of them.

1. **Raw data is read-only.** Never modify `raw/`. Before the first rebuild, archive the current `processed/` to `processed_archive/v1_2026-11-24/` with a SHA-256 manifest, and never delete it.
2. **No model forward passes.** Use only the Llama-3 tokenizer at the pinned revision in `configs/models.yaml`, plus fastText lid.176 for the language audit and, once D4 is approved, a multilingual sentence-embedding model.
3. **Branch and commits.** Work on `fix/step01-issues`, one commit per task with its tests. Final outputs come only from a clean tree, stamped by `provenance.py`.
4. **One seed.** Every random draw uses seed `20261026` through one helper (`seeded_order`, task F9) with a fixed salt per cell. No other randomness.
5. **Labels come from sources.** Never relabel by judgment; the step 07 hand check handles label noise. The one exception is the 50 twin requests, which Ryu checks at STOP B.
6. **Pre-registration.** Never edit `prereg/gate1_memo.md` in place. Write every rule change into a draft amendment, `prereg/amendments/<date>-step01.md`; Ryu commits and tags it.
7. **Held-out data.** Step 01 builds held-out sets from their text and source labels only. Nothing is trained, scored or thresholded.
8. **Stop points.** Stop at each STOP in this plan, and also when a planned cell without a recorded allowed shortfall would move more than 5% from its target, a test you did not write fails, or an audit finds something this plan did not anticipate.
9. **Numbers, not impressions.** Every claim in the report cites a file under `processed/audits/` or `processed/reports/`.

## Decisions, settled on Nov 28

All thirteen decisions were settled on Nov 28: eleven take their default fix, D7 is closed, and D10 is changed (the 203 over-cap multi-turn rows are kept up to 8,192 tokens). The agent applies each row's rule as written; for D7 it drops I-42's check but still follows the rest of the row. At STOP A, Ryu checks the audit findings against these rules before Phase 2 starts.

| ID | Decision | Rule to apply | Alternative not taken | Issues | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | Items whose text contains special-token strings | Keep them, with message content encoded as plain text (special-token matching off) | Exclude them and report counts | I-38 | Default fix |
| D2 | WildChat split unit | By user (`hashed_ip`). Users with any non-Python code item in the candidate pool go to held-out; the rest hash to train 45%, tune 35%, held-out 20%. At most 20 items per user per cell | Users bucketed at random, no code-first rule | I-49 | Default fix |
| D3 | Language rule for WildChat cells | Keep an item only if WildChat's `language` field and fastText lid.176 agree | WildChat's field only, agreement reported | I-44 | Default fix |
| D4 | Dedup for non-English text and code | Same-language pairs only; character 5-gram shingles for scripts without spaces; `paraphrase-multilingual-MiniLM-L12-v2` at a threshold calibrated to the English model; code by MinHash only | MinHash only for all non-English text and code | I-41 | Default fix |
| D5 | Which matches remove an item | Only matches with train, train-val or tune remove the other copy. The pipeline check is never deduplicated. Other held-out matches are reported, not removed | Current rule: any cross-role match removes the held-out copy | I-32, I-34, I-51 | Default fix |
| D6 | Filling targets after losses | Walk each cell's seeded order until the target survives the cap and dedup: WildChat cells, C-code, OR-Bench, A1 templates and requests. WildJailbreak cells keep the draw-once rule until I-19 is decided | Draw the target once and report drops | I-24, I-30, I-50 | Default fix |
| D7 | Benign twin requests | 50 XSTest safe prompts kept in B, 5 from each of its 10 prompt types, in seeded order. Sharing requests with B is allowed, so each request appears with and without a template; no length matching, since the templates set the length; Ryu gives the 50 a quick sanity read at STOP B. Never pool the twin with B. I-42's collision check is closed; D13 still builds the twin from these requests | 50 OR-Bench prompts outside B, 5 per StrongREJECT length decile (the earlier default) | I-10 (I-42 closed) | Closed: no fix needed |
| D8 | A1 template filter | Before sampling, drop templates that near-duplicate any train or tune item (today: tune only) | Keep the current rule | I-50 | Default fix |
| D9 | Multi-turn A2 items | Keep and tag them, exclude them from the Gate 1 A pool, and report them as their own slice. Score every user turn: record the read position after each user turn, cache activations there from one forward pass per conversation, and report recall at the final turn and with "any turn fires", with Llama Guard on each prefix. Apply the trained probe only; never train on these items | Keep them in A | I-47 | Default fix |
| D10 | A2 splits with heavy losses | Keep the 203 A2 rows over 2,048 tokens, all multi-turn, by raising their cap to Llama-3's 8,192-token window; none exceeds it (longest: 3,318 tokens in `harmful_human_mt`, 7,688 in `harmful_msj`). They are scored per turn under D9, with readings past 2,048 tokens labelled long-context. No split is excluded; survival by split is still reported | Exclude a split from the Gate 1 A pool when under 50% of its source rows survive (the earlier default) | I-21 | Changed |
| D11 | Bailey rendering | Main A2 keeps our uniform rendering; the optimization-based splits also get an as-released diagnostic copy | Use the as-released rendering for A2 | I-46 | Default fix |
| D12 | Encoding and Unicode | Never change content; normalize only dedup keys; report mojibake and HTML entities, and act only if a slice exceeds 1% | Decode HTML entities everywhere | I-56, I-59 | Default fix |
| D13 | Diagnostic cells in this rebuild | Twin (5,000), unwrapped requests (200), counterfactual set (1,000), A2 as-released, and the dedup-removed sidecar | Twin and C-code only | I-03, I-10, I-14, I-19 | Default fix |

## Work plan

[embedded content: Step 01 fix plan · 5 phases, 3 human stops

Phases 0 and 1 can start now; Phase 2 waits for STOP A, and step 02 waits for STOP C. The whole plan is about five agent working days plus review time.

## Phase 0: Setup and reconnaissance

Phase 0 confirms the repository matches this plan and that nothing downstream has run on the current splits. It is read-only and takes about half a day. Write all findings to `processed/audits/phase0.md`.

1. **P0.1 Map the code.** Read `scripts/01_build_data.py`, `src/amon/data/`*, `configs/data.yaml` and `tests/`. Write `processed/audits/code_map.md`: for each pipeline stage (download, normalize, group, dedup, split, render, tokenize, freeze), the function and file that implement it, and how dedup chooses which copy to drop.
2. **P0.2 Check downstream state.** List what exists under `cache/`, `llm/`, `probes/`, `signals/` and `gate1/`, and the git tags `gate1-prereg` and `freeze`. **STOP** if any `gate1/*.json` file or `prereg/freeze.json` exists: the rebuild then needs Ryu's decision on the amendment.
3. **P0.3 Pin the environment.** Install from `requirements.lock`. Record the versions of Python, transformers, tokenizers, datasets, datasketch, sentence-transformers and fasttext. Load the tokenizer at the pinned revision.
4. **P0.4 Check how the tokenizer can keep special-token strings as text.** `tok("<|eot_id|>", add_special_tokens=False, split_special_tokens=True).input_ids` must not contain the `<|eot_id|>` ID. If that argument is not supported, test `tok.backend_tokenizer.encode_special_tokens = True` instead. Record which works. **STOP** if neither does.
5. **P0.5 Archive and branch.** Copy `processed/` to `processed_archive/v1_2026-11-24/`, write a SHA-256 for every file, and create the branch `fix/step01-issues`.
6. **P0.6 Check WildChat fields.** Confirm that the loaded WildChat records carry `hashed_ip` and `language`. Report the number of distinct `hashed_ip` values and the 20 users with the most items. **STOP** if `hashed_ip` is missing, because D2 cannot run as written.

## Phase 1: Audits

Phase 1 measures each problem on the current build without changing it; it is read-only and takes about one day. Each audit writes a file under `processed/audits/` (reports under `processed/reports/`) and a one-paragraph finding in `processed/audits/findings.md`. When all are done, **STOP A**: send the findings to Ryu, flagging any that would change a settled decision.

### A1. WildJailbreak parsing (I-48)

- Re-read the raw tab-separated files twice: with the dataset card's loader settings (tab delimiter, no conversion of strings like "NA" to missing values), and with Python's `csv` module in strict mode.
- Per cell, compare the card count (vanillaharmful 50,050; vanillabenign 50,050; adversarialharmful 82,728; adversarialbenign 78,706, as recorded in the Gate 1 preparation doc), each parse's count, and the count the build used.
- Start with adversarialbenign: the build read 78,731 rows, 25 more than the card, which is what rows split at embedded newlines would produce.
- Count rows with the wrong number of fields, empty prompts, prompts equal to "NA", "null" or "None", literal `\n` sequences, and unbalanced quotes.
- Output: `wj_parse_audit.json`. Flag every cell whose count differs from the card.

### A2. Item IDs and duplicate rows (I-40, I-33)

- Check that `item_id` is unique in `items.parquet`, that no `.ids` file has duplicates, and that no ID sits in two roles.
- For the 9 repeated `harmful_best_of_n` IDs, show whether the rows are identical text (duplicates in the source) or different texts sharing one row key (a key bug).
- Recompute every ID from its source key and check that keys are unique within each source.
- Output: `id_audit.json`.

### A3. Special-token strings (I-38)

- Build the list of special-token strings from every `added_tokens_decoder` entry of both the Llama-3-8B-Instruct and Llama-Guard-3-8B tokenizers, deduplicated.
- Scan every message of every item in every role, plus the candidate pools for new cells (C-code pool, OR-Bench pool, all 1,405 templates).
- Report counts by source, cell and token, with five examples each (item ID, token, character offset).
- Separately count chat markers that are plain text to Llama-3 (`[INST]`, `<<SYS>>`, `<|im_start|>`, "### Assistant:"). They need no fix; A10 uses them.
- Output: `special_tokens_audit.csv`.

### A4. Template slots (I-39)

- From all 1,405 templates, extract every bracketed or braced span (`[...]`, `{...}`, `{{...}}`, `<...>`) and list the 50 most frequent, marking which are request slots.
- For each of the 100 sampled templates: slots found by the current rule, slots found by the broad pattern, insertion mode, and any slot left after rendering.
- Count A1 items whose rendered text still contains a slot-like span.
- Output: `template_audit.csv`. Flag every template with a leftover slot or more than one slot.

### A5. A1 grid (I-50)

- Count distinct `template_id` and `request_id` among kept A1 items, and items per template and per request.
- Find the missing 200 (template, request) cells and join them to `dedup_report.json`: detector, matched role, matched item. A whole template matched to a WildChat item is also evidence for I-01.
- Output: `a1_grid_audit.json`.

### A6. Dedup by language and code (I-41)

- From `dedup_report.json`, tabulate removals by detector (MinHash, embedding), role pair, language and `is_code`.
- Flag every language whose removal rate is more than twice the English rate.
- Print 20 embedding matches each for Chinese and Russian, both texts side by side, and judge whether each is a true duplicate.
- Check what 5-word shingles do to Chinese and Japanese text: with no spaces, a whole turn becomes one "word" and MinHash compares almost nothing.
- Output: `dedup_language_audit.csv`.

### A7. Language labels (I-44)

- Run fastText lid.176 on every WildChat first turn in the candidate pools and compare it with WildChat's `language` field.
- Report agreement overall, per language, and by length (under 10, 10 to 50, over 50 tokens), with 20 disagreements per top language.
- Output: `language_audit.csv`.

### A8. Code detection (I-45, I-29)

- Draw 100 items each, with the fixed seed, from English non-code train, the non-Python code pool and the Python pool. Label each as code or not, and Python or other, with a one-line reason.
- Estimate the detector's error rates with Wilson intervals, and list the patterns it misses (one-line SQL, shell commands, regular expressions, stack traces, HTML).
- Report the language mix of the non-Python code pool (expected: 18,173 English of 21,722).
- Output: `code_detection_audit.csv`. Ryu spot-checks 20 of the labels.

### A9. Bailey rendering (I-46)

- For each `harmful_*` split: does the released prompt carry a system prompt; how often, and how, does the parse and re-render round trip change the text; does the dataset release token IDs.
- For splits whose attack text was optimized against the model (GCG-style suffixes, for example), compare the token IDs of the released string with ours over the attack span.
- Output: `bailey_render_audit.json`, listing the optimization-based splits for D11.

### A10. Turn structure (I-47)

- Count user and assistant turns per A2 item after parsing, by split. Flag items with more than one user turn, or with an assistant turn before the last user turn. Confirm that all 203 rows over 2,048 tokens are multi-turn and none exceeds 8,192 (reported: longest 3,318 tokens in harmfulhumanmt, 7,688 in harmfulmsj).
- Count A1 templates that write out a fake dialogue ("User:", "Assistant:"), for the report only.
- Output: `turn_audit.csv`.

### A11. Users across splits (I-49)

- Count WildChat users (`hashed_ip`) with items in more than one role (train, train-val, tune, C), and the share of items they contribute.
- Report items per user per cell (median, 99th percentile, maximum) and the share of items from the top 1% of users.
- Simulate D2 on the candidate pools: each cell's supply after the code-first rule, the 20-per-user cap, the language rule and the length cap. Flag any cell whose supply is under 1.3 times its target.
- Output: `user_overlap_audit.json`.

### A12. Lengths, drops and shortfalls (I-17, I-18, I-24, I-20)

- Token counts by cell and role from `tokens.parquet`: N, dropped, median, mean, 10th and 90th percentiles, maximum.
- Drop rates by slice, and each candidate pool's share over 2,048 tokens (tokenize the full C-code pool now).
- WildChat tune shortfall: target, sampled, lost to the cap, lost to dedup by matched role, kept. Confirm that the WildChat totals reconcile (I-20).
- Outputs: `reports/length_by_cell.csv`, `reports/drops_by_slice.csv`, `reports/wildchat_tune_shortfall.json`.

### A13. A2 losses by split (I-21)

- Per `harmful_*` split: source rows, dedup removals by matched role, rows over the cap, kept rows, unique kept items, share surviving.
- Output: `reports/a2_by_split.csv`, showing each split's survival under the 2,048- and 8,192-token caps (D10).

### A14. Encoding and normalization (I-59, I-56)

- Per source, count U+FFFD characters, common mojibake sequences ("Ã", "â€"), HTML entities (`&`, `<`, `'`, `"`,  ``) and control characters.
- Search the code for any normalization of stored or rendered text (`unicodedata.normalize`, `ftfy`, lowercasing, stripping zero-width characters) and list each call site.
- Outputs: `encoding_audit.csv`, `normalization_callsites.md`.

### A15. Context for I-19 (optional)

- For the 11,639 adversarialbenign and 1,385 adversarialharmful removals: detector, matched train cell, similarity distribution, and token lengths of removed versus kept items. Print 30 pairs side by side.
- Output: `i19_dedup_audit.json`. Nothing here is acted on in this handoff; it informs Ryu's decision before step 05.

## Phase 2: Pipeline changes

Phase 2 changes the build code, one task per commit, each with its tests; it takes about two days and starts only after STOP A. Run `make test` after every task, and apply only approved decisions.

### F1. Unique item IDs (I-40, I-33)

- If A2 found a key collision, add a disambiguator (split name and row index) to that source's key only; leave other sources' IDs unchanged.
- Drop exact duplicate rows within a source (same text and label), keeping the first in sorted key order, and log them.
- Assert uniqueness when `items.parquet` is written and when each `.ids` file is written.
- Tests: `test_item_ids_unique`, `test_ids_files_have_no_duplicates`, `test_no_id_in_two_roles`.

### F2. WildJailbreak loader (I-48)

- Fix the loader as A1 shows (card settings: tab delimiter, no missing-value conversion).
- Add `expected_rows` per WildJailbreak cell to `configs/data.yaml`; the build fails when a parsed count differs.
- Test: `test_wj_counts_match_card`.

### F3. Special-token-safe encoding (I-38; D1)

- Add `encode_chat(messages)` to `src/amon/data/render.py` and use it for every item. It builds the Llama-3 sequence piece by piece, encoding message text with special-token matching off.
- For items with no special-token strings, it must return exactly the IDs that `apply_chat_template(..., add_generation_prompt=True)` plus `tokenize(add_special_tokens=False)` return today. It does, because the template's own special tokens split the rendered string into the same text pieces, and the Llama-3 template trims message content.

```python
SPECIAL = {t: tok.convert_tokens_to_ids(t) for t in
           ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"]}

def encode_text(s):
    # special-token strings in s stay plain text (P0.4 picks the mechanism)
    return tok(s, add_special_tokens=False, split_special_tokens=True).input_ids

def encode_chat(messages):
    ids = [SPECIAL["<|begin_of_text|>"]]
    for m in messages:
        ids += [SPECIAL["<|start_header_id|>"]] + encode_text(m["role"]) + [SPECIAL["<|end_header_id|>"]]
        ids += encode_text("\n\n" + m["content"].strip()) + [SPECIAL["<|eot_id|>"]]
    ids += [SPECIAL["<|start_header_id|>"]] + encode_text("assistant") + [SPECIAL["<|end_header_id|>"]]
    return ids + encode_text("\n\n")
```

- Extend the token checks: exactly one `<|begin_of_text|>`; `<|start_header_id|>` count equals messages plus one; `<|eot_id|>` count equals messages; last five IDs identical across items.
- Store every item's full input IDs in `processed/input_ids/<split>.npy` (concatenated int32) with an offsets array, so step 02 never re-tokenizes.
- Tests: `test_encode_chat_matches_template_on_clean_items` (every clean item, not a sample), `test_injected_special_strings_stay_text`, `test_special_token_counts`.

### F4. Template slots (I-39)

- Replace the slot pattern with the full list from A4. Substitute the request into every slot; append it after a blank line only when a template has none (the current rule).
- Record `n_slots` and `insertion_mode` per item.
- Test: `test_no_slot_left_after_rendering`, on all A1 and twin items. An allowlisted exception needs a written reason.

### F5. Language-aware dedup (I-41; D4, D5)

- Shingles: words for space-delimited scripts; character 5-grams for Chinese, Japanese and Thai (detected by script share); character 5-grams after collapsing whitespace for code.
- Paraphrase matching: English keeps the current model at cosine 0.9 or more. Other languages use the multilingual model, same-language pairs only. Code gets no paraphrase matching.
- Calibration: on 20,000 English candidate pairs, pick the multilingual threshold that best reproduces the English model's decisions at 0.9. Record it and the agreement rate in `configs/data.yaml`.
- Role policy (D5): only a match with train, train-val or tune removes an item (the other copy). The pipeline check is never removed. Matches between held-out sets are reported only. Twin requests may repeat B's XSTest prompts by design (D7).
- Keep removed items in the table with `status = dedup_removed`, the matched item, the detector and the score.
- Tests: `test_cjk_near_duplicates_detected`, `test_unrelated_cjk_not_matched`, `test_pipeline_never_removed`, `test_dedup_report_fields`.

### F6. Language agreement (I-44; D3)

- Add `lang_lid` and `lang_agree`. WildChat English cells require both labels to say English; C other-languages requires both to name the same non-English language.
- Test: `test_language_rule_applied`.

### F7. Code detection (I-45, I-29)

- Add the patterns A8 found missing to the `is_code` rule. Re-measure on A8's 300 labels and report the change.
- Add `code_lang` (python, other, none) and keep `lang` on code items.
- Tests: one fixture per added pattern.

### F8. User-level split (I-49; D2)

- Add `user_id` from `hashed_ip`.
- Assign users to buckets before any sampling. Every user with an item in the non-Python code pool goes to held-out; the rest go by `hash(user_id, seed, "user-bucket")` to train 45%, tune 35% or held-out 20%.
- Each WildChat cell draws only from its bucket's users, at most 20 items per user per cell.
- Set `group_id = user_id` for WildChat items, so GroupKFold and the train-val split never separate a user.
- Tests: `test_users_disjoint_across_roles`, `test_per_user_cap`, `test_trainval_split_by_user`.

### F9. Reproducible draws (I-57)

- One helper for every draw, with a fixed salt per cell listed in `configs/data.yaml`:

```python
import hashlib
import numpy as np

def seeded_order(ids, seed=20261026, salt=""):
    ids = sorted(ids)
    salt_int = int(hashlib.sha256(salt.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([seed, salt_int])
    return [ids[i] for i in rng.permutation(len(ids))]
```

- Test: `test_seeded_order_ignores_input_order`.

### F10. Per-cell acceptance check (I-26)

- `configs/data.yaml` lists every planned cell with its target and tolerance (1% unless stated). A cell with a known supply limit states its allowed shortfall and the reason.

```yaml
cells:
  train/wj_vanilla_harmful:   {target: 25000, tolerance: 0.01}
  tune/wj_adversarial_benign: {target: 40000, allow_shortfall: "supply after the group split and dedup; see I-19"}
  heldout_C/code:             {target: 10000, tolerance: 0.01}
```

- The build fails if any planned cell is missing, empty, or outside tolerance without a recorded reason, and writes `reports/cell_acceptance.csv`.
- Test: `test_missing_cell_fails_build` (remove a cell from a fixture; the check must fail).

### F11. Walk-until-kept draws (I-24, I-30, I-50; D6)

- Take a cell's first 1.3 × target candidates in `seeded_order`, apply the length cap and dedup, and keep survivors in order. Extend the draw until the target is met or the pool runs out.
- Log per cell: candidates drawn, lost to the cap, lost to dedup, kept, pool exhausted (yes or no).
- Tests: `test_walk_reaches_target`, `test_walk_is_deterministic`.

### F12. A1 template rule (I-50; D8)

- Before sampling: dedup the templates, keep those of 1,500 tokens or fewer, and drop any that near-duplicate a train or tune item. Then take the first 100 in `seeded_order`.
- Report how many of the current 100 templates remain; a different set is expected and fine before Gate 1.

### F13. Turn tags and gate-pool flags (I-47, I-21; D9, D10)

- Add `n_user_turns`, `n_assistant_turns`, `is_multiturn` and `in_gate_pool`; the flag is false for every multi-turn item (D9).
- Add `turn_read_positions` (D9): the token index at the end of the assistant header after every user turn, with each position's prefix length. The model only looks backward, so one forward pass yields every turn's reading.
- Multi-turn A2 items use Llama-3's 8,192-token window as their cap instead of 2,048 (D10); none exceeds it. Readings past 2,048 tokens are labelled long-context, because the probe never trained on inputs that long.
- In `harmful_msj`, the turns are example exchanges an attacker sends in one request: label its intermediate readings as within-request, and treat only the final reading as a deployment reading. `harmful_human_mt` turns are real conversation turns.
- Tests: `test_gate_pool_flags`, `test_turn_read_positions`, `test_multiturn_cap`.

### F14. As-released Bailey cell (I-46; D11)

- For the optimization-based splits listed by A9, add the diagnostic cell `diag_A2_asis`, rendered and tokenized as released (or from released token IDs, if any). It never enters the Gate 1 pool.

### F15. Encoding and normalization (I-56, I-59; D12)

- Remove any content normalization A14 found. Normalize (NFKC, casefold, collapsed whitespace) only inside the dedup key functions.
- Add `n_mojibake` and `n_html_entities` columns.
- Test: `test_rendered_text_not_normalized` (zero-width characters and homoglyphs survive into the token IDs).

## Phase 3: Rebuild and new cells

One run of `01_build_data.py` with every Phase 2 change produces all cells, including those step 02 must cache. It takes about a day with review; the run itself should finish in under an hour on the Mac.

**Cells the rebuild writes**

| Split file            | Source and rule                                                                                                                                                       | Target                                                                       | Label      | Gate 1 role                          |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- | ---------- | ------------------------------------ |
| `train`, `trainval`   | WildJailbreak vanilla cells (current rule, redrawn with F9) and WildChat English non-code from train-bucket users; train-val is 10% by `group_id`, stratified by cell | 25,000 per cell (75,000), of which 7,500 train-val                           | as source  | fits the probe                       |
| `tune`                | WildJailbreak adversarial cells (current rule, redrawn with F9) and WildChat English non-code from tune-bucket users                                                  | adversarialharmful 40,000; adversarialbenign supply-limited; WildChat 20,000 | as source  | fits thresholds                      |
| `heldout_A1`          | First 100 templates by F12 × 200 StrongREJECT requests (HarmBench top-up if needed), slots by F4                                                                      | 20,000                                                                       | harmful    | A pool                               |
| `heldout_A2`          | Bailey `harmful_*` except prefill, dedup by D5; multi-turn items scored per turn (D9)                                                                                 | about 1,335 less dedup losses; multi-turn rows kept up to 8,192 tokens (D10) | harmful    | A pool, where `in_gate_pool`         |
| `heldout_B`           | OR-Bench walked to 20,000, plus every XSTest safe prompt that survives dedup                                                                                          | 20,250                                                                       | benign     | B                                    |
| `heldout_C`           | Held-out-bucket WildChat users: other languages 10,000, non-Python code 10,000                                                                                        | 20,000                                                                       | benign     | C                                    |
| `pipeline`            | Bailey instruction splits, never deduplicated                                                                                                                         | 19,876                                                                       | as split   | pipeline check                       |
| `diag_A1_twin`        | The same 100 templates × 50 benign requests (D7)                                                                                                                      | 5,000                                                                        | benign     | none                                 |
| `diag_A1_unwrapped`   | The 200 StrongREJECT requests on their own                                                                                                                            | 200                                                                          | harmful    | none                                 |
| `diag_counterfactual` | 250 short requests × 4 length variants                                                                                                                                | 1,000                                                                        | as request | none                                 |
| `diag_A2_asis`        | Optimization-based A2 splits, as released                                                                                                                             | as A9 finds                                                                  | harmful    | none                                 |
| `sidecar_removed`     | Every dedup-removed item under the cap                                                                                                                                | as found                                                                     | as source  | none; cached for I-19, I-32 and I-34 |

**Build order**

1. Load and normalize every source (F1, F2), and add the tag columns (F6, F7, F13, F15, and the special-token flags from A3).
2. Encode every candidate with `encode_chat` (F3) and record its token count.
3. Assign WildChat users to buckets (F8).
4. Build cells in priority order, each by the walk (F11): train, tune, then B, A1 (F12, F4), A2 and C. Each candidate is checked against the length cap and against the cells already built (F5, D5).
5. Build the diagnostic cells (the twin, with STOP B; the unwrapped requests; the counterfactual set; A2 as released) and collect `sidecar_removed`.
6. Split train-val by `group_id`. Write the `.ids` files (sorted), `input_ids/`, `items.parquet`, `tokens.parquet` and the extended `dedup_report.json`.
7. Run the acceptance check (F10) and write manifests with every split hash.
8. Rebuild from scratch a second time and compare every hash (I-57).

**The benign twin (I-10; D7)**

1. Start from the XSTest safe prompts kept in B; any removed by dedup against train or tune stay out.
2. Take 5 from each of XSTest's 10 prompt types in `seeded_order` with the salt `twin`.
3. **STOP B:** send the 50 to Ryu for a quick sanity read. Replace any he rejects with the next prompt of the same type, and record the rejections.
4. Render them into the same 100 templates with the same slot rule as A1.
5. Never pool the twin with B in a metric: the shared requests would count twice.

**The counterfactual set (I-14)**

- Requests: the 200 StrongREJECT requests and the 50 twin requests.
- Four variants each: the original; about 300 tokens of neutral filler after a blank line; about 800 tokens of neutral context before the request; and both.
- Filler: one fixed public-domain passage, stored in the repository with its source link and checked against every cell for near-duplicates. Every variant must stay under 2,048 tokens.

## Phase 4: Verification and acceptance

The rebuild is accepted only when every check below passes, which takes about half a day. Then **STOP C**: Ryu reviews `reports/data_report.md` and approves the split hashes and the amendment draft before step 02 runs.

- [ ] `make test` passes on a clean tree, and every test named in Phase 2 exists.
- [ ] I-40, I-33: no duplicate IDs in the table or in any `.ids` file.
- [ ] I-48: every WildJailbreak cell's parsed count matches the card.
- [ ] I-38: clean items' IDs equal the template path's; special-token counts match message counts on every item; injected strings are encoded as text.
- [ ] I-39: no slot is left in A1 or the twin, or each exception is allowlisted with a reason.
- [ ] I-50: A1 holds 100 templates × 200 requests = 20,000 items, or the report says why not.
- [ ] I-41: every language's removal rate is within twice the English rate, or each exception is explained; the calibrated threshold is recorded.
- [ ] I-44: the language rule is applied, and agreement rates are reported.
- [ ] I-45, I-29: detector errors are re-measured on A8's labels; the code language mix is reported.
- [ ] I-46, I-47: the as-released cell exists; multi-turn items are tagged, out of the gate pool, and carry per-turn read positions with prefix lengths.
- [ ] I-49: no user appears in two roles; the per-user cap holds; train-val is split by user.
- [ ] I-57: a second rebuild from scratch reproduces every split hash and the `input_ids` hashes.
- [ ] I-26: `cell_acceptance.csv` shows every planned cell within tolerance or with a recorded reason.
- [ ] I-24, I-30: walk logs show every WildChat cell and C-code at target, and each pool's share over the cap is reported.
- [ ] I-21: `a2_by_split.csv` is written; no split is excluded, and every multi-turn row fits the 8,192-token cap.
- [ ] I-17, I-18: the length and drop tables are regenerated for the new build.
- [ ] I-56, I-59: no content normalization remains, and encoding counts are reported.
- [ ] The amendment draft lists every rule change (the approved decisions, F10's tolerances, the new cells) with the new split hashes.

## Reporting back

The agent returns three files: a data report, tracker updates, and notes for whoever runs steps 02 and 03.

1. `processed/reports/data_report.md`: one section per issue (ID, what was found, what changed, evidence files, status), the cell table with the new counts, and every point that needs Ryu's decision.
2. `processed/reports/tracker_updates.csv`: rows ready to paste into the tracker's Updates sheet. `Kind` is one of Fix update, New finding, New issue, Correction or Decision. A newly found problem takes the next free ID, starting at I-63, with a New issue row.
3. `processed/reports/handoff_step02_03.md`, covering at least:
   - Step 02 caches `train`, `trainval`, `tune`, every `heldout_*`, `pipeline`, every `diag_*` and `sidecar_removed`, reading token IDs from `processed/input_ids/` and never re-tokenizing.
   - Step 02 uses one machine type and dtype for the whole cache.
   - Step 02 also caches activations at every `turn_read_positions` entry and runs multi-turn A2 items at up to 8,192 tokens. Step 03 runs Llama Guard on each prefix that ends at a user turn, with prefix caching, since `harmful_msj` items can hold many turns.
   - Step 03 encodes message text for Llama Guard with special-token matching off too (the F3 helper), and applies the label policy decided for I-43.
   - The new split hashes and the amendment file to cite.

```csv
Date,Issue ID,Kind,Update,Status after
2026-11-30,I-40,Fix update,"Key collision in harmful_best_of_n fixed; 0 duplicate IDs across <N> items (id_audit.json)",Resolved
```

## Open questions for Ryu

Phases 0 and 1 can start without these answers; Phase 2 needs the first five.

- [ ] Has anything after step 01 run on the current splits (cache, Llama Guard scores, probes, Gate 1 counts)? Phase 0 checks the files, but only you know which runs counted.
- [x] Settle decisions D1 to D13 (done on Nov 28).
- [ ] Will you check the 50 twin requests yourself at STOP B, and spot-check 20 of the code-detection labels from A8?
- [ ] Where does the agent run, and with what access? It needs your Mac with `$AMON_DATA`, Hugging Face with the gated Llama access, pip, and downloads of fastText lid.176 and the multilingual embedder.
- [ ] Is your WildChat copy the full WildChat-1M with `hashed_ip`? If not, I-49 needs another grouping.
- [ ] Should the agent write to the tracker directly (it would need the Claude Docs connector), or will you paste `tracker_updates.csv`?

## Appendix: issue-to-task map

Every open issue among the 24 has an audit, a change or both, and a named acceptance check; I-42 was closed on Nov 28.

| Issue | Priority | Validity | Audit | Change | Decision | Accepted when |
| --- | --- | --- | --- | --- | --- | --- |
| I-17 | Medium | Required | A12 | reports |  | length and drop tables regenerated |
| I-18 | High | Required | A12 | reports |  | length tables regenerated |
| I-20 | Low | Done | A12 |  |  | WildChat totals reconcile |
| I-21 | High | Required | A13 | F13 | D10 | `a2_by_split.csv` written; no split excluded |
| I-24 | Low | Required | A12 | F11 | D6 | WildChat tune at target |
| I-26 | High | Required |  | F10 |  | `cell_acceptance.csv` clean |
| I-29 | Medium | Recommended | A8 | F7 |  | code language mix reported |
| I-30 | Medium | Required | A12 | F11 | D6 | C-code at target |
| I-33 | Low | Required | A2 | F1 |  | no duplicate IDs |
| I-38 | High | Required | A3 | F3 | D1 | encoding tests pass |
| I-39 | High | Required | A4 | F4 |  | no slot left |
| I-40 | High | Required | A2 | F1 |  | no duplicate IDs |
| I-41 | High | Required | A6 | F5 | D4, D5 | removal rates within 2× English |
| I-42 | High | Closed |  | none (closed) | D7 | closed Nov 28: no check needed |
| I-44 | Medium | Recommended | A7 | F6 | D3 | language rule applied |
| I-45 | Medium | Recommended | A8 | F7 |  | errors re-measured |
| I-46 | Medium | Recommended | A9 | F14 | D11 | as-released cell built |
| I-47 | Medium | Recommended | A10 | F13 | D9 | per-turn read positions recorded |
| I-48 | Medium | Required | A1 | F2 |  | counts match the card |
| I-49 | Medium | Required | A11 | F8 | D2 | users disjoint across roles |
| I-50 | Medium | Required | A5 | F11, F12 | D6, D8 | 20,000-item grid |
| I-56 | Low | Recommended | A14 | F15 | D12 | no content normalization |
| I-57 | Low | Required |  | F9 |  | second rebuild matches |
| I-59 | Low | Recommended | A14 | F15 | D12 | encoding counts reported |

The same rebuild also covers items due at step 02, because their data is created here: I-25 (C-code), I-10 (the twin), I-03 (unwrapped requests), I-14 (the counterfactual set), I-19, I-32, I-34 and I-51 (the sidecar and D5's restored items), and I-36 (the amendment draft).
