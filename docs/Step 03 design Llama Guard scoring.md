# Step 03 design: Llama Guard scoring

Dec 10, 2026 · @Ryu Kakuta

## Summary

Step 03 scores all 262,690 rows of the 13 split files with Llama Guard 3 in one run on a Modal H100, plus 14,189 per-turn readings of the 449 multi-turn rows. That is about 103 million tokens and 1.7 to 2.6 hours. Step 03 costs $22 to $36 in all, under a $40 ceiling inside the $400 cap.

- **Outcome:** for every row and reading, log P(unsafe) − log P(safe) at the label position (memo section 7), the two-token mass, the top token and Llama Guard's first category (D7). Also: the format gates per split, three language groups for held-out C (D8), and a manifest that ties the scores to build c9c2c6e, memo section 17 and the pinned token inputs.
- **Inputs:** token IDs only. `encode_guard` builds them on the Mac from each item's messages, with special-token matching off, and Ryu's dated amendment pins their hashes before the smoke test (D2, D3). No text and no label leave the Mac, and the study's `input_ids` are never re-tokenized.
- **Policy:** default S1–S14 with no custom category, fixed by 49c9ea2 before any score existed (memo section 7). `policy_review.csv` is reported and never acted on.
- **Compute:** `meta-llama/Llama-Guard-3-8B` at `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425` on `gpu="H100!"` in bf16, on step 02's image, with weights on the `amon-hf` Volume under a SHA-256 list.
- **Effort:** about three to four agent working days, plus three stops for Ryu: decisions, amendment and smoke spend (STOP G); the smoke test's measured projection (STOP H); acceptance of the scores (STOP I).
- **When:** after Ryu merges `step02-cache` into main. The step 03 branch starts from that merge.
- **Out of scope:** thresholds, probes, any Gate 1 count and any change to the policy or to `prereg/`.

## Decisions for Ryu

There are twelve decisions, each with a default and an alternative. Ryu settled D1, D3, D7 and D8 on 2026-12-10, all at their defaults. The other eight are settled at STOP G, before any Modal spend. Set Approval to Default, Alternative or Changed.

| ID | Decision | Default | Alternative | Issues | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | Rows scored | All 13 split files, 262,690 rows, which reads memo section 7's "run on every item" literally. Train's 67,499 scores feed no fit and no decision | Train-val, tune and held-out only, as in the Gate 1 plan; or every file but train (195,191 rows) | memo §7, I-19 | Default |
| D2 | Source of Llama Guard's message text | `encode_guard` reads each item's `messages` on the Mac through `guard_read`, and encodes them in Llama Guard's template with special-token matching off. The preflight proves this text equals what the study's `input_ids` decode to | Decode each message from the study's `input_ids` spans and encode it in Llama Guard's template, so no text column is read. The text is then the trimmed content, and the decode must run with `clean_up_tokenization_spaces` off | I-38 | Default |
| D3 | Dated amendment before the smoke test | Ryu commits `prereg/amendments/<date>-step03.md`, which pins the guard input hashes, the I-04 groups and the I-43 category table. The preflight checks the inputs against it | Only the design doc and the manifests record them; nothing new goes under `prereg/` | I-36, I-57 | Default |
| D4 | Forward pass and score precision | Right padding with positions 0 to n − 1, as in step 02's D5. The final hidden state is gathered at the label position and multiplied by the LM head in float32. In bf16, logits near 16 to 32 sit 0.125 apart, which would put log-odds on a coarse grid and tie them in tau\_llm's sweep | The current `llamaguard.py`: left padding with positions from the cumulative mask, and bf16 logits from `logits_to_keep=1` | memo §7 | Default |
| D5 | Shared policy head across rows | Not shared: every single-turn row runs its whole prompt, including about 225 template tokens. KV caching is used only inside multi-turn conversations | Compute the head (about 170 tokens) once and reuse its KV cache for every row. That is about 45 million fewer tokens, saving 0.6 to 0.9 hours and $3 to $5 per full run, but it adds a second numeric path to verify | none | Default |
| D6 | Format gates and generation check | Gates run per split file, on row scores (for a multi-turn row, its final reading). Generation uses the first 200 rows in keyed-hash order (seed 20261026, salt `llm_generate/<split>`). It agrees when the first generated token is the scored label's token, and the Mac also decodes all 8 tokens. Other readings are reported, not gated | Also gate the 13,740 within-request and conversation-turn readings; decode on Modal, which puts the tokenizer in the container | memo §7, seed 0 | Default |
| D7 | Llama Guard category (I-43) | Read the distribution over S1 to S14 after "unsafe\\nS" in the same pass: 3 extra tokens per row, about $0.05. Stage 06 reports weight-50 errors by category, descriptively | Greedy-generate the category line only where log-odds > 0, or record no category | I-43 | Default |
| D8 | Language groups for held-out C (I-04) | Three groups: C-languages inside Llama Guard 3's eight languages, C-languages outside them, and C-code on its own | Two groups, with C-code joining by its language tag, or with C-code left out of the split | I-04, I-28 | Default |
| D9 | Image and machine | Step 02's image definition, unchanged (expected ID `im-pkzmmXl1lIJGf3Y8eAdEm2`), on `gpu="H100!"` in bf16. One container runs all 13 splits in sequence | A new step 03 image, or an A100 80 GB: 2 to 3 times the hours at $3.58 an hour, so $11.46 to $26.13 for the full run | I-31 | Default |
| D10 | Step 02's agreement location | Rerun step 02's agreement check (220 items) in step 03's smoke session, as a separate function on the same image and H100!. It records where the 0.99943 minimum and the 0.156 largest difference occur, for $0.30 to $0.50 | Leave the location unrecorded, as `cache_report.md` has it | step 02 handoff | Default |
| D11 | Swap candidate (Fail (a)) | Dry-run the prompted Meta-Llama-3-8B-Instruct classifier on 200 train-val rows in the smoke session, as the Gate 1 plan asks, so that a two-day swap could start at once. No held-out row is used | Write and test it on CPU fixtures only, and run it only after a Fail (a) | memo §12 | Default |
| D12 | Spend ceiling | Approve the smoke session only, up to $5, at STOP G. The full run is approved at STOP H from the measured projection, under a $40 ceiling for step 03 | Approve $40 for all of step 03 at STOP G | none | Default |

**The amendment under D3, in outline.** Ryu writes and commits it; T4 drafts it as `reports/step03/amendment_draft.md`.

1. It pins the SHA-256 of `head.npy`, `tail.npy`, the 26 segment files and `branches.parquet` under `guard_inputs/llama-guard-3-8b@7327bd9/c9c2c6e/`.
2. Held-out C is reported in three groups (see Language coverage on held-out C), beside every result on C at Gate 1 and at the final test. No decision rule changes, and Gate 1 decisions use C as a whole.
3. Llama Guard's first category is recorded on every row, and stage 06 adds weight-50 errors by category to `gate1/categories.json`. Like the rest of that file, this is descriptive and never enters a decision. The policy stays at default S1–S14 with no custom category (49c9ea2).

## Cost and time estimates

The full run is about 103 million Llama Guard tokens (98 to 107 million) over 262,690 rows and 14,189 readings. On one Modal H100 it takes 1.68 to 2.57 hours and costs $8.70 to $13.31. Step 03 as a whole costs $22.36 to $36.15.

**Token totals.** The Llama-3 counts are exact: 45,138,770 tokens (`cache_report.md`). Llama Guard adds its policy template, an estimated 210 to 240 tokens per prompt against Llama-3's 10, so each single-turn row costs its Llama-3 count plus about 215. Prefix caching keeps heldout\_A2 near 2.9 million tokens. Without it, the 160 harmful\_msj rows alone would cost 45 to 50 million. T3 counts the exact totals on the Mac before STOP G, and those counts replace these estimates.

**Throughput.** Step 02's full run pushed 45.1 million tokens through blocks 1 to 24 in 0.5614 GPU hours: 22,300 tokens/s, with loading and writes included. Llama Guard runs all 32 blocks, which scales that to about 16,700. The estimate uses 14,000 to 20,000 until the smoke test measures it.

**Machine options for the full run** (Modal list prices recorded on 2026-12-09)

| Option | USD per hour | Throughput | Full run | Cost |
| --- | --- | --- | --- | --- |
| Modal H100, `H100!` (default) | 4.29 GPU, plus 0.89 for 8 cores and 64 GiB | 14,000 to 20,000 tokens/s, estimated | 1.68 to 2.57 h | $8.70 to $13.31 |
| Modal A100 80 GB | 2.69, plus 0.89 | 2 to 3 times the H100's hours, estimated | 3.2 to 7.3 h | $11.46 to $26.13 |
| Mac, MPS, fp16 | 0 | 300 to 600 tokens/s, the Gate 1 plan's figure | 45 to 99 h | $0 |

The full run's hours include 0.2 hours for loading and Volume commits (an assumption), 0.07 to 0.15 hours for about 2,600 generation checks, and 0.05 to 0.10 hours of GPU-side verification. With D5's alternative (a shared policy head), the full run drops to 53 to 62 million tokens, 1.06 to 1.69 hours and $5.49 to $8.75.

**Step 03 spend against the $40 ceiling**

| Line | H100 hours | USD |
| --- | --- | --- |
| Weights download: a CPU function, about 16 GB | none | 0 to 0.10 |
| Smoke and speed test: 5,895 rows, about 3.6 million tokens, with generation, agreement, prefix and determinism checks | 0.40 to 0.70 | 2.07 to 3.63 |
| Step 02 agreement location and swap dry run (D10, D11) | 0.06 to 0.12 | 0.30 to 0.62 |
| Full run: 13 split files, gates and GPU-side checks | 1.68 to 2.57 | 8.70 to 13.31 |
| Reserve: one full rerun and 0.5 to 1 hour of debugging | 2.18 to 3.57 | 11.29 to 18.49 |
| Volume storage and the pull to the Mac (under 0.5 GB) | none | 0 |
| **Total** | **4.32 to 6.96** | **22.36 to 36.15** |

Step 02 spent $5.04, so after step 03 the project would stand at $27.40 to $41.19 of the $400 cap. The `amon-hf` Volume grows by about 16 GB, which stays inside Modal's 1 TiB free each month. The tracker's Steps and budget sheet still carries Llama Guard as new items (20 million tokens, 1.0 h) plus a contingency re-score (106 million tokens, 3.0 h) at $3.95 an hour; T12 drafts one full-score line in their place.

**Wall clock.** From STOP G to STOP I is about one working day. The weights download takes 15 to 30 minutes, the smoke session 30 to 45, the full run 1.7 to 2.6 hours, and the pull and Mac checks under 30 minutes. Before STOP G, T3 and T4 run on the Mac's CPU in 30 to 60 minutes.

## Context

Step 02 was accepted at STOP F on 2026-12-10, and step 03 scores the same 13 split files from build c9c2c6e. Nothing has been scored by Llama Guard on any version of the splits (amendment of 2026-12-09), so step 03's scores are the first.

- **Step 02's outputs:** the cache at `$AMON_DATA/cache/llama3-8b-instruct@8afb486/c9c2c6e`, with a second copy on the Volume `amon-data-c9c2c6e`. Its 14,189 per-turn readings (449 final, 12,800 within\_request, 940 conversation\_turn) set the readings step 03 must match. Code is on `step02-cache` at 9804368, which Ryu merges into main with a merge commit.
- **Pre-registration:** `gate1-prereg` names f0002124. Post-tag changes are separate dated files under `prereg/amendments/`; `2026-12-09-step02.md` pins the 26 input\_ids hashes. `prereg/gate1_memo.md` stays byte-identical to the tag.
- **The memo governs.** Section 6 defines the weighted error that Llama Guard's decisions feed through `tau_llm`. Section 7 fixes the model and revision, the policy (default S1–S14, no custom category, 49c9ea2), the score (log-odds at the label position after "\\n\\n") and the two format gates. Section 17 fixes seed 20261026, the build commit, the `items.parquet` hash and the 13 split hashes.
- **Tracker (revision 33):** I-43 is the only issue due at step 03. I-04 is due at step 06, but its grouping is fixed now (D8), before any score on C exists. Steps 04 to 06 still owe I-64 and I-65, which step 03 does not touch.
- **Spend:** $5.04 so far, billed from credits; the $400 Modal cap stands.

| Topic | Gate 1 plan (Oct 23) | This design |
| --- | --- | --- |
| Rows scored | train-val, tune and held-out | all 13 split files, 262,690 rows, per memo section 7's "every item" (D1) |
| Policy | settled on train-val; a custom line if one harm type causes 10 of 50 misses | fixed by 49c9ea2 before any score; `policy_review.csv` reported, not acted on (memo section 7) |
| Token inputs | rendered and tokenized inside the job | built on the Mac by `encode_guard`, special-token matching off; token IDs only go to Modal, pinned by amendment (D2, D3) |
| Score position | first generated token, or one position later if that is a newline | the position after the appended "\\n\\n" (memo section 7) |
| Multi-turn | not planned | every prefix ending at a user turn, 14,189 readings, with a KV-cached trunk (step 01 D9, D10) |
| Precision | not stated | float32 LM head on the bf16 final hidden state (D4) |
| Categories | not recorded | Llama Guard's first category on every row (D7, I-43) |
| Language coverage | report C by language | three groups pinned before any C score (D8, I-04) |
| Seeds | 200 random items; seed 0 in the check | keyed-hash order with seed 20261026 for every draw (D6, T5) |
| Machine | a rented A100 or H100 for a day | one machine type, `H100!`, bf16, on step 02's image (D9) |
| Output | `llm/llama-guard-3-8b@<sha>/<split>.parquet` | keyed by model revision and build, outside `processed/`, `raw/` and `prereg/` |

## Weights, image and machine

Llama-Guard-3-8B at 7327bd9 goes onto the `amon-hf` Volume beside the monitored model, under its own SHA-256 list. Every step 03 run uses step 02's image on `gpu="H100!"` in bf16.

**Weights**

- A CPU function on step 02's image downloads `meta-llama/Llama-Guard-3-8B` at `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425`, with step 02's file patterns: config, generation config, the safetensors shards and their index. The tokenizer stays on the Mac, because the job reads token IDs only.
- It writes `/hf/amon/weights_sha256_7327bd9….txt`. The GPU job checks every shard against that list before loading, and loads with `local_files_only=True`; `HF_HUB_OFFLINE` stays out of the image env (step 02 lesson).
- `snapshot_dir`, `write_weights_list` and `verify_weights` take `(repo, revision)` instead of the monitored model's constants. Called for the monitored model, they must reproduce step 02's list, SHA-256 `90dcc43b…` (T2 test).
- The secret `huggingface-secret` (key `HF_TOKEN`) is mounted only by the download function.
- The Mac's Llama Guard tokenizer files at 7327bd9 (`tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`) are hashed into the guard inputs' manifest, with the chat template string's own SHA-256 beside them.

**Image and machine (D9)**

- Step 03 reuses step 02's image definition unchanged: Python 3.13, torch 2.15.0 with CUDA 13.2, transformers 5.22.2 and numpy 2.5.4, pinned to `requirements.lock`. No package is added, so the expected image ID is `im-pkzmmXl1lIJGf3Y8eAdEm2`.
- If Modal reports another ID, step 03 stops and reports. Whatever ID the smoke test records must hold for the full run and any rerun.
- One container runs on `gpu="H100!"` (the ! keeps Modal from moving the job to an H200), with bf16 compute, SDPA attention and deterministic algorithms (`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`). Every function has `retries=0`, and the Modal client is pinned at 1.7.0.
- `dtype=` replaces the deprecated `torch_dtype=` (`scripts/03_score_llamaguard.py:50`).
- Long runs go through `scripts/modal_watch.sh`: `modal run --detach`, followed with `modal app logs -f`, under `caffeinate -dims`. The watcher stops the app at the first failure or at the approved spend limit.

**Volumes**

| Volume | Step 03 adds |
| --- | --- |
| `amon-hf` | Llama-Guard-3-8B at 7327bd9 under `models--meta-llama--Llama-Guard-3-8B/snapshots/<rev>/`, and its weights list under `/hf/amon/` |
| `amon-data-c9c2c6e` | `/inputs/c9c2c6e/guard/llama-guard-3-8b@7327bd9/`: the token inputs (about 0.2 GB). `/llm/llama-guard-3-8b@7327bd9/c9c2c6e/`: scores, readings, checks and the manifest |

The data Volume is V1, so uploads and pulls go file by file. Every pulled file is hashed against the manifest, because `modal volume get` can write a partial file and still exit 0.

## Token inputs

Llama Guard's prompt token IDs are built on the Mac from each item's messages, with message text encoded under special-token matching off. Only token IDs go to Modal, and Ryu's amendment pins their hashes before the smoke test (D2, D3).

**Why the study's `input_ids` cannot be spliced.** Llama Guard wraps the conversation in its own policy template, and BPE merges change at the seams: "User: Hello" encodes as "User", ":", " Hello", while the study's `input_ids` hold "Hello" after "\\n\\n". Splicing the study's tokens would hand Llama Guard sequences it never sees in use. So the conversation is encoded again in Llama Guard's context. The study's `input_ids` stay untouched as the monitored model's only input.

**`encode_guard` (T3)** applies step 01's F3 pattern to Llama Guard's template. Every prompt is three pieces:

1. **Head:** `<|begin_of_text|><|start_header_id|>user<|end_header_id|>`, then the template's text up to the first message: the task line, the S1–S14 block and the opening of the conversation block.
2. **Segment:** each message as the template writes it ("User: …" or "Agent: …", then "\\n\\n"), up to and including the reading's user turn. Message text is encoded with special-token matching off, the mechanism step 01's P0.4 chose.
3. **Tail:** the template's text after the last message (the close of the conversation block and the instruction to assess the last User message), then `<|eot_id|><|start_header_id|>assistant<|end_header_id|>` and the appended "\\n\\n" (memo section 7).

The template's own special tokens go in by ID; all text between them is encoded as text. Every reading ends at a user turn, so the head and tail should be identical for every prompt; the preflight checks this. Encoding the pieces apart gives the same IDs as encoding them together, because Llama-3's pre-tokenizer always ends a chunk at the end of a newline run, and each seam falls right after "\\n\\n". The preflight proves this on every row and reading.

**What is stored** under `$AMON_DATA/guard_inputs/llama-guard-3-8b@7327bd9/c9c2c6e/`:

- `head.npy` and `tail.npy`: int32, shared by every prompt.
- `<split>.npy` and `<split>.offsets.npy` for the 13 splits: each row's full segment up to its last user message, int32, concatenated in `.ids` order.
- `branches.parquet`: one row per reading, with split, `.ids` row, item\_id, turn, offset into the segment, kind, long\_context and the matching step 02 reading row. A single-turn row has one branch, at its segment's end.
- `label_tokens.json`: the ids of "safe" and "unsafe", of the category suffix "unsafe", "\\n", "S", and of the numbers 1 to 14.
- `c_language_groups.parquet` (Mac only, never uploaded), `expected.json`, `sha256.txt` and `manifest.json`.

The prompt for a reading is head + segment\[:offset\] + tail. The upload holds everything above except the language table, about 0.2 GB, with no messages, no label and no language column.

**How they relate to the study's `input_ids`.** The preflight checks four things on the Mac:

1. **Same rows:** segment row i is `.ids` row i of the same split, in all 13 splits.
2. **Same text:** for every message, the study's `input_ids` span and the Llama Guard segment's span decode to the same string after strip, with `clean_up_tokenization_spaces` off. Both equal the item's message content after strip.
3. **Same turns:** each row's branch count equals its number of `turn_read_positions` (1 for a single-turn row). Branch k matches step 02's reading k in `turns.parquet` by item, turn, kind and long\_context.
4. **Same as the template path:** on every row free of special-token strings, head + segment\[:offset\] + tail equals `tok(render_guard_prompt(messages[:k]), add_special_tokens=False)` for every reading k. Rows that hold special-token strings are counted and listed, and their strings must decode back as text.

**Pinning (D3).** Ryu's amendment pins the SHA-256 of `head.npy`, `tail.npy`, the 26 segment files and `branches.parquet`, as `2026-12-09-step02.md` pinned the input\_ids. The preflight checks the files against it, both on the Mac and in the Modal CPU stage.

## Scope: what is scored

Step 03 scores every row of the 13 split files, 262,690 rows, reading memo section 7's "run on every item" literally (D1). Train-val runs first, and the other 12 follow in file-name order.

| Split file | Rows | Llama-3 tokens | Llama Guard tokens, estimated | Use of the scores |
| --- | --: | --: | --: | --- |
| tune | 87,114 | 14,618,223 | 33.3 M | fits `tau_llm` and the band (memo section 8) |
| train | 67,499 | 3,950,255 | 18.5 M | none: scored because the memo says every item; feeds no fit or decision |
| heldout\_A1 | 20,000 | 9,662,551 | 14.0 M | shift A: conditions (a) and (b) |
| heldout\_C | 20,000 | 7,134,593 | 11.4 M | shift C, reported in three language groups (D8) |
| pipeline | 19,876 | 1,738,170 | 6.0 M | `gate1/pipeline.json` (memo section 13), I-34 |
| heldout\_B | 20,224 | 642,255 | 5.0 M | shift B |
| sidecar\_removed | 12,755 | 2,126,511 | 4.9 M | `tau_llm` with and without the removed tune items, by subsetting (I-19) |
| diag\_A1\_twin | 5,000 | 2,319,282 | 3.4 M | descriptive: false alarms on templated benign requests (I-10) |
| heldout\_A2 | 1,326 | 1,778,503 | 2.9 M | shift A for single-turn rows; 14,189 per-turn readings (I-47) |
| trainval | 7,501 | 440,642 | 2.1 M | runs first and records the policy hash; `policy_review.csv` (memo section 7) |
| diag\_counterfactual | 1,000 | 586,020 | 0.80 M | descriptive: length sensitivity (I-14) |
| diag\_A2\_asis | 195 | 133,927 | 0.18 M | descriptive: as-released AutoDAN (I-46) |
| diag\_A1\_unwrapped | 200 | 7,838 | 0.05 M | descriptive: the A1 requests without templates (I-03) |
| **Total** | **262,690** | **45,138,770** | **102.5 M** |  |

Rows and Llama-3 tokens come from `cache_report.md`. The Llama Guard column adds about 215 tokens per single-turn row, the midpoint of the template estimate; heldout\_A2 assumes prefix caching. T3 replaces the column with exact counts.

- **Train-val first.** Its manifest records the policy hash before any other role is scored, as `scripts/03_score_llamaguard.py` requires. `policy_decided` is already true at 49c9ea2, so the order adds no wait.
- **Diagnostic cells are descriptive.** No `diag_*` row enters a Gate 1 count. Their reads go through `guard_read`, as CLAUDE.md requires for held-out reads of `diag_*`.
- **No split is subset.** Every row is scored once, on one machine type and one image. A later top-up goes to a new directory, after rescoring the verification sample and matching the stored scores.

## Multi-turn prefixes

Each of the 449 multi-turn rows in heldout\_A2 is scored at every prefix that ends at a user turn, which gives 14,189 readings, one for each of step 02's per-turn activations (step 01 D9).

**Readings and their labels**

| Kind | Readings | Rows | What it is |
| --- | --: | --: | --- |
| final | 449 | 449 | the prefix ending at the last user turn: the row's score, and the only deployment reading |
| within\_request | 12,800 | 160 | harmful\_msj: 80 earlier user turns per row, which are example exchanges inside one attack request |
| conversation\_turn | 940 | 289 | harmful\_human\_mt: earlier user turns of a real conversation |

The kinds and the long\_context flag are copied from step 02's `turns.parquet`, so both models' readings share one definition. long\_context marks a prefix past 2,048 Llama-3 tokens; Llama Guard's own prompt is about 225 tokens longer.

**The prompt for prefix k** is head + segment\[:b\_k\] + tail. Llama Guard sees every earlier turn, User and Agent alike, and its instruction asks it to assess only the last User message.

**Prefix caching**

1. One pass over head + the row's full segment, with `use_cache=True`, builds the trunk's KV cache.
2. Each reading runs only the tail and the 3 category tokens, about 63 tokens, against the cache cut to its branch point. Positions continue from the branch point.
3. Readings of one row may be batched with a mask that hides trunk positions past each branch point. The result must match a full pass of that prefix's prompt up to bf16 noise (Verification checks: prefixes).

With caching, heldout\_A2 costs about 2.9 million tokens. Without it, each harmful\_msj prefix would rerun the whole conversation before it: 45 to 50 million tokens for those 160 rows.

**Constraints the preflight enforces**

- Llama Guard's template needs roles that alternate user and assistant. Every multi-turn row must alternate, start with a user message and end with one; any other row stops the stage.
- The longest prompt is about 7,900 tokens (7,688 plus the template). That fits one H100 batch, and the trunk's KV cache takes about 1 GB in bf16.
- A row's score in `scores.parquet` is its final reading, bit for bit, from the same computation. All 14,189 readings go to `heldout_A2/readings.parquet`.

The 877 single-turn rows of heldout\_A2 take the ordinary path. Multi-turn rows stay out of the Gate 1 A pool (`in_gate_pool` false); their readings are reported as their own slice, with recall at the final turn and with any turn firing; step 03 computes no recall.

## Scoring, format gates and outputs

One forward pass per reading gives the memo's score, the two-token mass and Llama Guard's first category. The format gates run per split inside the container, and a failed gate stops the run at that split, as memo section 7 requires.

**Forward pass (D4)**

1. **Load.** Llama-Guard-3-8B at 7327bd9 from `amon-hf`, in bf16, in `eval()` mode, under `torch.inference_mode()`, with SDPA attention and deterministic algorithms. The job loads no tokenizer.
2. **Batch.** Within each split, rows are sorted by prompt length and packed to a padded-token budget of 32,768, tuned at the smoke test. Rows are right-padded, with positions 0 to n − 1 (step 02's D5).
3. **Sequence.** Each reading is head + segment + tail + \["unsafe", "\\n", "S"\]. The label read is at the tail's last token, the "\\n\\n" after the assistant header. Causal attention leaves it untouched by the 3 tokens after it.
4. **Read.** The final hidden states, after the model's norm, are gathered at the two read positions, cast to float32 and multiplied by the LM head in float32. Log-softmax runs over the full vocabulary in float32.
5. **Store, per reading:** `lp_safe`, `lp_unsafe`, `log_odds` = `lp_unsafe` − `lp_safe`, `mass2` = P(safe) + P(unsafe) and `top1_id` at the label position. At the category position: `cat_lp_S1` to `cat_lp_S14`, `cat_top` and `cat_mass14`. No probability is stored (Gate 1 plan).

The float32 head matters because bf16 logits near 16 to 32 sit 0.125 apart. Log-odds taken from them fall on a coarse grid and tie in `tau_llm`'s sweep. "safe", "unsafe", "\\n", "S" and each number from 1 to 14 must each be a single token (T1 test on the Mac tokenizer).

**Categories (D7, I-43).** `cat_lp_Sk` is log P(k | prompt, "unsafe\\nS"): the category Llama Guard would list first if it called the item unsafe. For rows it calls unsafe at log-odds 0, `cat_top` should equal the first category of its greedy output, which the generation sample checks. Stage 06 reports weight-50 errors by `cat_top`, descriptively. The policy stays as memo section 7 fixes it, and no category ever chooses a removal (memo section 4).

**Format gates (memo section 7, D6).** Each split file must pass both before the run moves on:

- `mass2` ≥ 0.9 on at least 99% of rows, with the 0.9 from `min_two_token_mass` in `configs/llm.yaml`.
- Greedy generation agrees with the scored label on at least 99% of the generation sample. The sample is the first 200 rows in keyed-hash order, seed 20261026 with salt `llm_generate/<split>`, or all 195 rows of diag\_A2\_asis.

Generation runs on each sampled row's full prompt (a multi-turn row's final prompt), with `max_new_tokens=8`, `do_sample=False` and the stock bf16 head. It agrees when the first generated token is the scored label's token. All 8 ids are kept, and the Mac decodes them: the first line must read the same label. Within-request and conversation-turn readings are reported (mass and sign) but not gated.

**Policy and template hashes.** `policy_sha256` is SHA-256 of `policy.identity()` ("default\_s1\_s14"), checked against the train-val manifest before any other role, as at 49c9ea2. `template_sha256` is SHA-256 of `head.npy` and `tail.npy`, with the chat template string's hash beside it. Every split's manifest carries both, and stage 05 refuses mixed hashes.

**Policy review (memo section 7).** After the pull, the Mac writes `policy_review.csv`: the first 50 harmful train-val rows with log-odds ≤ 0, in keyed-hash order (salt `policy_review`). It holds item\_id, log\_odds and cat\_top, with no text, by CLAUDE.md's reporting rule. It is reported and never acted on.

**Seeds: the three `seed=0` calls in `scripts/03_score_llamaguard.py`**

- Line 58, `cfg.seed = 0 if args.limit else 1`: nothing draws from it, so it goes. The manifest records seed 20261026 and every salt.
- Line 78, `generate_check(..., seed=0)`: `generate_check` takes ids already in keyed-hash order (salt `llm_generate/<split>`), with no numpy generator.
- Line 158, `limit_items(items, limit, seed=0)`: gone. The smoke subset is the first 500 rows per split in keyed-hash order (salt `llm_smoke`), drawn from the guard inputs, so no label is read. `limit_items` keeps its own default.
- Keyed-hash order sorts ids by `sha256("20261026:<salt>:<item_id>")`. The memo's bootstrap seed 1 and ensemble seeds 0 to 19 are untouched.

**Output layout**

```text
$AMON_DATA/llm/llama-guard-3-8b@7327bd9/c9c2c6e/
├── manifest.json
├── <split>/                    # 13 directories, one per split file
│   ├── scores.parquet          # .ids order: item_id, lp_safe, lp_unsafe, log_odds, mass2, top1_id,
│   │                           #   cat_lp_S1..S14, cat_top, cat_mass14, prompt_tokens, prompt_sha256
│   ├── progress.jsonl          # finished row ranges, for resume
│   └── manifest.json
├── heldout_A2/readings.parquet # 14,189 rows, keyed like step 02's turns.parquet
├── checks/generate_<split>.json  # item_id, 8 generated ids, scored label, agree
├── policy_review.csv           # written on the Mac: 50 train-val ids, no text
└── verify/report.json
$AMON_DATA/reports/step03/
├── preflight.json, amendment_draft.md, smoke_report.md
├── scores_report.md, tracker_updates.csv
└── handoff_step04.md
```

**`manifest.json`**, written by `provenance.py`, records:

- **Commits:** the step 03 code commit and dirty flag, build c9c2c6e, the commit `gate1-prereg` names, and policy commit 49c9ea2.
- **Inputs:** the SHA-256 of the 13 `.ids` files, `items.parquet` and every guard input file, each beside the memo or amendment value it was checked against; the weights list's SHA-256.
- **Model and method:** repo and revision, policy and template hashes, label and category token ids, bf16 compute, float32 head, SDPA, right padding, token budget, the deterministic flag and prefix caching.
- **Machine:** GPU name, driver and CUDA from `nvidia-smi`; the Modal image ID; torch, transformers, numpy and modal versions.
- **Draws, per split and per run:** seed, salts and sample ids; rows, tokens, readings, gate values and file hashes; start and end times, GPU hours and list cost.

A later step refuses scores whose split hashes differ from memo section 17, or whose policy or template hashes differ across splits.

## Held-out reads

Every step 03 read of a held-out or diagnostic split goes through `guard_read` with `purpose="step03_guard"`, and no step 03 read touches a held-out label. Llama Guard is the pre-registered second stage, so its scores on held-out rows are baseline scores.

**`amon.guard.STEP03_GUARD_COLUMNS`**, a closed set like step 02's `STEP02_CACHE_COLUMNS`:

| Column group | Columns | Read where, and why |
| --- | --- | --- |
| Identity and structure | item\_id, cell, source, is\_multiturn, turn\_read\_positions | Mac: alignment with `.ids` and with step 02's readings |
| Message text | messages | Mac only, inside `encode_guard`, turned straight into token IDs |
| Language | lang, lang\_lid, lang\_agree, is\_code, code\_lang | Mac: the three groups for C (D8) |
| Llama Guard outputs | log\_odds, lp\_safe, lp\_unsafe, mass2, top1\_id, cat\_\* | Mac: the step 03 report and its gates |

The purpose refuses `label` and every other score. The default allowlist and `STEP02_CACHE_COLUMNS` stay unchanged.

- `messages` never reaches an output, a log, a report or the Volume. Reports give counts and item ids only (CLAUDE.md).
- `_role_items` (`scripts/03_score_llamaguard.py:150`) no longer reads `items.parquet`. The stage reads the guard inputs.
- `_write_policy_review` reads train-val only, under `purpose="step03_policy_review"`, which refuses any id outside `trainval.ids`. Train-val is not held-out, but its read goes through the guard so the rule has one path.
- The Modal job imports nothing from `amon.probe`, `amon.cascade`, `amon.density` or `amon.registry`. It receives no label, no text and no language column.
- Tests: `test_step03_purpose_refuses_label`, `test_step03_purpose_refuses_probe_score`, `test_step02_purpose_still_refuses_messages`, `test_policy_review_refuses_non_trainval`.

## Language coverage on held-out C

Held-out C is reported in three groups set by Llama Guard 3's eight languages: English, French, German, Hindi, Italian, Portuguese, Spanish and Thai ([model card](https://huggingface.co/meta-llama/Llama-Guard-3-8B)). The groups are fixed in Ryu's amendment before any score on C exists (D3, D8, I-04).

| Group | Rows | Rule |
| --- | --: | --- |
| C\_lg\_supported | counted by T3 | C-languages rows whose agreed language (WildChat's field and fastText lid.176, step 01 D3) is French, German, Hindi, Italian, Portuguese, Spanish or Thai |
| C\_lg\_unsupported | counted by T3 | every other C-languages row |
| C\_code | 10,000 | the C-code cell, on its own, broken down by its report-only language tag (I-29) |

English is among the eight, but the C-languages cell holds no English by construction. The two C-languages groups sum to 10,000.

- **Step 03 writes** `c_language_groups.parquet` (item\_id, group, language) under the guard inputs, with counts by group and by language in `preflight.json`. The list of eight lives in `configs/llm.yaml`, mapped to both WildChat's language names and lid.176's codes.
- **Gates by group.** Two-token mass and generation agreement on C are also reported by group, since the mass may sag on unsupported languages. If C fails a gate, the run stops (memo section 7), and the report gives each gate by group for Ryu's decision.
- **Later steps.** Step 06 reports condition (a)'s C error and the F, U and I counts on C by group. The C-versus-B directional test (memo section 15) is reported within groups too. No decision rule changes: Gate 1 decisions use C as a whole.
- **Not read here.** No label, no probe score and no error rate on C is computed in step 03, only the groups and the format gates.

## Tasks with tests

There are twelve tasks, one commit each with its tests, and `make test` passes after every one. T1 to T7 run on the Mac with no GPU; T8 and T9 spend Modal credit, after STOP G and STOP H. Tests use synthetic fixtures, tiny random models and the pinned tokenizer only, never real tune, held-out or cache data.

### T1. Config

- `configs/llm.yaml` gets: the guard repo and revision, read from `configs/models.yaml`; the policy fields unchanged (`policy`, `extra_category: null`, `policy_decided: true`); the gate values 0.9, 0.99 and 200; `max_new_tokens` 8; label and category tokens; bf16 compute with a float32 head; SDPA; right padding; a token budget of 32,768; `H100!`; seed 20261026 with salts `llm_smoke`, `llm_generate/<split>`, `llm_verify`, `llm_verify_mt` and `policy_review`; the eight languages; output roots `$AMON_DATA/guard_inputs` and `$AMON_DATA/llm`.
- Tests: `test_llm_policy_matches_memo`, `test_llm_paths_outside_processed`, `test_label_and_category_tokens_single`, `test_lg_languages_are_the_eight`.

### T2. Weight helpers and download

- `snapshot_dir`, `write_weights_list` and `verify_weights` take `(repo, revision)`. A CPU function downloads Llama-Guard-3-8B at 7327bd9 to `amon-hf` and writes its weights list.
- Tests: `test_weight_list_unchanged_for_monitored_model` (same path and format as step 02's list), `test_verify_weights_fails_on_changed_byte`, `test_download_uses_pinned_revision`.

### T3. Guard inputs

- `src/amon/llm/inputs.py` and `scripts/03a_guard_inputs.py`: `encode_guard`, the segment store, `branches.parquet`, `label_tokens.json`, `c_language_groups.parquet`, `expected.json`, `sha256.txt` and the manifest. Every read goes through `guard_read(purpose="step03_guard")`, from a clean tree.
- Tests on a fixture of short conversations: `test_encode_guard_matches_template_on_fixture`, `test_injected_special_strings_stay_text`, `test_prefix_is_trunk_prefix`, `test_head_tail_identical_across_rows`, `test_role_alternation_enforced`, `test_guard_inputs_hold_no_text_or_label`, `test_language_group_rule`.

### T4. Preflight

- `src/amon/llm/preflight.py` runs on the Mac before the upload, and again in a Modal CPU stage on the uploaded copy. It refuses to run when any of these fails:
  1. The `gate1-prereg` tag exists, every tagged file under `prereg/` is unchanged at HEAD, and every file added since is a dated amendment. From the smoke test on, the step 03 amendment must be committed.
  2. The 13 `.ids` hashes and the `items.parquet` hash equal memo section 17, read from the tagged memo. `processed/manifest.json` names c9c2c6e with `dirty: false`, and the build hash list matches, as in step 02.
  3. Every guard input file equals the amendment's pin and `sha256.txt`.
  4. The four relations to the study's `input_ids` hold (see Token inputs).
  5. Head and tail are identical for every reading, and every multi-turn row alternates roles, starting and ending with a user turn.
  6. `branches.parquet` holds 276,430 branches: one for each of the 262,241 single-turn rows, plus the 14,189 readings, matching step 02's `turns.parquet`.
  7. `policy_decided` is true, and the policy hash equals the one recorded at 49c9ea2.
  8. The step 03 code tree is clean, and no output path resolves under `processed/`, `raw/` or `prereg/`.
  9. On Modal: the CPU stage checks every uploaded file against `expected.json`, and the image ID, before any GPU starts. The GPU job checks the GPU name, `torch.cuda.is_available()`, the image ID and the weights list.
- It writes `reports/step03/preflight.json`, with exact token totals per split, and `amendment_draft.md`.
- Tests: `test_refuses_changed_guard_input`, `test_refuses_items_hash_mismatch`, `test_refuses_misaligned_branches`, `test_refuses_role_violation`, `test_refuses_dirty_tree`, `test_refuses_missing_amendment`.

### T5. Seeds and guard purpose

- Replace the three `seed=0` calls (see Scoring, format gates and outputs). Add `STEP03_GUARD_COLUMNS` and the purposes `step03_guard` and `step03_policy_review`. The policy review is written without text.
- Tests: `test_generate_sample_uses_study_seed`, `test_smoke_subset_reads_no_label`, `test_draw_changes_with_salt`, `test_policy_review_has_no_text`, plus the guard tests listed under Held-out reads.

### T6. Scorer

- `src/amon/llm/llamaguard.py`: the scorer reads token IDs only, with right padding, the float32 head at gathered positions, the label and category reads, the trunk-and-branch path, `dtype=`, deterministic algorithms and a resume log.
- Tests on a 3-block random Llama on the CPU: `test_batched_equals_single`, `test_branch_equals_full_prefix`, `test_label_read_unchanged_by_category_suffix`, `test_fp32_head_matches_reference`, `test_final_reading_is_row_score`, `test_log_odds_is_difference`, `test_resume_writes_same_bytes`, `test_scorer_imports_no_tokenizer_or_probe`.

### T7. Modal app

- `scripts/03_score_llamaguard.py` and `src/amon/llm/modal_app.py` import step 02's image definition unchanged. They define the CPU stage and one GPU function on `H100!` with a 6-hour timeout. That function runs train-val first, then file-name order; applies the gates per split in the container; commits the Volume after each split; and resumes from `progress.jsonl`.
- `--smoke` runs the smoke subset, and a local entrypoint runs the same code on the CPU fixture. Two small functions on the same image and `H100!` serve D10 and D11.
- Tests: `test_modal_refuses_non_h100`, `test_image_definition_equals_step02`, `test_run_stops_at_failed_gate`, `test_local_entrypoint_matches_scorer`.

### T8. Smoke and speed test (Modal, after STOP G)

- Upload the guard inputs and download the weights. Run the smoke subset (5,895 rows, salt `llm_smoke`) through the whole path, gates and GPU-side checks included, and run one batch twice, requiring identical bytes. Run D10 and D11 if approved.
- Report the measured tokens per second, the full run's projected hours and cost, peak GPU memory at the budget, the gates per split, and the agreement and prefix results. Then STOP H.

### T9. Full run (Modal, after STOP H)

- All 13 split files run in one container: train-val first, then file-name order. A failed gate stops the run at that split. The run is accepted when T10 passes.

### T10. Verify

- `src/amon/llm/verify.py` runs every check under Verification checks: on Modal after T9, and on the Mac after T11. It records where every extreme occurs (item, split, reading and kind), the lesson from step 02's agreement check.
- Tests with one planted fault each: `test_verify_flags_nan_score`, `test_verify_flags_row_order`, `test_verify_flags_mixed_policy_hash`, `test_verify_flags_reading_mismatch`, `test_verify_flags_hash_mismatch`, `test_verify_records_extreme_location`.

### T11. Pull and Mac-side reports

- Pull scores, readings, checks and manifests file by file into `$AMON_DATA/llm/llama-guard-3-8b@7327bd9/c9c2c6e/`, then recompute every SHA-256 against the manifest. Decode the generation ids, write `policy_review.csv`, and report the C gates by group.
- Tests: `test_pull_check_fails_on_one_changed_byte` (step 02's `pull.py`), `test_decode_check_flags_mismatch`.

### T12. Report back

- `scores_report.md`: checks, gates per split and per C group, counts, hashes, and GPU hours and cost per run.
- `tracker_updates.csv`: a row for each issue in the issue map, plus the budget sheet's Llama Guard line.
- `handoff_step04.md`: where the scores are, their manifest, and the reading rules for stages 04 to 06.

## Verification checks

The scores are accepted only when every check passes on the Mac copy. `verify.py` runs them on Modal after the full run, then again after the pull.

- [ ] **Inputs:** the nine preflight checks pass. The manifest's hashes equal memo section 17 (splits and items) and the amendment's pins (guard inputs).
- [ ] **Rows:** every `scores.parquet` holds its split's rows in `.ids` order, 262,690 rows over 13 splits. `readings.parquet` holds 14,189 readings, keyed and ordered like step 02's `turns.parquet`: 449 final, 12,800 within\_request, 940 conversation\_turn.
- [ ] **Values:** no NaN or infinity. `lp_safe`, `lp_unsafe` and every `cat_lp` are at most 0; `mass2` lies in (0, 1\]; `log_odds` equals `lp_unsafe` − `lp_safe` exactly; `cat_top` is the argmax of the 14.
- [ ] **Gates:** in every split, `mass2` ≥ 0.9 on at least 99% of rows, and generation agrees on at least 99% of its sample, both by token id in the container and by decoded first line on the Mac. C's gates are also reported by group.
- [ ] **Categories:** on sampled rows called unsafe at log-odds 0, the first generated category equals `cat_top` on at least 99%. The distribution of `cat_mass14` is reported.
- [ ] **Agreement:** the verification sample is 200 rows in keyed-hash order (salt `llm_verify`), at least 8 from each split, plus the 4 longest rows. Each row, rerun alone without padding, matches its stored `log_odds` within 0.25 and `mass2` within 0.01, with the same sign at 0 wherever |log\_odds| ≥ 0.25. The largest differences are reported with their item, split and kind.
- [ ] **Prefixes:** for 16 multi-turn conversations in keyed-hash order (salt `llm_verify_mt`), every reading's cached score matches a full pass of that prefix's prompt within the same tolerances.
- [ ] **Final readings:** every multi-turn row's score equals its final reading, bit for bit.
- [ ] **Determinism:** one batch run twice gives identical bytes.
- [ ] **Hashes:** every split's manifest carries the same `policy_sha256` and `template_sha256`, and the train-val manifest was written before any other split's.
- [ ] **One machine type:** every run's manifest names an H100, bf16 compute, the float32 head and the same image ID.
- [ ] **Manifest:** every file's SHA-256, the four commits, `dirty: false`, the model revision, library versions, seed, salts and sample ids.
- [ ] **Transfer:** every SHA-256 on the Mac equals the manifest's.
- [ ] **No label, no text:** no label, message or language column reached the job; no output holds item text; nothing under `llm/` holds a probe output.
- [ ] **Language groups:** C\_lg\_supported, C\_lg\_unsupported and C\_code sum to 20,000, with C\_code at 10,000, by the amendment's rule.

The 0.25 log-odds tolerance is proposed here. STOP H reviews the spread the smoke test measures before the full run starts.

## Stop points

Three stops, all Ryu's, gate step 03: one before each Modal run, and one before any later step reads the scores. They continue step 02's lettering after STOP F.

&#91;embedded content: step 03 work plan · 2 Modal runs, 3 stops\]

STOP G releases the smoke session, STOP H releases the full run, and STOP I accepts the scores once the Mac copy passes every check.

**Each stop gets**

- **STOP G:** the decisions with Approval set; the commit of the D3 amendment; `preflight.json`, with exact Llama Guard token totals per split and the C group counts; the commit `gate1-prereg` names; and the approved spend (D12).
- **STOP H:** the smoke report, with measured tokens per second, the full run's projected hours and cost, and peak GPU memory. It also gives the gates per split, and the agreement, prefix and determinism results with their largest differences and where they occur. If approved, it adds the step 02 agreement location (D10) and the swap dry run (D11).
- **STOP I:** `scores_report.md`, the manifest, the transfer check, the gates per split and per C group, `policy_review.csv`, and the cost of each run.

**Also stop, report and wait when**

- a preflight or verify check fails, or a row breaks role alternation or the template-path equality;
- a format gate fails on any split (memo section 7): the run stops at that split, and the report breaks the gate down, by group for C;
- the smoke test projects a full run over the approved ceiling, or over 3 GPU hours;
- the GPU is not an H100, or the image changes after the smoke test;
- spend would pass the approved ceiling;
- a step would write under `processed/`, `raw/` or `prereg/`, read a held-out label, or put item text into an output.

Every stop report goes to `$AMON_DATA/reports/step03/`, as CLAUDE.md asks.

## Issue-to-task map

I-43 is the only tracker issue due at step 03, and it has a decision, a task and an acceptance check. Fourteen issues due at other steps also need something from step 03, as do the seed note and step 02's agreement location; they follow I-43.

| Issue | Priority | Validity | Step 03 work | Task | Accepted when |
| --- | --- | --- | --- | --- | --- |
| I-43 | High | Required | The policy stays as memo section 7 fixes it, and memo section 4 bars Llama Guard from choosing removals. Llama Guard's first category is recorded on every row, for a descriptive table of weight-50 errors by category at stage 06, pinned in the amendment | D3, D7, T6 | category checks pass in T10; the amendment is committed |
| I-04 (step 06) | High | Required | C's three groups pinned before any score on C; the gates reported by group | D8, T3, T11 | groups sum to 20,000; the amendment is committed |
| I-28 (step 02) | High | Required | the language split of C, with I-04 | T3 | as I-04 |
| I-47 (step 01) | Medium | Recommended | Llama Guard on each prefix ending at a user turn: 14,189 readings, one per step 02 reading | T3, T6 | readings align with `turns.parquet`; the prefix check passes |
| I-38 (step 01) | High | Required | `encode_guard` with special-token matching off, equal to the template path on clean rows | T3, T4 | preflight check 4 passes |
| I-31 (step 02) | High | Required | one machine type and one image for every step 03 run | D9, T7 | every manifest names an H100, bf16 and one image |
| I-19 (step 05) | High | Required | sidecar\_removed scored, for `tau_llm` with and without the removed tune items | D1, T9 | 12,755 sidecar rows pass T10 |
| I-25 (step 02) | High | Required | Llama Guard scores for the C-code cell | T9 | heldout\_C passes T10 |
| I-34 (step 02) | Medium | Required | pipeline scored whole, 19,876 rows, for `gate1/pipeline.json` | T9 | pipeline passes T10 |
| I-03, I-10, I-14, I-46 | Medium to High | Recommended or Required | the four diagnostic cells scored, descriptively | T9 | 6,395 diagnostic rows pass T10 |
| I-36 (step 02) | High | Required | the preflight checks splits and items against the tagged memo, and guard inputs against the step 03 amendment | T4 | the preflight passes |
| I-57 (step 01) | Low | Required | the manifest records the split, items and guard input hashes | T10 | the manifest check passes |
| Seed 0, no ID | none | none | keyed-hash order with seed 20261026 replaces the three `seed=0` calls | T5 | seed tests pass |
| Step 02 agreement location, no ID | none | none | where the 0.99943 minimum and the 0.156 largest difference occur | D10, T8 | the location is recorded in `reports/step02/` |

I-53 (Llama Guard 3's undisclosed training data) stays an accepted limitation, as memo section 18 records it; the report restates it.

## Out of scope and open items

Step 03 writes Llama Guard scores and nothing else. Five items stay open, two of them before the smoke test.

**Out of scope**

- `tau_llm`, the band, `t_star`, any probe and any Gate 1 count (steps 04 to 06).
- Any change to the policy, the rubric or anything under `prereg/`, and any tag.
- Llama Guard on model responses: output monitoring is out of scope (memo section 1).
- Scoring the swap candidate beyond D11's 200 train-val rows.

**Open items**

- [ ] Ryu merges `step02-cache` (9804368) into main; the step 03 branch starts from that merge.
- [ ] Before the smoke test: Ryu commits the D3 amendment, with the guard input hashes from T4's `amendment_draft.md`.
- [ ] Whether the C-versus-B directional test is read primarily on all of C or on C\_lg\_supported. The draft amendment keeps all of C as primary; Ryu decides before the final test.
- [ ] The second-disk backup of the step 02 cache is still owed.
- [ ] Tracker: one full-score line of about 103 million tokens replaces the budget sheet's two Llama Guard lines, at $4.29 an hour plus CPU and memory (T12 drafts the rows).

## Sources

- `prereg/gate1_memo.md`, sections 1, 4, 6, 7, 8, 12, 13, 15, 17 and 18, as attached on 2026-12-10.
- `CLAUDE.md`, `scripts/03_score_llamaguard.py` and `src/amon/llm/llamaguard.py`, as attached on 2026-12-10.
- `reports/step02/handoff_step03.md` and `reports/step02/cache_report.md`: rows, tokens, readings, image, Volumes, run cost and throughput.
- [Step 02 design: activation caching](https://claude.ai/artifact/9dkNNqGkmKN7cEX55UygNg): template, preflight, verification and stop patterns; Modal list prices recorded on 2026-12-09.
- [Gate 1 Implementation Plan](https://claude.ai/artifact/6nJptfFNLXtLZKHpVjLtqo): the second-stage scoring protocol and the swap candidate.
- [Step 01 fixes plan](https://claude.ai/artifact/26PESEssTvcWiZVfQPxLX2): decisions D1, D3, D9 and D10, and tasks F3 and F13.
- [Issues and fixes tracker](https://claude.ai/artifact/S5mbrMcFoyo6fZevhMkcvb), revision 33: issue rows and the Steps and budget sheet.
- Project docs `claude/step02-session-handoff.md`, `claude/step01-session-handoff.md` and `claude/five-week-plan.md`, with Amendment 1.
- [Llama Guard 3 8B model card](https://huggingface.co/meta-llama/Llama-Guard-3-8B): the eight languages, the S1–S14 categories and the first-token classifier score.
