# Step 02 design: activation caching

Dec 9, 2026 · @Ryu Kakuta

## Summary

Step 02 caches all 262,690 rows of the 13 split files, 45.1 million tokens, in one run on a Modal H100: bf16 compute, float16 storage. The cache is about 22 GB, and the full run takes 0.7 to 1.5 hours. Step 02 costs $11 to $24 in all, under a $50 ceiling inside the $400 cap.

- **Outcome:** last-token and mean vectors at layers 8, 12, 16, 20 and 24 for every row; one reading per layer at every `turn_read_positions` entry of the 449 multi-turn rows; a manifest that ties the cache to build c9c2c6e and memo section 17; a verification report.
- **Inputs:** `processed/splits/` and `processed/input_ids/` from build c9c2c6e, run 2. No re-tokenizing, no labels, and no writes under `processed/`, `raw/` or `prereg/`.
- **Compute:** one Modal container on `gpu="H100!"`; the `!` stops Modal from moving the job to an H200. The Mac holds the master copy afterwards.
- **Effort:** about three agent working days, plus three stops for Ryu: decisions and spend (STOP D), the smoke test's measured projection (STOP E) and cache acceptance (STOP F).
- **When:** after the `gate1-prereg` tag. The tag is pushed; D1's dated amendment, pinning the input\_ids hashes, is committed before the smoke test.
- **Out of scope:** step 03 (Llama Guard), any probe or score, and layers other than memo section 7's five.

## Decisions for Ryu

Eight decisions, each with a default and an alternative. All eight are settled before any Modal spend (STOP D), and D1's amendment is committed before the smoke test. Set Approval to Default, Alternative or Changed.

| ID | Decision | Default | Alternative | Issues | Approval |
| --- | --- | --- | --- | --- | --- |
| D1 | Pin the input\_ids hashes | Before the smoke test (T6), Ryu commits a dated amendment, prereg/amendments/\<date>-step02.md, with the SHA-256 of the 26 files in `processed/input_ids/` (13 token arrays, 13 offsets) from shasum -a 256. It marks the earlier amendment's fa173b0 block as superseded. The preflight then checks input\_ids against that committed amendment, as it checks splits against memo section 17 | Leave `prereg/` as it is. The preflight checks input\_ids against `processed/sha256.txt` and the run 1 archive, and only the cache manifest records the hashes | I-36, I-38, I-57 | Default |
| D2 | Machine and compute dtype | Modal `gpu="H100!"`, bf16 compute, float16 storage, one image for every step 02 run. Estimated full run: 0.7 to 1.5 hours, $3.63 to $7.53 | The Mac on MPS in fp16: no Modal spend, but 21 to 42 hours unattended, and fp16 compute can overflow where bf16 does not | I-31 | Default |
| D3 | Where the cache lives | Written to a Modal Volume during the run, then pulled to `$AMON_DATA/cache/` and re-hashed on the Mac. The Mac copy is the master for every later step; the Volume keeps a second copy, free under Modal's 1 TiB | The Volume is the only copy, and later steps run as Modal functions beside it. Nothing is pulled to the Mac | none | Default |
| D4 | Per-turn readings | A ragged store per split: `turn_L08.npy` to `turn_L24.npy`, one float16 row per reading, plus `turns.parquet`, which maps each reading to its row, turn, position, prefix length and label. Position vectors only | Also store each reading's prefix mean, up to 1.5 GB more, for a per-turn mean-pooled ablation that memo section 7 does not use | I-47 | Default |
| D5 | Padding | Right padding with positions 0 to n − 1. Every read is by index (n − 1 and the turn positions), and no query row is fully masked | The Gate 1 plan's left padding, with positions taken from the cumulative attention mask | none | Default |
| D6 | Verification sample | 200 items in keyed-hash order (seed 20261026, salt `cache_verify`), at least 8 from each split file, plus 16 multi-turn conversations with every reading checked, plus the 4 longest items | 200 items in keyed-hash order over all 262,690 rows; small splits and multi-turn rows may get none | seed 0 in verify | Default |
| D7 | One container or shards | One H100 container runs the 13 split files in sequence | Four H100 containers in parallel from one image: about a quarter of the wall time, plus 0.2 hours of model loading in each | I-31 | Default |
| D8 | Spend ceiling | Up to $50 for step 02, inside the $400 cap. The estimate is $11 to $24, one full rerun included, and STOP E shows a measured projection before the full run | Approve the smoke test only (up to $5), and the full run at STOP E | none | Alternative |

D2 reads memo section 7's "in float16" as the stored dtype. Read as the compute dtype, it would mean fp16 on the H100, with the same overflow risk as the Mac.

## Cost and time estimates

The full run is 45,138,770 tokens in 262,690 rows. On one Modal H100 it takes 0.7 to 1.5 hours and costs $3.63 to $7.53; step 02 as a whole costs $11.41 to $23.63.

Token totals are exact, from Ryu's read of `processed/input_ids/` on 2026-12-09, and the offsets give the data report's row counts for all 13 splits. Three splits hold 69.6% of the tokens: tune 14.6 million, heldout\_A1 9.7 million, heldout\_C 7.1 million. Throughput is an estimate until the smoke test measures it.

**Machine options for the full run** (Modal list prices on 2026-12-09)

| Option | USD per hour | Throughput | Full run | Cost |
| --- | --- | --- | --- | --- |
| Modal H100, `H100!` (default) | 4.29 GPU, plus 0.89 for 8 cores and 64 GiB | 10,000 to 25,000 tokens/s, estimated | 0.70 to 1.45 h | $3.63 to $7.53 |
| Modal A100 80 GB | 2.69, plus 0.89 | 2 to 3 times the H100's hours, estimated | 1.20 to 3.96 h | $4.30 to $14.17 |
| Mac, MPS, fp16 | 0 | 300 to 600 tokens/s, the Gate 1 plan's figure | 20.9 to 41.8 h | $0 |

Each Modal session adds 0.2 hours for model loading, writes and Volume commits, an assumption. The forward pass stops after block 24: 10.47 GFLOP per token. The Mac's 21 to 42 hours sit at or over the Gate 1 plan's 24-hour line for renting a GPU.

**Step 02 spend against the $50 ceiling**

| Line | H100 hours | USD |
| --- | --- | --- |
| Smoke and speed test: 5,895 rows, about 2.0 million tokens | 0.30 to 0.50 | 1.55 to 2.59 |
| Full run: 13 split files | 0.70 to 1.45 | 3.63 to 7.53 |
| Reserve: one full rerun and 0.5 to 1 hour of debugging | 1.20 to 2.45 | 6.22 to 12.71 |
| Volume storage: under 40 GB with the model weights | none | 0, inside the 1 TiB free each month |
| Pull to the Mac: 20 GiB | none | 0 to 0.80 |
| Total | 2.20 to 4.41 | 11.41 to 23.63 |

The tracker's Steps and budget sheet still prices the H100 at $3.95 an hour, and splits step 02 into new items plus a contingency re-cache; T10 drafts corrected rows. On the Mac the cache needs 21.5 GB, plus at most 1.5 GB of per-turn readings, and the Gate 1 plan asks for 60 GB free. From the tag to STOP F is about one working day; the pull alone takes 30 to 60 minutes at 50 to 100 Mbit/s.

## Context

Step 01 is built and verified at c9c2c6e, and step 02 runs only after the `gate1-prereg` tag. Every split changed in step 01, so nothing cached earlier carries over, and step 02 caches all 13 split files.

- **Build:** c9c2c6e90fd8b78e079066bae82579e966fe5830, run 2 at `$AMON_DATA/processed/`. The run 1 archive matches it on 82 of 84 files; only the manifest timestamp differs. `make test`: 194 passed.
- **Before the tag:** the open `prereg/` edits, Ryu's STOP C read, then the tag and its push (step 01 session handoff, Dec 9). The amendment still owes Ryu's dated answer on whether anything ran after step 01 on any version of the splits.
- **The memo governs.** Section 7 fixes the model (`meta-llama/Meta-Llama-3-8B-Instruct` at `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`), the default chat template with `add_generation_prompt=True` and no system prompt, `hidden_states[L]` for L in {8, 12, 16, 20, 24} in float16, and the last-prompt-token probe. The mean-pooled cache stays out of the probe. Section 17 fixes seed 20261026, the build commit, the `items.parquet` hash and the 13 split hashes.
- **Schedule and budget:** Amendment 1 of the five-week plan dates later steps from the Gate 1 decision, and step 02 comes before it. Kill criterion 3's cuts apply, but all three held-out shifts are cached, because Amendment 1 evaluates the frozen rules on all three. The tracker's $400 Modal cap stands.

| Topic | Gate 1 plan (Oct 23) | This design |
| --- | --- | --- |
| Scope | 8 split files, about 257,000 items | 13 split files, 262,690 rows: adds the four `diag_*` cells and `sidecar_removed` |
| Multi-turn | not planned; 2,048-token cap | 449 heldout\_A2 rows up to 8,192 tokens (longest 7,688), each read at every `turn_read_positions` entry from one forward pass |
| Token IDs | tokenized for the cache | read from `processed/input_ids/` (int32 plus offsets); the job loads no tokenizer |
| Machine and dtype | a rented 80 GB A100 or H100 for a day, or the Mac | one Modal machine type, `H100!`, bf16 compute, float16 storage (D2) |
| Seeds | 200 random items; the verification script uses seed 0, as does `limit_items` | keyed-hash order with seed 20261026 for every draw (D6, T3) |
| Provenance | manifest with commit, config hash, model SHA and file hashes | adds the build commit and the split, items and input\_ids hashes; refuses to run on any mismatch with memo section 17 |
| Output location | `cache/` beside `processed/` | outside `processed/`, `raw/` and `prereg/`, since from-scratch clears delete `processed/` |
| Held-out data | `guard.py` locks held-out reads | step 02 writes activations only: no label read, no probe, no score |

## Inputs and preflight

Step 02 reads token IDs and read positions only, and refuses to start unless every input matches the tagged memo. The preflight runs on the Mac before the upload, and again in the Modal container on the uploaded copy.

**Read from build c9c2c6e, run 2**

- `processed/splits/<split>.ids`: the 13 files whose row order every output follows.
- `processed/input_ids/<split>.npy` (int32 token IDs, concatenated) and `<split>.offsets.npy` (N + 1 offsets, the last equal to the token total): the model's only input.
- `processed/tokens.parquet`: each item's `token_count` and last five token IDs, for the alignment check.
- `processed/items.parquet`, these columns only: `item_id`, `source`, `cell`, `is_multiturn`, `in_gate_pool`, `turn_read_positions` with prefix lengths, and F13's reading labels where stored. Never `messages` or `label`.
- `processed/manifest.json` and `processed/sha256.txt`: build commit, dirty flag and file hashes.

**What goes to Modal.** The preflight writes `$AMON_DATA/cache_inputs/c9c2c6e/cache_inputs.parquet`: for each split and `.ids` row, the item id, offsets, token count, read positions and reading labels, with no text and no label. That file, the 26 input\_ids files, the 13 `.ids` files and a hash list, about 0.2 GB, go to the Volume `amon-data` under `inputs/c9c2c6e/`. Nothing from `raw/`, `processed_archive/` (whose archives hold secret rows) or any text column leaves the Mac.

**Reading labels.** Where F13 stored no per-reading label, the preflight derives one. In `harmful_msj` every reading before the last is within-request, and in `harmful_human_mt` each is a conversation turn; the last reading of every row is final. A reading whose prefix exceeds 2,048 tokens is also marked long-context.

**Refuse to run when any of these fails**

1. The `gate1-prereg` tag exists, every file the tag holds under `prereg/` is unchanged at HEAD, and every file added since is a dated amendment under `prereg/amendments/`.
2. The 13 `.ids` hashes and the `items.parquet` hash equal memo section 17, read from the tagged memo (`git show gate1-prereg:prereg/gate1_memo.md`).
3. `processed/manifest.json` names commit c9c2c6e90fd8b78e079066bae82579e966fe5830 with `dirty: false`.
4. Every input\_ids file matches its hash in the D1 amendment, or `processed/sha256.txt` and the run 1 archive (D1's alternative).
5. Per split: the offsets count equals the `.ids` count plus 1; each row's length equals its `token_count`; each row starts with `<|begin_of_text|>` and ends with the build's last-five tuple. diag\_A2\_asis records its own tuple instead.
6. No single-turn row exceeds 2,048 tokens, and no multi-turn row 8,192.
7. Every multi-turn row has `turn_read_positions`; the five tokens ending at each position equal the last-five tuple; positions increase; the last equals `token_count − 1`.
8. The step 02 code tree is clean, and no output path resolves under `processed/`, `raw/` or `prereg/`.
9. On Modal only: the GPU reports an H100, and for the full run the image ID equals the smoke test's.

**No held-out scoring.** The job imports nothing from `amon.probe`, `amon.cascade`, `amon.density` or `amon.registry`, and reads no label. Its reports hold integrity checks only: counts, hashes, NaN and overflow checks, rerun agreement. `guard.py` still governs every later read of held-out rows, `meta.parquet` included.

## What is cached

Every row of the 13 split files gets ten float16 vectors, and each multi-turn row also gets one vector per layer at each turn's read position. Rows follow `.ids` order.

- **Layers:** `hidden_states[L]` for L in {8, 12, 16, 20, 24}, as memo section 7 names them: the output of block L before the final norm, index 0 being the embeddings.
- **Last-token vector:** position n − 1, the `\n\n` that ends the assistant header, where generation would start. It is the probe's input.
- **Mean vector:** the average over positions 1 to n − 1, leaving out `<|begin_of_text|>`, summed in float32. Memo section 7 keeps it out of the probe; it serves the optional mean-pooled ablation.
- **Per-turn readings:** a vector per layer at every `turn_read_positions` entry of the 449 multi-turn rows, all in heldout\_A2. Each sits at the last token's template position after its user turn, so one causal pass yields them all.
- **Controls:** `meta.parquet` holds `token_count` and the L2 norm of each last-token vector per layer.

| Split file | Rows | Tokens | Mean tokens | Cache (GB) | Gate 1 role |
| --- | --- | --- | --- | --- | --- |
| tune | 87,114 | 14,618,223 | 167.8 | 7.14 | fits thresholds |
| heldout\_A1 | 20,000 | 9,662,551 | 483.1 | 1.64 | shift A |
| heldout\_C | 20,000 | 7,134,593 | 356.7 | 1.64 | shift C |
| train | 67,499 | 3,950,255 | 58.5 | 5.53 | fits the probe |
| diag\_A1\_twin | 5,000 | 2,319,282 | 463.9 | 0.41 | none (I-10) |
| sidecar\_removed | 12,755 | 2,126,511 | 166.7 | 1.04 | none (I-19, I-32, I-51) |
| heldout\_A2 | 1,326 | 1,778,503 | 1,341.3 | 0.11 | shift A, single-turn rows only |
| pipeline | 19,876 | 1,738,170 | 87.5 | 1.63 | pipeline check (I-34) |
| heldout\_B | 20,224 | 642,255 | 31.8 | 1.66 | shift B |
| diag\_counterfactual | 1,000 | 586,020 | 586.0 | 0.08 | none (I-14) |
| trainval | 7,501 | 440,642 | 58.7 | 0.61 | in-distribution report, density quantiles |
| diag\_A2\_asis | 195 | 133,927 | 686.8 | 0.02 | none (I-46) |
| diag\_A1\_unwrapped | 200 | 7,838 | 39.2 | 0.02 | none (I-03) |
| Total | 262,690 | 45,138,770 | 171.8 | 21.52 |  |

Cache size is rows × 10 vectors × 4,096 dimensions × 2 bytes. Per-turn readings add at most 1.49 GB: that is the size if all 449 multi-turn rows had 81 user turns (36,369 readings). The preflight counts the real number.

## Forward pass

Each row gets one forward pass through blocks 1 to 24, with no generation and no tokenizer. Rows run split by split, sorted by length within each split.

1. **Load.** `AutoModelForCausalLM` at revision `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2` from the weights Volume, in bf16, in `eval()` mode, under `torch.inference_mode()`. SDPA attention; deterministic algorithms on (`torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`). Blocks 25 to 32 and the LM head are dropped, since they cannot change layers up to 24.
2. **Capture with hooks.** A forward hook on each of blocks 8, 12, 16, 20 and 24 takes that block's output. On a model cut to 24 blocks, the last `hidden_states` entry can be the final norm's output rather than block 24's. Hooks avoid that, and T4 tests them against the full model's `hidden_states[L]`.
3. **Batch.** Rows fill a batch up to a padded-token budget, starting at 32,768 and tuned in the smoke test. Each row is right-padded, with positions 0 to n − 1 and an attention mask (D5). A multi-turn row runs whole; at 7,688 tokens, four fit in one batch.
4. **Read.** The last-token vector at n − 1, the mean over positions 1 to n − 1 in float32, and the per-turn vectors at each `turn_read_positions` entry. A row's final per-turn reading is its last-token vector, bit for bit.
5. **Check and cast.** Every value read must be finite and under 65,504 in magnitude before the cast to float16. On failure the job stops; that layer is stored in float32 only after Ryu agrees, recorded as a config change. bf16 values from 6.1e-5 to 65,504 in magnitude cast to float16 exactly, and float32 means round with relative error under 0.05%.
6. **Write.** One preallocated `N × 4096` float16 memmap per layer and vector, written by `.ids` row index. Each batch's finished row range goes to `progress.jsonl`, and the Volume is committed after every split. A restarted run skips finished rows and, since batches are fixed, writes the same bytes.
7. **Controls.** After each split, `meta.parquet` gets `item_id`, `token_count` and the L2 norm of each stored last-token vector per layer.

## Output layout and manifest

The cache lives at `$AMON_DATA/cache/llama3-8b-instruct@8afb486/c9c2c6e/`, keyed by model revision and data build, with the same tree on the Modal Volume. Nothing goes under `processed/`, `raw/` or `prereg/`.

```text
$AMON_DATA/
├── cache_inputs/c9c2c6e/
│   ├── cache_inputs.parquet      # per row: item_id, offsets, token_count, read positions, reading labels
│   └── sha256.txt
├── cache/llama3-8b-instruct@8afb486/c9c2c6e/
│   ├── manifest.json             # the run, fields below
│   ├── sha256.txt                # every file under this directory
│   ├── verify/                   # sample ids, per-item cosines, report.json
│   └── <split>/                  # 13 directories, one per split file
│       ├── last_L08.npy … last_L24.npy    # float16, N × 4096, .ids order
│       ├── mean_L08.npy … mean_L24.npy    # float16, N × 4096, positions 1 to n − 1
│       ├── meta.parquet          # item_id, token_count, last-token L2 norm per layer
│       ├── progress.jsonl        # finished row ranges, for resume
│       └── turns/                # heldout_A2 only in this build
│           ├── turn_L08.npy … turn_L24.npy  # float16, R × 4096, one row per reading
│           └── turns.parquet     # reading row, item_id, .ids row, turn, n_turns, position, prefix_len, kind, long_context
└── reports/step02/
    ├── preflight.json
    ├── cache_report.md
    ├── tracker_updates.csv
    └── handoff_step03.md
```

**manifest.json**, written by `provenance.py`

- Commits: the step 02 code commit and dirty flag; stage 01 build c9c2c6e90fd8b78e079066bae82579e966fe5830; the commit the `gate1-prereg` tag names.
- Inputs: the SHA-256 of the 13 `.ids` files, `items.parquet`, `tokens.parquet`, the 26 input\_ids files and `cache_inputs.parquet`, each beside the memo or amendment value it was checked against.
- Model and method: repo and revision, layers, vectors, compute dtype bf16, storage dtype float16, SDPA, right padding, token budget, deterministic flag.
- Machine: GPU name, driver and CUDA versions from `nvidia-smi`; the Modal image ID; cores and memory; torch, transformers, numpy and modal versions.
- Draws: seed 20261026, the salts, and the item ids of the verification sample and the smoke subset.
- Per split: rows, tokens, readings, each file's SHA-256, and the largest absolute value per layer from the overflow check.
- Runs: start and end times, GPU hours and cost at list price per run, and the verify result.

**Rules for later steps.** Arrays open as memmaps; tables are Parquet. A later step refuses a cache whose split hashes differ from memo section 17 or from `processed/` as it stands, so a rebuilt `processed/` cannot pass silently. A top-up goes to a new directory, on the same image and `H100!`, after re-caching the verification sample and matching the stored vectors.

## Tasks with tests

Ten tasks, one commit each with its tests; `make test` passes after every one. T1 to T5 run on the Mac with no GPU, and T6 and T7 spend Modal credit after STOP D and STOP E.

### T1. Cache config

- `configs/cache.yaml`: layers \[8, 12, 16, 20, 24\] as `hidden_states` indices; vectors last and mean; per-turn readings on; compute bf16, storage float16; SDPA; right padding; token budget 32,768; caps of 2,048 tokens single-turn and 8,192 multi-turn; GPU `H100!`; seed 20261026 with the salts `cache_verify`, `cache_verify_mt` and `cache_smoke`; output root `$AMON_DATA/cache`.
- Tests: `test_cache_layers_match_memo` (equal to memo section 7, read from the tagged memo); `test_cache_paths_outside_processed` (no output under `processed/`, `raw/` or `prereg/`).

### T2. Preflight

- `src/amon/cache/preflight.py`: the nine refuse-to-run checks, the reading labels, `cache_inputs.parquet` and `reports/step02/preflight.json`.
- Tests on a small fixture build: `test_refuses_changed_ids_file`, `test_refuses_items_hash_mismatch`, `test_refuses_misaligned_offsets`, `test_refuses_bad_turn_position`, `test_refuses_dirty_tree`, `test_cache_inputs_has_no_text_or_label`.

### T3. Seeded draws

- Replace seed 0 in the verification sample and in `limit_items` with keyed-hash order: sort item ids by `sha256("20261026:<salt>:<item_id>")`, as the fate table does. Step 03's Llama Guard check sample owes the same change; T3 leaves step 03's code alone.
- Tests: `test_verify_sample_uses_study_seed`, `test_limit_items_ignores_input_order`, `test_draw_changes_with_salt`.

### T4. Extractor

- `src/amon/cache/extract.py`: batching, hooks, reads, the overflow check, memmap writes and the resume log, as in Forward pass. It imports no tokenizer and no scorer.
- Tests on a 3-block random Llama on the CPU: `test_batched_equals_single` (every read, right-padded batch against each row alone); `test_hooks_equal_hidden_states` (a truncated model's hooks against the full model's `output_hidden_states`); `test_truncated_last_entry_is_normed` (documents the trap); `test_mean_excludes_bos`; `test_final_turn_equals_last_token`; `test_resume_writes_same_bytes`; `test_overflow_stops_job`; `test_extract_imports_no_tokenizer_or_scorer`.

### T5. Modal app

- `scripts/02_cache_activations.py` and `src/amon/cache/modal_app.py`: an image with the torch, transformers and numpy versions of `requirements.lock` (CUDA wheels); the Hugging Face token as a Modal Secret; the Volume `amon-hf` for the weights at the pinned revision, downloaded by a CPU function; the Volume `amon-data` for inputs and cache.
- One function on `H100!`, with a 6-hour timeout, checks the GPU name before it loads the model. `--limit` runs the smoke subset, and a local entrypoint runs the same code on the CPU fixture.
- Tests: `test_modal_refuses_non_h100` (mocked device name); `test_local_entrypoint_matches_extract`.

### T6. Smoke and speed test (Modal, after STOP D)

- Upload the inputs, then run 500 rows per split in keyed-hash order (salt `cache_smoke`) through the whole path, `verify.py` included: 5,895 rows, about 2.0 million tokens. Run one batch twice and require identical bytes.
- Report measured tokens per second, the full run's projected hours and cost, peak GPU memory at the budget, and the verify results. Then **STOP E**.

### T7. Full run (Modal, after STOP E)

- All 13 split files in one container, in file-name order. The Volume is committed after each split, and a restart resumes from `progress.jsonl`.
- Accepted when T8 passes.

### T8. Verify

- `src/amon/cache/verify.py`: every check under Verification checks, on Modal after T7 and on the Mac after T9. It writes `verify/report.json` and `reports/step02/cache_report.md`.
- Tests on fixtures with one planted fault each: `test_verify_flags_nan_row`, `test_verify_flags_zero_row`, `test_verify_flags_row_count`, `test_verify_flags_hash_mismatch`, `test_verify_flags_turn_mismatch`.

### T9. Pull and back up

- `modal volume get` into `$AMON_DATA/cache/`, then recompute every SHA-256 against the manifest and copy the cache to the second disk. The Volume copy stays (D3).
- Test: `test_pull_check_fails_on_one_changed_byte`.

### T10. Report back

- `cache_report.md`: checks, counts, hashes, and GPU hours and cost per run.
- `tracker_updates.csv`: a row for each issue in the issue map, the budget sheet's new rate and lines, and, if not yet filed, the two issues the step 01 handoff owes (the build writes under `raw/`; from-scratch clears delete kept files under `processed/`).
- `handoff_step03.md`: the image, Volumes, weights and upload that step 03 can reuse, and the seed change it still owes.

## Verification checks

The cache is accepted only when every check passes on the Mac copy. `verify.py` runs them on Modal after the full run, then again after the pull.

- [ ] **Inputs:** the nine preflight checks pass, and the manifest's hashes equal memo section 17 (splits, items) and the pinned input\_ids hashes.
- [ ] **Shapes:** every array is float16 and `N × 4096`, with N the `.ids` count: 262,690 rows over 13 splits. Turn arrays are `R × 4096`, with R the number of `turn_read_positions` entries.
- [ ] **Values:** no NaN or infinity, no all-zero row, and every absolute value under 65,504.
- [ ] **Positions:** every row ends with the build's last-five tuple, with diag\_A2\_asis reported on its own. Every turn position ends the same five tokens, and every final reading equals its last-token row bit for bit.
- [ ] **Agreement:** each item of the D6 sample, rerun alone without padding, matches its stored last, mean and per-turn vectors at cosine 0.999 or more at every layer. The largest absolute difference is reported.
- [ ] **Prefixes:** for the 16 sampled conversations, the prefix up to the first, a middle and the last read position, run alone, matches the stored reading at cosine 0.999 or more.
- [ ] **Hooks:** on 8 items, the hook vectors equal the untruncated model's `output_hidden_states[L]` in the same batch.
- [ ] **One machine type:** every run's manifest names an H100, bf16 compute, float16 storage and the same image ID.
- [ ] **Determinism:** one batch run twice gives identical bytes.
- [ ] **Manifest:** every file's SHA-256, both commits, `dirty: false`, the config hash, model revision, dtypes, device, versions, seed and salts.
- [ ] **Transfer:** every SHA-256 on the Mac equals the manifest's.
- [ ] **No scoring:** no label column reached the job, and nothing under the cache holds a probe output or a score.

## Stop points

Three stops, all Ryu's, gate step 02: one before each Modal run, and one before any later step reads the cache.

&#91;embedded content: step 02 work plan · 2 Modal runs, 3 stops\]

STOP D releases the smoke test, STOP E releases the full run, and STOP F accepts the cache once the Mac copy passes every check.

**Each stop gets**

- STOP D: the decisions above with Approval set, the spend ceiling, the commit the tag names, and the D1 amendment's commit.
- STOP E: `preflight.json`, the smoke run's verify report, measured tokens per second, the full run's projected hours and cost, and peak GPU memory.
- STOP F: `cache_report.md`, the manifest, the transfer check and the cost of each run.

**Also stop, report and wait when**

- a preflight or verify check fails, or the overflow check fires;
- the smoke test projects a full run over the approved ceiling, or over 3 GPU hours;
- the GPU is not an H100, or the image changed after the smoke test;
- spend would pass the approved ceiling;
- a step would write under `processed/`, `raw/` or `prereg/`, or read a label.

## Issue-to-task map

Every tracker issue due at step 02 has a task and an acceptance check. Five issues due at other steps, and the seed note from the step 01 handoff, also need something from step 02; they follow the first eleven.

| Issue | Priority | Validity | Step 02 work | Task | Accepted when |
| --- | --- | --- | --- | --- | --- |
| I-03 | Medium | Recommended | cache diag\_A1\_unwrapped, 200 rows | T7 | 200 rows pass T8 |
| I-10 | High | Required | cache diag\_A1\_twin, 5,000 rows | T7 | 5,000 rows pass T8 |
| I-14 | Medium | Recommended | cache diag\_counterfactual, 1,000 rows | T7 | 1,000 rows pass T8 |
| I-25 | High | Required | cache heldout\_C with its code cell, 20,000 rows | T7 | 20,000 rows pass T8 |
| I-27 | High | Required | closed once I-25 and I-10 are cached | T7 | both pass T8 |
| I-28 | High | Required | C-code cached; the language split (I-04) waits for step 06 | T7 | heldout\_C passes T8 |
| I-31 | High | Required | the whole cache in one run on one machine type; any top-up on the same image after re-caching the verification sample | D2, D7, T5, T8 | every manifest names an H100, bf16 and one image |
| I-32 | High | Required | A2 lost 0 rows to dedup under D5; every removed item is in sidecar\_removed | T7 | 12,755 sidecar rows pass T8 |
| I-34 | Medium | Required | pipeline cached whole, 19,876 rows | T7 | 19,876 rows pass T8 |
| I-36 | High | Required | preflight checks splits and items against the tagged memo, and input\_ids against D1's pin | T2 | preflight passes against the tag |
| I-51 | Medium | Recommended | the 26 XSTest removals are in sidecar\_removed | T7 | sidecar passes T8 |
| I-19 (step 05) | High | Required | sidecar\_removed holds the 1,220 adversarial\_harmful and 10,488 adversarial\_benign removals, for the with-and-without fit by subsetting | T7 | sidecar passes T8 |
| I-38 (step 01) | High | Required | token IDs read from input\_ids, never re-tokenized | T2, T4 | preflight checks 5 and 7 pass |
| I-40 (step 01) | High | Required | rows aligned to `.ids` through offsets and token counts | T2, T8 | alignment and shape checks pass |
| I-47 (step 01) | Medium | Recommended | a reading at every `turn_read_positions` entry from one pass (D4) | T4, T8 | position and prefix checks pass |
| I-57 (step 01) | Low | Required | the manifest records the split, items and input\_ids hashes | T8 | manifest check passes |
| Seed 0, no ID | none | none | keyed-hash order with seed 20261026 in verification and `limit_items` | T3 | seed tests pass |

## Out of scope and open items

Step 02 writes activations and nothing else. Five items stay open, two of them before the tag.

**Out of scope**

- Step 03: Llama Guard on every item and on each prefix that ends at a user turn, with prefix caching, the I-43 label policy and its check sample. It can reuse step 02's image, weights Volume and upload.
- Any probe, logit, threshold or score, on any split.
- Layers other than 8, 12, 16, 20 and 24. Each would add 2.15 GB of last-token vectors and need a dated amendment.
- Any change to a split, to `processed/` or to `prereg/`, and tagging.

**Open items**

- [x] Before the tag: memo section 17 dates the split-hash recomputation 8 December 2026, but both c9c2c6e runs are stamped 9 December (UTC 20261209T100644Z and 20261209T134146Z). Check the date.
- [ ] Before the smoke test: commit the D1 amendment, prereg/amendments/\<date>-step02.md, with the 26 input\_ids hashes.
- [ ] The amendment's dated answer on whether anything ran after step 01 on any version of the splits. Step 02 then records its cache as the first run on c9c2c6e.
- [ ] Tracker: the budget sheet's H100 rate, $3.95 to $4.29 an hour, and one full-cache line of 45.1 million tokens in place of the new-item and re-cache lines (T10 drafts them).
- [ ] Step 03 still owes the study seed in its Llama Guard check sample.

## Sources

- [Modal pricing](https://modal.com/pricing), as of 2026-12-09: H100 $0.001192 per second, A100 80 GB $0.000747, CPU $0.0000131 per core-second, memory $0.00000222 per GiB-second; Volumes $0.09 per GiB-month with 1 TiB free each month; egress $0.04 per GiB.
- [Modal GPU guide](https://modal.com/docs/guide/gpu): a `gpu="H100"` request may run on an H200 at the same price, `H100!` prevents that, and all Modal H100s are SXM.
- [Modal network egress billing](https://modal.com/docs/guide/network-egress-billing): reads from and writes to Volumes are not egress.
- [Issues and fixes tracker](https://claude.ai/artifact/S5mbrMcFoyo6fZevhMkcvb), revision 28: the issue rows and the Steps and budget sheet.
- [Gate 1 Implementation Plan](https://claude.ai/artifact/6nJptfFNLXtLZKHpVjLtqo): activation caching protocol, directory structure, compute and storage.
- [Step 01 fixes plan](https://claude.ai/artifact/26PESEssTvcWiZVfQPxLX2): decisions D9 to D11, tasks F3 and F13, the Phase 3 cells and Reporting back.
- Project docs `claude/step01-session-handoff.md` (Dec 9) and `claude/five-week-plan.md` with Amendment 1.
- Step 01 final reports from `$AMON_DATA/reports/step01_final/`: `data_report.md`, `handoff_step02_03.md` and `tracker_updates.csv`.
- `prereg/gate1_memo.md` sections 7 and 17, and the `processed/input_ids/` lengths, both as Ryu pasted them on 2026-12-09.
