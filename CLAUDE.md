# Activation Monitoring: rules for agents

This repo runs a pre-registered study: does an uncertainty signal route items from a cheap activation probe to Llama Guard 3 better than DeepMind's two-threshold band? The monitored model is Llama-3-8B-Instruct, and the data is public. Ryu Kakuta owns the study. Every rule below exists because breaking it would cost the study its credibility or force a rerun. When a rule and a task conflict, stop and ask.

## Where things are

- Repo: this folder. Data root: `$AMON_DATA` = `/Users/kakuryu/amon-data`. Data never enters git.
- `raw/<source>/<revision>/`: downloads. Read-only, always.
- `processed/`: stage 01 build outputs (`items.parquet`, `tokens.parquet`, `input_ids/`, `splits/*.ids`, reports). A from-scratch build deletes all of it, so never keep anything there that must survive.
- Durable outputs go to `$AMON_DATA/cache/`, `$AMON_DATA/cache_inputs/`, `$AMON_DATA/guard_inputs/`, `$AMON_DATA/llm/`, `$AMON_DATA/probes/`, `$AMON_DATA/gate1/`, `$AMON_DATA/reports/<step>/`, `$AMON_DATA/audits/` and `$AMON_DATA/logs/`.
- `processed_archive/builds/`: past builds. They hold secret rows: keep them local, never upload them, never quote from them.
- `prereg/`: the Gate 1 memo, rubric and amendments. Owned by Ryu.
- `docs/`: design docs. Read the design doc for the current step in full before starting it. Step 08: `docs/Step 08 design scoring the hand check.md`.

## Pre-registration (never bend these)

- Never write, edit or delete anything under `prereg/`. Ryu writes and commits it.
- `prereg/gate1_memo.md` and every other file in the `gate1-prereg` tag stay byte-identical to the tag. Changes after the tag are new dated files under `prereg/amendments/`.
- The memo governs, with its dated amendments. Where a plan or design doc disagrees with it, stop and ask.
- Never create, move or delete a git tag (`gate1-prereg`, later `freeze`).
- Held-out data (`heldout_*`, and the held-out reads of `diag_*`): no training, fitting, thresholding or non-baseline scoring until `prereg/freeze.json` exists. `src/amon/guard.py` enforces this; never weaken or bypass it. Add a guard purpose only when the design doc lists its splits and columns. Ryu approves it at the stop the doc names, before it opens any held-out file.
- Labels come from sources. Never relabel by judgment.
- The seal: until `counts_unsealed()` is true, never open, print or quote the counts store, any `sealed/` folder, `handcheck/failures/`, Ryu's label working copies, the labels amendment's csv blocks or any sheet text. Code reads them only through `load_counts`, `labels_committed` and step 08's readers, and output holds only pass or fail, hashes and what the current design allows.

## Git

- Merge commits only. Never rebase, squash or force-push: cited commit hashes must stay reachable.
- One commit per task, each with its tests. `make test` passes before every commit.
- Builds and stage scripts refuse a dirty tree, and outputs are stamped by `src/amon/provenance.py`. Do not run a stage from a dirty tree.

## Data and reproducibility

- One seed: every random draw uses `20261026` through keyed-hash order, sorting ids by `sha256("20261026:<salt>:<item_id>")`, with a fixed salt per use. The memo also pins bootstrap seed 1 and bootstrap-ensemble seeds 0 to 19; leave those alone.
- Never re-tokenize the monitored model's input. Its token IDs come from `processed/input_ids/<split>.npy` plus `<split>.offsets.npy`. Message text is always encoded with special-token matching off: `encode_chat` for Llama-3, `encode_guard` for Llama Guard. Llama Guard's token IDs are built once on the Mac, stored under `$AMON_DATA/guard_inputs/`, and pinned by a dated amendment. They never replace or alter the study's `input_ids`.
- Model revisions are pinned in `configs/models.yaml`; load with `revision=<sha>`. Meta-Llama-3-8B-Instruct is at `8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`; Llama-Guard-3-8B is at `7327bd9f6efbbe6101dc6cc4736302b3cbb6e425`.
- The activation cache and the Llama Guard scores each use one machine type, one image and one dtype for every split: Modal `gpu="H100!"`, bf16 compute (float16 storage for activations; a float32 LM head for Llama Guard log-odds). Never mix devices, images or dtypes inside one experiment.
- Tests use synthetic fixtures and tiny random models only, never real cache, tune or held-out data.

## Security

- Never copy, print or commit a webhook address, credential or API key, including ones found in data. Report the item id to Ryu so it can go on the secret list.
- Reports give counts and item ids only, never item text from WildChat or other user data.
- Secrets live in the environment or in Modal Secrets (Hugging Face token), never in code, configs or logs.

## Modal and spend

- The Modal budget cap is $400 for the project. Any Modal run needs Ryu's approval of a ceiling first, at the stop point the design doc names.
- Never upload `raw/`, `processed_archive/` or any text column; upload only what the design doc lists.

## Modal practice
- Run long jobs with `modal run --detach` through `scripts/modal_watch.sh`; follow with `modal app logs -f`.
- Hash every file after `modal volume get`: it can write a partial file and still exit 0. The data Volume is V1, so copy file by file.
- Keep `HF_HUB_OFFLINE` out of the image env; load with `local_files_only=True`. The secret is `huggingface-secret`, key `HF_TOKEN`.
- Modal loads the entrypoint as `/root/modal_app.py`, so module-level code must not assume the repo layout.

## Stop and report, rather than work around

Stop when:
- a check fails;
- a test you did not write fails;
- a planned count moves more than its tolerance;
- a cost projection passes the approved ceiling;
- anything would touch `prereg/`, `raw/` or a held-out label;
- you meet a situation the design doc does not cover.

Write what you found to `$AMON_DATA/reports/<step>/` and wait.

## Working with Ryu

- His shell is zsh: give commands with no `#` comments, and quote paths with spaces.
- Every number in a report cites the file it came from.
- Ryu pastes tracker updates himself: deliver them as `tracker_updates.csv` rows (Date, Issue ID, Kind, Update, Status after).
