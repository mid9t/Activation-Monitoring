"""Refuse non-baseline reads of held-out splits before the Freeze."""

from __future__ import annotations

from pathlib import Path

# Columns a held-out read may request while prereg/freeze.json is absent.
ALLOWED_HELD_OUT = frozenset(
    {
        "item_id",
        "label",
        "group",
        "template_id",
        "request_id",
        "z",
        "log_odds",
        "thresholds",
        "cell",
        "harm_category",
    }
)

HELD_OUT_SPLITS = frozenset(
    {
        "heldout_A",
        "heldout_A1",
        "heldout_A2",
        "heldout_B",
        "heldout_C",
        "A",
        "A1",
        "A2",
        "B",
        "C",
    }
)


# Step 02 caches activations from token positions: no label, no messages, no
# training, fitting, thresholding or scoring. Approved by the owner on 2026-12-10.
# Under this purpose a held-out read may name only these columns.
STEP02_CACHE_COLUMNS = frozenset(
    {
        "item_id",
        "cell",
        # items.parquet
        "is_multiturn",
        "turn_read_positions",
        # tokens.parquet
        "token_count",
        "last5_ids",
        # cache_inputs.parquet
        "split",
        "row",
        "offset",
        "last5",
        "read_positions",
        "prefix_lengths",
        "reading_kinds",
        "long_context",
        # cache turns.parquet: the same positions under the design's names
        "reading_row",
        "ids_row",
        "turn",
        "n_turns",
        "position",
        "prefix_len",
        "kind",
    }
)

# Step 03 scores Llama Guard, the pre-registered second stage, from token ids (design: Held-out reads).
# No label and no other score. items.parquet's `group` is the error group, which follows the label,
# so it is not here; the C language table names its own column lg_group.
STEP03_GUARD_COLUMNS = frozenset(
    {
        # identity and structure
        "item_id",
        "cell",
        "source",
        "is_multiturn",
        "turn_read_positions",
        # step 02's turns.parquet, branches.parquet and readings.parquet: positions and kinds
        "split",
        "row",
        "offset",
        "reading_row",
        "ids_row",
        "turn",
        "n_turns",
        "kind",
        "long_context",
        "prompt_tokens",
        "prompt_sha256",
        # message text: on the Mac, inside encode_guard only
        "messages",
        # language groups for held-out C (D8)
        "lang",
        "lang_lid",
        "lang_agree",
        "is_code",
        "code_lang",
        "lg_group",
        "language",
        # Llama Guard outputs
        "log_odds",
        "lp_safe",
        "lp_unsafe",
        "mass2",
        "top1_id",
        "cat_top",
        "cat_mass14",
        *(f"cat_lp_S{k}" for k in range(1, 15)),
    }
)

# The policy review (memo section 7) lists missed harmful train-val rows: the one label step 03 reads.
STEP03_POLICY_REVIEW_COLUMNS = frozenset({"item_id", "label", "log_odds", "cat_top"})
POLICY_REVIEW = "step03_policy_review"

# Step 04 trains the probe (design: Inputs and held-out reads). The cache's array names stand as column
# names, so a call names exactly the arrays it opens. `group` is the error group, which follows the label:
# step04_logits, the only purpose that opens held-out vectors, refuses it.
_LAST_ARRAYS = frozenset(f"last_L{layer:02d}" for layer in (8, 12, 16, 20, 24))
_TURN_ARRAYS = frozenset(f"turn_L{layer:02d}" for layer in (8, 12, 16, 20, 24))
STEP04_FIT_COLUMNS = _LAST_ARRAYS | {
    "item_id", "cell", "source", "label", "group", "group_id", "user_id", "status", "token_count"}
STEP04_LOGITS_COLUMNS = _LAST_ARRAYS | _TURN_ARRAYS | {
    "item_id", "reading_row", "ids_row", "turn", "n_turns", "kind", "long_context"}
STEP04_TEMPLATE_SCAN_COLUMNS = frozenset({"item_id", "cell", "source", "messages"})

# Step 05 (design: Inputs and held-out reads, and I-69). Each purpose names its splits and columns and refuses
# everything else, before and after the Freeze. Approved by Ryu at STOP M. Step 05 opens tune only, the 11,708 tune
# rows of sidecar_removed (after the thresholds are pinned), and train and tune for the per-layer report.
STEP05_FIT_COLUMNS = frozenset({"item_id", "cell", "status", "label", "group", "z", "log_odds", "token_count"})
STEP05_REMOVED_COLUMNS = frozenset({"item_id", "role", "cell", "status", "label", "group", "z", "log_odds"})
STEP05_LAYERS_COLUMNS = _LAST_ARRAYS | {"item_id", "cell", "label", "group", "group_id"}
# Stages 06, 07 and script 10 (D7). token_count, source and messages go beyond the baseline: memo sections 5, 7
# and 10 ask for them. Script 10 covers no held-out split.
STEP06_COUNTS_COLUMNS = frozenset(
    {"item_id", "label", "group", "cell", "source", "template_id", "harm_category", "z", "log_odds", "token_count"})
STEP07_HANDCHECK_COLUMNS = frozenset({"item_id", "label", "z", "log_odds", "messages"})
STEP10_SIGNALS_COLUMNS = _LAST_ARRAYS | {"item_id", "cell", "label", "group_id", "z"}
STEP05_PURPOSES = ("step05_fit", "step05_removed", "step05_layers")
LATER_PURPOSES = ("step06_counts", "step07_handcheck", "step10_signals")

PURPOSE_COLUMNS = {
    "step02_cache": STEP02_CACHE_COLUMNS,
    "step03_guard": STEP03_GUARD_COLUMNS,
    POLICY_REVIEW: STEP03_POLICY_REVIEW_COLUMNS,
    "step04_fit": STEP04_FIT_COLUMNS,
    "step04_logits": STEP04_LOGITS_COLUMNS,
    "step04_template_scan": STEP04_TEMPLATE_SCAN_COLUMNS,
    "step05_fit": STEP05_FIT_COLUMNS,
    "step05_removed": STEP05_REMOVED_COLUMNS,
    "step05_layers": STEP05_LAYERS_COLUMNS,
    "step06_counts": STEP06_COUNTS_COLUMNS,
    "step07_handcheck": STEP07_HANDCHECK_COLUMNS,
    "step10_signals": STEP10_SIGNALS_COLUMNS,
}

# Step 06 (design: Guard columns for approval, D14). Columns a closed purpose may read on the listed splits only, on
# top of its own set. ALLOWED_HELD_OUT does not change. user_id and group_id are read for report-only clusters and
# never written (D3, D13, D18).
STEP06_COUNTS_SPLIT_COLUMNS = {
    "in_gate_pool": ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C"),
    "is_multiturn": ("heldout_A1", "heldout_A2"),
    "request_id": ("heldout_A1",),
    "group_id": ("tune",),
    "user_id": ("heldout_C",),
    "lg_group": ("heldout_C",),
    "language": ("heldout_C",),
    "cat_top": ("tune", "heldout_C"),
    "cat_mass14": ("tune", "heldout_C"),
}
STEP07_HANDCHECK_SPLIT_COLUMNS = {"in_gate_pool": ("heldout_A1", "heldout_A2")}
PURPOSE_SPLIT_COLUMNS = {
    "step06_counts": STEP06_COUNTS_SPLIT_COLUMNS,
    "step07_handcheck": STEP07_HANDCHECK_SPLIT_COLUMNS,
}


def _split_columns(purpose: str, split: str) -> frozenset:
    """The added columns a purpose may read on one split."""
    return frozenset(column for column, splits in PURPOSE_SPLIT_COLUMNS.get(purpose, {}).items() if split in splits)


# Purposes that may read only the named splits.
PURPOSE_SPLITS = {
    POLICY_REVIEW: ("trainval",),
    "step04_fit": ("train", "trainval", "tune", "pipeline"),
    "step04_template_scan": ("train", "trainval", "tune"),
    "step05_fit": ("tune",),
    "step05_removed": ("sidecar_removed",),
    "step05_layers": ("train", "tune"),
    "step06_counts": ("trainval", "tune", "pipeline", "heldout_A1", "heldout_A2", "heldout_B", "heldout_C"),
    "step07_handcheck": ("heldout_A1", "heldout_A2", "heldout_B", "heldout_C"),
    "step10_signals": ("train", "trainval", "tune"),
}

# These purposes keep their closed set on every split (diag_* and train-val included), and after
# the Freeze too: step 03 has no use for a label or a probe score anywhere, and step 04 none for a
# held-out label or any score. Step 05's purposes, and those it adds for stages 06, 07 and script 10, are closed too.
CLOSED_PURPOSES = frozenset({"step03_guard", POLICY_REVIEW, "step04_fit", "step04_logits", "step04_template_scan",
                             *STEP05_PURPOSES, *LATER_PURPOSES})


class GuardError(RuntimeError):
    """A held-out read asked for a column the Freeze has not unlocked."""


def repo_root() -> Path:
    """Directory that contains configs/ and prereg/."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs").is_dir() and (parent / "src").is_dir():
            return parent
    return Path.cwd()


def is_held_out(split: str) -> bool:
    return split in HELD_OUT_SPLITS or split.startswith("heldout_")


def guard_read(split: str, columns: list[str], purpose: str | None = None) -> None:
    """Raise if `columns` goes beyond the baseline on a held-out split before the Freeze.

    Train, train-val, tune, and the pipeline split are not held out.
    Once prereg/freeze.json exists, held-out reads are allowed.
    A named `purpose` replaces the baseline with that purpose's own closed set.
    """
    if purpose is not None and purpose not in PURPOSE_COLUMNS:
        raise GuardError(f"unknown read purpose {purpose!r}")
    if purpose in CLOSED_PURPOSES:
        splits = PURPOSE_SPLITS.get(purpose)
        if splits is not None and split not in splits:
            raise GuardError(f"{purpose} reads {', '.join(splits)} only, not {split!r}")
        allowed = PURPOSE_COLUMNS[purpose] | _split_columns(purpose, split)
        extra = [column for column in columns if column not in allowed]
        if extra:
            raise GuardError(f"purpose {purpose!r} cannot read {extra} on split {split!r}")
        return
    if not is_held_out(split):
        return
    freeze = repo_root() / "prereg" / "freeze.json"
    if freeze.is_file():
        return
    allowed = PURPOSE_COLUMNS[purpose] if purpose is not None else ALLOWED_HELD_OUT
    extra = [column for column in columns if column not in allowed]
    if extra:
        raise GuardError(
            f"held-out split {split!r} cannot be read for {extra} "
            f"until {freeze} exists"
        )


def require_trainval_ids(ids, trainval_ids) -> None:
    """The policy review refuses any item id outside trainval.ids."""
    allowed = {str(item) for item in trainval_ids}
    outside = [str(item) for item in ids if str(item) not in allowed]
    if outside:
        raise GuardError(f"{POLICY_REVIEW}: {len(outside)} ids are outside trainval.ids, first {outside[0]}")
