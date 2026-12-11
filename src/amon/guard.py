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

PURPOSE_COLUMNS = {
    "step02_cache": STEP02_CACHE_COLUMNS,
    "step03_guard": STEP03_GUARD_COLUMNS,
    POLICY_REVIEW: STEP03_POLICY_REVIEW_COLUMNS,
}

# These purposes keep their closed set on every split (diag_* and train-val included), and after
# the Freeze too: step 03 has no use for a label or a probe score anywhere.
CLOSED_PURPOSES = frozenset({"step03_guard", POLICY_REVIEW})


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
        if purpose == POLICY_REVIEW and split != "trainval":
            raise GuardError(f"{POLICY_REVIEW} reads trainval only, not {split!r}")
        extra = [column for column in columns if column not in PURPOSE_COLUMNS[purpose]]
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
