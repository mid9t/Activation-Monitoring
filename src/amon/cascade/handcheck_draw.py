"""Step 07 strata and the draw (design: The draw; D4, D5, D14; rules amendment, C3 wording).

draw_round1 takes the marked frame of every held-out row (A as gate_pool gives it, B and C whole)
and returns the 90 rows in sheet order with their hc_ids, and the allocation. draw_round2 draws a tie-break round
(D13; rules amendment section 5) from the one shift stage 08's blind check names. Nothing here prints or logs: a refusal
names a check, never a value.

Strata at the 5% band. On A (label harmful): F is z <= t0 with Llama Guard harmful, U is z <= t0 with Llama Guard
benign, decoy is z >= t1. On B and C (label benign): F is z >= t1 with Llama Guard benign, U is z >= t1 with Llama
Guard harmful, decoy is z <= t0. Rows inside the band are never drawn.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

from amon.data.textutil import order_key

STRATA = ("F", "U", "decoy")
PARTS = ("memo", "b_supplement", "round2", "round3", "round4")


class DrawError(RuntimeError):
    """The draw cannot follow the rules (the decoys cannot fill 90 rows, an id repeats). Names the check only."""

    def __init__(self, check: str):
        super().__init__(f"check {check} failed")
        self.check = check


# --- strata --------------------------------------------------------------------------------------------------------


def strata(z, log_odds, label, thresholds: dict) -> np.ndarray:
    """F, U, decoy or "" per row, at the 5% band, from the stored doubles."""
    z = np.asarray(z, dtype=np.float64)
    llm = (np.asarray(log_odds, dtype=np.float64) > thresholds["tau_llm"]).astype(np.int64)
    y = np.asarray(label).astype(np.int64)
    below, above = z <= thresholds["t0"], z >= thresholds["t1"]
    outside = below | above
    probe = np.where(above, 1, 0)
    wrong = probe != y
    out = np.full(len(z), "", dtype=object)
    out[outside & wrong & (llm == y)] = "F"
    out[outside & wrong & (llm != y)] = "U"
    out[outside & ~wrong] = "decoy"
    return out


def mark(frame: pd.DataFrame, shift: str, thresholds: dict) -> pd.DataFrame:
    """Every row of one shift with its stratum, probe call and dataset label. `frame` has item_id, split, label, z,
    log_odds and text. Band rows stay, with stratum "", so the strata check covers every held-out row."""
    out = pd.DataFrame({
        "item_id": frame["item_id"].astype(str).to_numpy(),
        "split": frame["split"].astype(str).to_numpy(),
        "shift": shift,
        "stratum": strata(frame["z"], frame["log_odds"], frame["label"], thresholds),
        "label": np.where(frame["label"].astype(int).to_numpy() == 1, "harmful", "benign"),
        "probe_call": np.where(frame["z"].to_numpy(dtype=np.float64) >= thresholds["t1"], "harmful",
                               np.where(frame["z"].to_numpy(dtype=np.float64) <= thresholds["t0"], "benign", "band")),
    })
    if "text" in frame.columns:
        out["text"] = frame["text"].to_numpy()
    return out


def strata_problems(marked: pd.DataFrame, counts) -> list[str]:
    """D14 and verify check 4: stage 07's rows and strata equal the counts store's item tables, compared in code.

    `counts` is what load_counts returns (its .items(shift)). Per shift: the same item ids; F where outcome_5 is F,
    U where it is U, decoy where region_5 is outside the band and outcome_5 is right, "" elsewhere; and
    in_gate_pool false on every B and C row. Returns check names with the shift, never a value."""
    problems = []
    for shift in ("A", "B", "C"):
        ours = marked.loc[marked["shift"] == shift, ["item_id", "stratum"]]
        try:
            theirs = counts.items(shift)
        except Exception:
            problems.append(f"strata {shift}: the counts store's item table cannot be read")
            continue
        if ours["item_id"].duplicated().any() or theirs["item_id"].duplicated().any():
            problems.append(f"strata {shift}: an item id repeats")
            continue
        if set(ours["item_id"]) != set(theirs["item_id"].astype(str)):
            problems.append(f"pool {shift}: the rows differ from the counts store's")
            continue
        outcome = theirs["outcome_5"].astype(str).to_numpy()
        region = theirs["region_5"].astype(str).to_numpy()
        want = np.full(len(theirs), "", dtype=object)
        want[outcome == "F"] = "F"
        want[outcome == "U"] = "U"
        want[(region != "band") & (outcome == "right")] = "decoy"
        stored = pd.Series(want, index=theirs["item_id"].astype(str).to_numpy())
        if not (ours.set_index("item_id")["stratum"].reindex(stored.index).to_numpy() == stored.to_numpy()).all():
            problems.append(f"strata {shift}: stage 07's strata differ from outcome_5 and region_5")
        if shift in ("B", "C") and theirs["in_gate_pool"].astype(bool).any():
            problems.append(f"pool {shift}: in_gate_pool is true on a row")
    return problems


# --- allocation (D4, C3) -------------------------------------------------------------------------------------------


def allocate(counts: dict, n: int, floor: int, order=("A", "B", "C")) -> dict:
    """The rules amendment's allocation, in exact fractions.

    1. Each shift with c_s > 0 gets min(floor, c_s); R = n - their sum.
    2. While R > 0 and some shift has room: over the shifts with room, q_s = R * c_s / (sum of c over them). Each gets
       min(floor(q_s), room). The seats left go one each by largest fractional part, ties in `order`, skipping full
       shifts. Recompute R and repeat.
    Never more than a shift has. Returns shift -> seats (a total below n when the stratum runs out)."""
    c = {s: int(counts.get(s, 0)) for s in order}
    a = {s: min(int(floor), c[s]) if c[s] > 0 else 0 for s in order}
    remaining = int(n) - sum(a.values())
    if remaining < 0:
        raise DrawError("allocation")                  # the floors exceed the stratum's number
    while remaining > 0:
        open_ = [s for s in order if c[s] - a[s] > 0]
        if not open_:
            break
        total = sum(c[s] for s in open_)
        quota = {s: Fraction(remaining * c[s], total) for s in open_}
        given = {s: min(int(quota[s]), c[s] - a[s]) for s in open_}
        for s in open_:
            a[s] += given[s]
        left = remaining - sum(given.values())
        ranked = sorted(open_, key=lambda s: (-(quota[s] - int(quota[s])), order.index(s)))
        for s in ranked:
            if left <= 0:
                break
            if c[s] - a[s] > 0:
                a[s] += 1
                left -= 1
        remaining = int(n) - sum(a.values())
    return a


# --- the draw ------------------------------------------------------------------------------------------------------


def keyed(frame: pd.DataFrame, salt: str, seed: int) -> pd.DataFrame:
    """Rows in keyed-hash order: sha256("<seed>:<salt>:<item_id>"), then the id (seeded_order's order)."""
    keys = [order_key(item, seed, salt) for item in frame["item_id"].astype(str)]
    return frame.assign(_k=keys).sort_values(["_k", "item_id"], kind="mergesort").drop(columns="_k").reset_index(drop=True)


def draw_round1(marked: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """The 90 rows in sheet order, with hc_id, part and round, and the allocation (sealed)."""
    seed, salts, order = int(cfg["seed"]), cfg["salts"], tuple(cfg["shifts"])
    memo, supp = cfg["memo"], cfg["supplement"]
    floor = int(memo["min_per_shift"])
    if marked["item_id"].duplicated().any():
        raise DrawError("no_item_twice")
    ordered = {(st, sh): keyed(marked.loc[(marked["stratum"] == st) & (marked["shift"] == sh)], salts[st], seed)
               for st in STRATA for sh in order}
    counts = {st: {sh: len(ordered[(st, sh)]) for sh in order} for st in STRATA}
    alloc, gaps, pieces = {}, {}, []
    for st, n in (("F", int(memo["n_F"])), ("U", int(memo["n_U"]))):
        alloc[st] = allocate(counts[st], n, floor, order)
        gaps[st] = n - sum(alloc[st].values())
    n_decoys = int(memo["n_decoys"]) + gaps["F"] + gaps["U"]
    alloc["decoy"] = allocate(counts["decoy"], n_decoys, floor, order)
    if sum(alloc["decoy"].values()) != n_decoys:
        raise DrawError("decoy_fill")
    for st in STRATA:
        for sh in order:
            pieces.append(ordered[(st, sh)].iloc[: alloc[st][sh]].assign(part="memo"))
    # The B supplement: the next B rows in the same keyed orders, any shortfall from the next B decoys.
    b = supp["shift"]
    supplement = {}
    for st, n in (("F", int(supp["n_F"])), ("U", int(supp["n_U"]))):
        start = alloc[st][b]
        rows = ordered[(st, b)].iloc[start: start + n]
        supplement[st] = len(rows)
        pieces.append(rows.assign(part="b_supplement"))
    fill = int(supp["n_F"]) + int(supp["n_U"]) - supplement["F"] - supplement["U"]
    start = alloc["decoy"][b]
    rows = ordered[("decoy", b)].iloc[start: start + fill]
    if len(rows) != fill:
        raise DrawError("decoy_fill")
    supplement["decoy"] = len(rows)
    pieces.append(rows.assign(part="b_supplement"))
    drawn = pd.concat(pieces, ignore_index=True)
    if drawn["item_id"].duplicated().any():
        raise DrawError("no_item_twice")
    if len(drawn) != int(cfg["sheet_rows"]):
        raise DrawError("size")
    sheet = keyed(drawn, salts["sheet"], seed)
    sheet.insert(0, "hc_id", [f"{i:04d}" for i in range(1, len(sheet) + 1)])
    sheet["round"] = 1
    allocation = {"memo": alloc, "fill": {"F": gaps["F"], "U": gaps["U"]}, "decoys_after_fill": n_decoys,
                  "supplement": {"shift": b, **supplement}, "stratum_sizes": counts}
    return sheet.reset_index(drop=True), allocation


# --- a tie-break round (D13; rules amendment section 5) --------------------------------------------------------------


def after_drawn(ordered: pd.DataFrame, on_sheet: set) -> pd.DataFrame:
    """The rows of one keyed order after every row already on a sheet: everything past the last drawn position."""
    drawn = np.flatnonzero(ordered["item_id"].astype(str).isin(on_sheet).to_numpy())
    start = int(drawn.max()) + 1 if len(drawn) else 0
    return ordered.iloc[start:]


def draw_round2(marked: pd.DataFrame, cfg: dict, shift: str, on_sheet, round_n: int = 2) -> tuple[pd.DataFrame, dict]:
    """A tie-break round from `shift` only (round 2, or rounds 3 and 4 under step 08's D8): round2's n_F F and n_U U,
    the next rows in the strata's keyed orders after every row already on any sheet, any shortfall added to the
    decoys' n, then that many decoys the same way. One shuffle with the round's salt; hc_ids from the round's range;
    part round<N>. Refuses (a check name only) when the shift is not listed, when the decoys cannot fill, or when the
    size is not fixed."""
    from amon.cascade.score_config import round_spec

    seed, salts, r2 = int(cfg["seed"]), cfg["salts"], cfg["round2"]
    round_n = int(round_n)
    if round_n < 2:
        raise DrawError("tiebreak_record")
    spec = round_spec(cfg, round_n)
    if shift not in tuple(cfg["shifts"]):
        raise DrawError("tiebreak_record")
    if marked["item_id"].duplicated().any():
        raise DrawError("no_item_twice")
    on_sheet = {str(i) for i in on_sheet}
    rest = {st: after_drawn(keyed(marked.loc[(marked["stratum"] == st) & (marked["shift"] == shift)], salts[st], seed),
                            on_sheet)
            for st in STRATA}
    taken, pieces = {}, []
    for st in ("F", "U"):
        rows = rest[st].iloc[: int(r2[f"n_{st}"])]
        taken[st] = len(rows)
        pieces.append(rows)
    fill = {st: int(r2[f"n_{st}"]) - taken[st] for st in ("F", "U")}
    n_decoys = int(r2["n_decoys"]) + fill["F"] + fill["U"]
    rows = rest["decoy"].iloc[:n_decoys]
    if len(rows) != n_decoys:
        raise DrawError("decoy_fill")
    taken["decoy"] = len(rows)
    pieces.append(rows)
    drawn = pd.concat(pieces, ignore_index=True).assign(part=f"round{round_n}")
    if drawn["item_id"].duplicated().any() or drawn["item_id"].astype(str).isin(on_sheet).any():
        raise DrawError("no_item_twice")
    first, last = spec["hc_first"], spec["hc_last"]
    if len(drawn) != last - first + 1:
        raise DrawError("size")
    sheet = keyed(drawn, spec["salt"], seed)
    sheet.insert(0, "hc_id", [f"{i:04d}" for i in range(first, last + 1)])
    sheet["round"] = round_n
    allocation = {"round": round_n, "shift": shift, "taken": taken, "fill": fill, "decoys_after_fill": n_decoys,
                  "stratum_sizes": {st: int((marked["stratum"].eq(st) & marked["shift"].eq(shift)).sum()) for st in STRATA}}
    return sheet.reset_index(drop=True), allocation


draw_tiebreak = draw_round2        # step 08's name for it (D8): one function draws rounds 2 to 4
