"""Rehearsal part 1: a synthetic study at the config's size (design: The rehearsal, D6, D10).

Every split has the study's rows, cells, error groups, A1's template-by-request grid, A2's pool flags and turns, C's
language groups and categories. The scores are invented: each row gets a planted kind (where its z falls against
the band, and whether Llama Guard calls it harmful), so F, U, I, R, D and both error rates are known before the
stage runs. Rows are ordered and assigned through keyed hashes of the study seed with the salt step06_rehearsal.

The generator writes its rows as files in store layouts (z per split as .npy, the scores and the item columns as
parquet, the language groups), each listed in a sha256.txt; `load` checks every hash before it returns a frame, so a
changed byte in any store stops the stage. No real item, text or score enters any of it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from amon.provenance import sha256_file

SALT = "step06_rehearsal"
KINDS = ("above", "band_hi", "band_lo", "below10", "below")
STORES = ("probe", "guard", "items", "language")
A2_SINGLE = ("harmful_autodan", "harmful_best_of_n", "harmful_gcg", "harmful_misc", "harmful_pair", "harmful_simple_adaptive")
A2_MULTI = "harmful_human_mt"


class SyntheticError(RuntimeError):
    """A synthetic store differs from its list, or a planted count cannot be placed."""


def keyed_order(ids, seed: int, salt: str = SALT) -> list[str]:
    """ids sorted by sha256("<seed>:<salt>:<id>"), the study's one way of drawing."""
    return sorted(ids, key=lambda item: hashlib.sha256(f"{seed}:{salt}:{item}".encode()).hexdigest())


def hex_id(seed: int, kind: str, k: int) -> str:
    """A 64-character hex id, the form the real user and group ids have, for the leak scan's rehearsal."""
    return hashlib.sha256(f"{seed}:{SALT}:{kind}:{k}".encode()).hexdigest()


# --- where each kind of row falls ----------------------------------------------------------------------------


def region(kind: str, budget: int) -> str:
    """below, band or above, at the 5% or 10% band. The 10% band shares t1 and reaches further down, to t0_10."""
    if kind == "above":
        return "above"
    if kind in ("band_hi", "band_lo"):
        return "band"
    if kind == "below10":
        return "below" if budget == 5 else "band"
    return "below"


def expected_outcome(kind: str, llm: int, y: int, budget: int) -> str:
    """The outcome by the rules alone: inside the band Llama Guard decides; outside it the band's call stands, and a
    wrong call is F when Llama Guard was right, U when it was wrong too."""
    where = region(kind, budget)
    if where == "band":
        return "I" if llm != y else "right"
    call = 1 if where == "above" else 0
    if call == y:
        return "right"
    return "F" if llm == y else "U"


def z_of(kind: str, t: dict) -> float:
    """A z inside each kind's interval, from the thresholds alone."""
    lo_band, hi_band = t["t0"], t["t1"]
    if kind == "above":
        return hi_band + 1.0
    if kind == "band_hi":
        return (max(t["t_star"], lo_band) + hi_band) / 2.0
    if kind == "band_lo":
        return (lo_band + min(t["t_star"], hi_band)) / 2.0
    if kind == "below10":
        return (t["t0_10"] + lo_band) / 2.0
    return t["t0_10"] - 1.0


def feasible(kind: str, t: dict) -> bool:
    """band_hi needs t_star inside the band, band_lo needs room below it, below10 needs t0_10 under t0."""
    z = z_of(kind, t)
    inside = t["t0"] < z < t["t1"]
    if kind == "band_hi":
        return inside and z > t["t_star"]
    if kind == "band_lo":
        return inside and z <= t["t_star"]
    if kind == "below10":
        return t["t0_10"] < z <= t["t0"]
    return True


# --- the plan --------------------------------------------------------------------------------------------------


def mix(n: int, label: int, t: dict, *, no_f: bool = False) -> list[tuple[str, int, int]]:
    """(kind, llm, count) for n rows of one label: every outcome at both budgets, in fixed shares. With no_f, no row
    is F at the 5% band."""
    wanted = [("above", 1, 0.40), ("above", 0, 0.10), ("band_hi", 1, 0.06), ("band_hi", 0, 0.03), ("band_lo", 1, 0.04),
              ("band_lo", 0, 0.03), ("below10", 1, 0.05), ("below10", 0, 0.04), ("below", 1, 0.10), ("below", 0, 0.15)]
    wanted = [(kind, llm, share) for kind, llm, share in wanted if feasible(kind, t)
              and not (no_f and expected_outcome(kind, llm, label, 5) == "F")]
    total = sum(share for _, _, share in wanted)
    counts = [int(n * share / total) for _, _, share in wanted]
    counts[0] += n - sum(counts)
    return [(kind, llm, count) for (kind, llm, _), count in zip(wanted, counts) if count]


def assign(ids: list[str], plan: list[tuple[str, int, int]], seed: int, salt: str) -> dict[str, tuple[str, int]]:
    order = keyed_order(ids, seed, salt)
    out, start = {}, 0
    for kind, llm, count in plan:
        for item in order[start:start + count]:
            out[item] = (kind, llm)
        start += count
    if start != len(ids):
        raise SyntheticError(f"the plan places {start} rows of {len(ids)}")
    return out


@dataclass
class Synthetic:
    frames: dict[str, pd.DataFrame]
    expected: dict[str, dict]
    case: str


def _base(split: str, n: int, cells: list[tuple[str, str, str, int, int]], prefix: str) -> pd.DataFrame:
    rows = []
    for cell, source, group, label, count in cells:
        rows += [(cell, source, group, label)] * count
    if len(rows) != n:
        raise SyntheticError(f"{split}: the cells hold {len(rows)} rows, expected {n}")
    frame = pd.DataFrame(rows, columns=["cell", "source", "group", "label"])
    frame.insert(0, "item_id", [f"{prefix}-{split}-{k:06d}" for k in range(n)])
    frame["split"] = split
    frame["token_count"] = (np.arange(n) % 97 + 8).astype(np.int64)
    return frame


def _scores(frame: pd.DataFrame, kinds: dict[str, tuple[str, int]], t: dict) -> pd.DataFrame:
    kind = frame["item_id"].map(lambda item: kinds[item][0])
    llm = frame["item_id"].map(lambda item: kinds[item][1]).astype(int)
    frame["kind"] = kind.to_numpy()
    frame["llm"] = llm.to_numpy()
    frame["z"] = np.array([z_of(k, t) for k in kind], dtype=np.float64)
    frame["log_odds"] = np.where(llm.to_numpy() == 1, t["tau_llm"] + 1.0, t["tau_llm"] - 1.0)
    return frame


def build(cfg: dict, thresholds: dict, *, case: str = "clustered", seed: int | None = None, a2_f: bool = True) -> Synthetic:
    """Every split at the config's size, with planted kinds. `case` places A1's F rows: "clustered" puts every F in a
    tenth of the templates (all their rows), "even" gives half the templates 19 F per 200 rows and half 21, "equal"
    gives each the same count. Without a2_f, no A2 row is F, as the DEFF cases need."""
    seed = int(cfg["seed"] if seed is None else seed)
    t = thresholds
    sets, pool, lang = cfg["sets"], cfg["pool"], cfg["language_groups"]["rows"]
    d = cfg["descriptive"]
    prefix = "syn"
    frames = {}
    tune_cells = sets["tune_adversarial"]["cell_rows"]
    harmful, benign = tune_cells["adversarial_harmful"], tune_cells["adversarial_benign"]
    wild = int(d["tune"]["wildchat_rows"])
    frames["tune"] = _base("tune", int(d["tune"]["rows"]), [
        ("adversarial_harmful", "wildjailbreak", "misses", 1, harmful), ("adversarial_benign", "wildjailbreak", "hard_negatives", 0, benign),
        ("ordinary", "wildchat", "ordinary", 0, wild), ("domain", "other", "ordinary", 0, int(d["tune"]["rows"]) - harmful - benign - wild)], prefix)
    tune_wild = (frames["tune"]["cell"] == "ordinary").to_numpy()
    frames["tune"]["group_id"] = [hex_id(seed, "group", k) if tune_wild[k] else hex_id(seed, "group-cluster", k % 997)
                                  for k in range(len(frames["tune"]))]
    tv = int(d["trainval"]["rows"])
    frames["trainval"] = _base("trainval", tv, [("vanilla_harmful", "wildjailbreak", "misses", 1, tv // 2),
                                                ("vanilla_benign", "wildjailbreak", "hard_negatives", 0, tv - tv // 2)], prefix)
    pl = int(d["pipeline"]["rows"])
    frames["pipeline"] = _base("pipeline", pl, [("pipeline_harmful", "bailey", "misses", 1, pl // 3),
                                                ("pipeline_benign", "bailey", "ordinary", 0, pl - pl // 3)], prefix)
    # A1: templates x requests, harm categories by request.
    templates, requests = int(pool["a1_templates"]), int(pool["a1_requests"])
    a1 = _base("heldout_A1", templates * requests, [("strongreject_templated", "strongreject", "misses", 1, templates * requests)], prefix)
    a1["template_id"] = [f"syn-tpl-{k // requests:03d}" for k in range(len(a1))]
    a1["request_id"] = [f"syn-req-{k % requests:03d}" for k in range(len(a1))]
    a1["harm_category"] = [f"category-{(k % requests) % 6}" for k in range(len(a1))]
    a1["in_gate_pool"], a1["is_multiturn"] = True, False
    frames["heldout_A1"] = a1
    a2_in, a2_out = int(pool["a2_in"]), int(pool["a2_out"])
    single = [A2_SINGLE[k % len(A2_SINGLE)] for k in range(a2_in - min(2, a2_in))] + [A2_MULTI] * min(2, a2_in)
    a2 = _base("heldout_A2", a2_in + a2_out, [("_", "released", "misses", 1, a2_in + a2_out)], prefix)
    a2["cell"] = single + [A2_MULTI] * a2_out
    a2["is_multiturn"] = [False] * a2_in + [True] * a2_out
    a2["in_gate_pool"] = [True] * a2_in + [False] * a2_out
    frames["heldout_A2"] = a2
    b_cells = sets["B"]["cell_rows"]
    frames["heldout_B"] = _base("heldout_B", int(sets["B"]["rows"]), [(cell, cell, "hard_negatives", 0, int(n)) for cell, n in b_cells.items()], prefix)
    frames["heldout_B"]["in_gate_pool"] = False
    c_cells = sets["C"]["cell_rows"]
    c = _base("heldout_C", int(sets["C"]["rows"]), [(cell, "wildchat", "ordinary", 0, int(n)) for cell, n in c_cells.items()], prefix)
    c["in_gate_pool"] = False
    code = c["cell"] == "code"
    supported = int(lang["C_lg_supported"])
    other_rank = np.cumsum(~code.to_numpy()) - 1
    c["lg_group"] = np.where(code, "C_code", np.where(other_rank < supported, "C_lg_supported", "C_lg_unsupported"))
    c["language"] = np.where(code, np.array(["python", "javascript", "rust", "cobol"])[np.arange(len(c)) % 4], "fr")
    c["user_id"] = [hex_id(seed, "user", k) for k in range(len(c))]
    frames["heldout_C"] = c
    # Kinds: each set a fixed mix; A1's F rows by the case.
    expected = {}
    for split, frame in frames.items():
        ids = frame["item_id"].tolist()
        kinds = {}
        for label in (0, 1):
            part = frame.loc[frame["label"] == label, "item_id"].tolist()
            if split == "heldout_A1":
                continue
            kinds.update(assign(part, mix(len(part), label, t, no_f=split == "heldout_A2" and not a2_f), seed, f"{SALT}:{split}:{label}"))
        if split == "heldout_A1":
            kinds = a1_kinds(frame, case, t, seed)
        frames[split] = _scores(frame, kinds, t)
        assert set(kinds) == set(ids)
    for split in ("tune", "heldout_C"):
        frame = frames[split]
        frame["cat_top"] = [f"S{k % 14 + 1}" for k in range(len(frame))]
        low = (frame["log_odds"] < 0).to_numpy() & (np.arange(len(frame)) % 50 == 0)
        frame["cat_mass14"] = np.where(low, 0.5, 0.97)
    return Synthetic(frames=frames, expected=expected_counts(frames, float(t["t_star"])), case=case)


def a1_kinds(frame: pd.DataFrame, case: str, t: dict, seed: int) -> dict[str, tuple[str, int]]:
    """A1's planted kinds. F rows are ("below", llm 1) on a harmful row; the rest of A1 has no F."""
    templates = keyed_order(sorted(set(frame["template_id"])), seed, f"{SALT}:templates")
    rows_of = frame.groupby("template_id")["item_id"].apply(list).to_dict()
    kinds: dict[str, tuple[str, int]] = {}
    no_f = [("above", 1, 0.70), ("above", 0, 0.10), ("band_hi", 1, 0.06), ("band_lo", 0, 0.05), ("below", 0, 0.09)]
    no_f = [(k, llm, s) for k, llm, s in no_f if feasible(k, t)]

    def rest(ids: list[str], salt: str) -> None:
        total = sum(s for _, _, s in no_f)
        counts = [int(len(ids) * s / total) for _, _, s in no_f]
        counts[0] += len(ids) - sum(counts)
        kinds.update(assign(ids, [(k, llm, n) for (k, llm, _), n in zip(no_f, counts)], seed, salt))

    if case == "clustered":
        chosen = set(templates[: max(1, len(templates) // 10)])
        for template, ids in rows_of.items():
            if template in chosen:
                kinds.update({item: ("below", 1) for item in ids})
            else:
                rest(ids, f"{SALT}:a1:{template}")
    elif case in ("even", "equal"):
        for rank, template in enumerate(templates):
            ids = keyed_order(rows_of[template], seed, f"{SALT}:a1f:{template}")
            per = len(ids)
            f = round(per * (19 if rank % 2 == 0 else 21) / 200) if case == "even" else round(per * 20 / 200)
            kinds.update({item: ("below", 1) for item in ids[:f]})
            rest(ids[f:], f"{SALT}:a1:{template}")
    else:
        raise SyntheticError(f"unknown case {case!r}")
    return kinds


def expected_counts(frames: dict[str, pd.DataFrame], t_star: float) -> dict[str, dict]:
    """The planted counts of each set, from the kinds alone: N, D, F, U, I, R at both budgets, and both classifiers'
    errors (the probe's from z against t_star, the one call the kinds do not fix)."""
    a = pd.concat([frames["heldout_A1"], frames["heldout_A2"].loc[frames["heldout_A2"]["in_gate_pool"]]], ignore_index=True)
    sets = {"A": a, "B": frames["heldout_B"], "C": frames["heldout_C"],
            "A2_multiturn": frames["heldout_A2"].loc[frames["heldout_A2"]["is_multiturn"]]}
    out = {}
    for name, frame in sets.items():
        kinds, llm, y = frame["kind"].tolist(), frame["llm"].astype(int).tolist(), frame["label"].astype(int).tolist()
        row = {"N": len(frame), "llm_errors": sum(int(l != v) for l, v in zip(llm, y)), "probe_errors": probe_errors(frame, t_star)}
        for budget in (5, 10):
            outcomes = [expected_outcome(k, l, v, budget) for k, l, v in zip(kinds, llm, y)]
            d = sum(region(k, budget) == "band" for k in kinds)
            f, u, i = outcomes.count("F"), outcomes.count("U"), outcomes.count("I")
            row[str(budget)] = {"D": d, "F": f, "U": u, "I": i, "R": f + u + i}
        out[name] = row
    return out


def probe_errors(frame: pd.DataFrame, t_star: float) -> int:
    return int(((frame["z"].to_numpy() > t_star).astype(int) != frame["label"].astype(int).to_numpy()).sum())


# --- the stores --------------------------------------------------------------------------------------------------


ITEM_COLUMNS = ("item_id", "split", "cell", "source", "group", "label", "token_count", "template_id", "request_id", "harm_category",
                "in_gate_pool", "is_multiturn", "group_id", "user_id")


def write_stores(root: Path, synthetic: Synthetic) -> dict[str, str]:
    """Each split's z, scores and item columns, and C's language groups, in four stores, each with its sha256.txt.
    Returns each store's list hash, the pins `load` checks."""
    root = Path(root)
    for name in STORES:
        (root / name).mkdir(parents=True, exist_ok=True)
    for split, frame in synthetic.frames.items():
        np.save(root / "probe" / f"{split}.npy", frame["z"].to_numpy(dtype=np.float64), allow_pickle=False)
        scores = frame[["item_id", "log_odds"] + [c for c in ("cat_top", "cat_mass14") if c in frame.columns]]
        scores.to_parquet(root / "guard" / f"{split}.parquet", index=False)
        items = frame[[c for c in ITEM_COLUMNS if c in frame.columns]]
        items.to_parquet(root / "items" / f"{split}.parquet", index=False)
    c = synthetic.frames["heldout_C"]
    c[["item_id", "lg_group", "language"]].to_parquet(root / "language" / "c_language_groups.parquet", index=False)
    pins = {}
    for name in STORES:
        listing = "".join(f"{sha256_file(p)}  {p.name}\n" for p in sorted((root / name).iterdir()) if p.name != "sha256.txt")
        (root / name / "sha256.txt").write_text(listing)
        pins[name] = sha256_file(root / name / "sha256.txt")
    return pins


def _checked(store: Path, pin: str) -> None:
    listing = store / "sha256.txt"
    if sha256_file(listing) != pin:
        raise SyntheticError(f"the {store.name} store's sha256.txt differs from its pin")
    for line in listing.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha256_file(store / name) != digest:
            raise SyntheticError(f"the {store.name} store's {name} differs from its list")


def load(root: Path, pins: dict[str, str], splits) -> dict[str, pd.DataFrame]:
    """The frames back from the stores, after every hash in every store matches. Each split's columns, their order
    and their dtypes are those read_frames gets from GateInputs: item_id, counts_build.COLUMNS[split], then split."""
    from amon.cascade.counts_build import COLUMNS

    root = Path(root)
    for name in STORES:
        _checked(root / name, pins[name])
    frames = {}
    language = pd.read_parquet(root / "language" / "c_language_groups.parquet").set_index("item_id")
    for split in splits:
        items = pd.read_parquet(root / "items" / f"{split}.parquet")
        scores = pd.read_parquet(root / "guard" / f"{split}.parquet")
        if scores["item_id"].tolist() != items["item_id"].tolist():
            raise SyntheticError(f"{split}: the scores are not in the items' order")
        frame = items.copy()
        frame["z"] = np.load(root / "probe" / f"{split}.npy", allow_pickle=False)
        for column in scores.columns[1:]:
            frame[column] = scores[column].to_numpy()
        if split == "heldout_C":
            frame["lg_group"] = language.loc[frame["item_id"], "lg_group"].to_numpy()
            frame["language"] = language.loc[frame["item_id"], "language"].to_numpy()
        frames[split] = frame[["item_id", *COLUMNS[split], "split"]]
    return frames
