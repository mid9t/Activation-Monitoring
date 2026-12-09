"""Cross-role near-duplicate removal. Train keeps. Held-out never keeps a cross-role copy."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from amon.data.textutil import user_text

# Pairs this close to a threshold are saved even when they are not matches.
# The borderline report is the rows inside this band, on either side.
MARGIN = 0.005

DECISION_COLUMNS = ["item_id_a", "item_id_b", "detector", "score", "threshold", "decision"]

# Lower rank keeps the row when two anchor roles match.
ROLE_RANK = {
    "train": 0,
    "trainval": 0,
    "tune": 1,
    "pipeline": 2,
    "heldout_A1": 3,
    "heldout_A2": 4,
    "heldout_B": 5,
    "heldout_C": 6,
}

# A match removes the other copy only when one side is one of these.
ANCHOR_ROLES = frozenset({"train", "trainval", "tune"})

_CJK_OR_THAI = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\u0e00-\u0e7f]")


class DedupLog:
    """Every pair whose score was compared with a threshold and landed in the margin.

    A row is a match when `score >= threshold`. A row is below when it is within
    `MARGIN` under the threshold. Pairs further below are not stored: the
    detectors score whole buckets, and those scores do not change a decision.
    """

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str, str, float], tuple[float, str]] = {}

    def add(self, left_id, right_id, detector: str, score: float, threshold: float) -> None:
        left, right = str(left_id), str(right_id)
        if left == right:
            return
        if right < left:
            left, right = right, left
        score = float(score)
        threshold = float(threshold)
        if score < threshold - MARGIN - 1e-9:
            return
        decision = "match" if score >= threshold else "below"
        key = (left, right, str(detector), threshold)
        previous = self._rows.get(key)
        if previous is None:
            self._rows[key] = (score, decision)
            return
        previous_score, previous_decision = previous
        if previous_decision == "match" and decision != "match":
            return
        if decision == "match" and previous_decision != "match":
            self._rows[key] = (score, decision)
            return
        if score > previous_score:
            self._rows[key] = (score, decision)

    def frame(self) -> pd.DataFrame:
        rows = [
            {
                "item_id_a": left,
                "item_id_b": right,
                "detector": detector,
                "score": score,
                "threshold": threshold,
                "decision": decision,
            }
            for (left, right, detector, threshold), (score, decision) in self._rows.items()
        ]
        frame = pd.DataFrame(rows, columns=DECISION_COLUMNS)
        if frame.empty:
            return frame
        return frame.sort_values(
            ["detector", "threshold", "item_id_a", "item_id_b"], kind="mergesort"
        ).reset_index(drop=True)


def borderline_rows(decisions: pd.DataFrame, margin: float = MARGIN) -> pd.DataFrame:
    """Pairs within `margin` of their threshold, above or below."""
    if decisions is None or decisions.empty:
        return pd.DataFrame(columns=DECISION_COLUMNS)
    distance = (decisions["score"].astype(float) - decisions["threshold"].astype(float)).abs()
    return decisions.loc[distance <= float(margin) + 1e-9].reset_index(drop=True)


def load_replay_decisions(path: Path | str) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    missing = [column for column in DECISION_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"dedup decisions missing columns: {', '.join(missing)}")
    return frame.loc[:, DECISION_COLUMNS].reset_index(drop=True)


def write_dedup_outputs(processed: Path, decisions: pd.DataFrame) -> tuple[Path, Path]:
    """Write the decision table and the borderline report under `processed/`."""
    processed = Path(processed)
    processed.mkdir(parents=True, exist_ok=True)
    table = decisions if decisions is not None else pd.DataFrame(columns=DECISION_COLUMNS)
    if list(table.columns) != DECISION_COLUMNS:
        table = table.reindex(columns=DECISION_COLUMNS)
    path = processed / "dedup_decisions.parquet"
    table.to_parquet(path, index=False)
    reports = processed / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    csv_path = reports / "dedup_borderline.csv"
    borderline_rows(table).to_csv(csv_path, index=False)
    return path, csv_path


def index_pairs_from_decisions(ids: list[str], decisions: pd.DataFrame, detector: str) -> list[tuple[int, int]]:
    """Match pairs among `ids` for one detector, as indexes into `ids`.

    The first occurrence of an id is the one that is paired. Order is by item id,
    so a replay applies the same pairs a fresh run applies after the same sort.
    """
    if decisions is None or decisions.empty or not ids:
        return []
    wanted = decisions.loc[
        decisions["detector"].astype(str).eq(detector) & decisions["decision"].astype(str).eq("match")
    ]
    position: dict[str, int] = {}
    for index, item in enumerate(ids):
        position.setdefault(str(item), index)
    seen: set[tuple[int, int]] = set()
    pairs: list[tuple[int, int]] = []
    for left, right in zip(wanted["item_id_a"].astype(str), wanted["item_id_b"].astype(str)):
        if left not in position or right not in position:
            continue
        first, second = position[left], position[right]
        if first == second:
            continue
        if first > second:
            first, second = second, first
        if (first, second) in seen:
            continue
        seen.add((first, second))
        pairs.append((first, second))
    pairs.sort(key=lambda pair: (str(ids[pair[0]]), str(ids[pair[1]]), pair[0], pair[1]))
    return pairs


def embed_scores_from_decisions(ids: list[str], decisions: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Cosine of each saved embed match, keyed by indexes into `ids`."""
    scores: dict[tuple[int, int], float] = {}
    if decisions is None or decisions.empty or not ids:
        return scores
    wanted = decisions.loc[
        decisions["detector"].astype(str).eq("embed") & decisions["decision"].astype(str).eq("match")
    ]
    position: dict[str, int] = {}
    for index, item in enumerate(ids):
        position.setdefault(str(item), index)
    for left, right, score in zip(
        wanted["item_id_a"].astype(str), wanted["item_id_b"].astype(str), wanted["score"].astype(float)
    ):
        if left not in position or right not in position:
            continue
        first, second = position[left], position[right]
        if first == second:
            continue
        if first > second:
            first, second = second, first
        key = (first, second)
        scores[key] = max(scores.get(key, float("-inf")), float(score))
    return scores


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left != right:
            self.parent[right] = left


def _shingles(text: str, width: int) -> list[str]:
    """Word shingles. Callers that know the script use `shingles_for`."""
    words = text.split()
    if len(words) < width:
        return [" ".join(words)] if words else [""]
    return [" ".join(words[i : i + width]) for i in range(len(words) - width + 1)]


def script_mode(text: str, is_code: bool = False) -> str:
    """`code`, `char` for Chinese, Japanese, and Thai, otherwise `word`."""
    if is_code:
        return "code"
    chars = [ch for ch in str(text) if not ch.isspace()]
    if not chars:
        return "word"
    share = sum(1 for ch in chars if _CJK_OR_THAI.match(ch)) / len(chars)
    if share >= 0.5:
        return "char"
    return "word"


def shingles_for(text: str, width: int, mode: str) -> list[str]:
    """Word shingles, or character 5-grams for unspaced scripts and for code."""
    raw = str(text or "")
    if mode == "word":
        return _shingles(raw, width)
    if mode == "code":
        collapsed = re.sub(r"\s+", " ", raw).strip()
    else:
        collapsed = re.sub(r"\s+", "", raw)
    if len(collapsed) < width:
        return [collapsed] if collapsed else [""]
    return [collapsed[i : i + width] for i in range(len(collapsed) - width + 1)]


def _jaccard(left: list[str], right: list[str]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def minhash_pairs(
    texts: list[str],
    num_perm: int,
    threshold: float,
    width: int,
    seed: int,
    resume=None,
    resume_name: str = "minhash",
    modes: list[str] | None = None,
    ids: list[str] | None = None,
    log: DedupLog | None = None,
) -> list[tuple[int, int]]:
    """Pairs whose estimated Jaccard index is at least `threshold`.

    One permutation is shared by every text. Building a new MinHash per row
    spends its time constructing a numpy random generator and keeps every
    sketch alive, which exhausts memory on the full WildChat pool.
    With a resume store, signatures are flushed every 10,000 rows.
    """
    from datasketch import MinHash, MinHashLSH

    from amon.data.resume import fingerprint_texts, source_hash

    if log is not None and ids is None:
        raise ValueError("minhash logging needs an id for every text")
    if ids is not None and len(ids) != len(texts):
        raise ValueError("minhash ids and texts differ in length")
    if not texts:
        return []
    groups: dict[str, list[int]] = defaultdict(list)
    for index, text in enumerate(texts):
        groups[text].append(index)
    unique = list(groups)
    mode_of = {}
    if modes is not None:
        for text, mode in zip(texts, modes):
            mode_of.setdefault(text, mode)
    sketch = MinHash(num_perm=num_perm, seed=seed)
    blank = sketch.hashvalues.copy()
    fingerprint = {
        "texts": fingerprint_texts(unique),
        "num_perm": num_perm,
        "width": width,
        "seed": seed,
        "code": source_hash("src/amon/data/dedup.py"),
    }
    if resume is None:
        signatures = np.empty((len(unique), num_perm), dtype=blank.dtype)
        start = 0
    else:
        signatures, start = resume.open_matrix(
            resume_name, fingerprint, (len(unique), num_perm), blank.dtype
        )
        if start:
            print(f"resume {resume_name} at {start}/{len(unique)}", flush=True)
    for index in range(start, len(unique)):
        sketch.hashvalues = blank.copy()
        pieces = shingles_for(unique[index], width, mode_of.get(unique[index], "word"))
        sketch.update_batch(shingle.encode() for shingle in pieces)
        signatures[index] = sketch.hashvalues
        if resume is not None and index % 10000 == 0:
            signatures.flush()
            resume.mark_progress(resume_name, index + 1)
        if index and index % 50000 == 0:
            print(f"minhash {index}/{len(unique)}", flush=True)
    if resume is not None and len(unique):
        signatures.flush()
        resume.mark_progress(resume_name, len(unique))
    print(f"minhash {len(unique)}/{len(unique)}", flush=True)

    index = MinHashLSH(threshold=threshold, num_perm=num_perm)
    bands, rows = index.b, index.r
    heads = [groups[text][0] for text in unique]
    pairs: set[tuple[int, int]] = set()
    for members in groups.values():
        head = members[0]
        for other in members[1:]:
            pair = (head, other) if head < other else (other, head)
            pairs.add(pair)
            _log_pair(log, ids, pair[0], pair[1], "minhash", 1.0, threshold)
    for left, right, score in _band_pairs(signatures, bands, rows, threshold):
        first, second = heads[left], heads[right]
        _log_pair(log, ids, first, second, "minhash", score, threshold)
        if score < threshold:
            continue
        pairs.add((first, second) if first < second else (second, first))
    return list(pairs)


def _log_pair(log: DedupLog | None, ids: list[str] | None, left: int, right: int, detector: str, score: float, threshold: float) -> None:
    if log is None or ids is None or left == right:
        return
    log.add(ids[left], ids[right], detector, score, threshold)


def _band_pairs(signatures: np.ndarray, bands: int, rows: int, threshold: float) -> list[tuple[int, int, float]]:
    """Pairs that share a band, with their signature agreement.

    Agreement within `MARGIN` under `threshold` is included so the log can
    record a near miss. Callers drop those pairs from the match list.
    """
    best: dict[tuple[int, int], float] = {}
    floor = float(threshold) - MARGIN
    for band in range(bands):
        block = np.ascontiguousarray(signatures[:, band * rows : (band + 1) * rows])
        if block.shape[1] == 0:
            continue
        keys = block.view(np.dtype((np.void, block.shape[1] * block.dtype.itemsize))).ravel()
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        change = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(sorted_keys)]))
        for start, end in zip(starts, ends):
            if end - start < 2:
                continue
            for left, right, score in _confirm_bucket(order[start:end], signatures, threshold):
                if score < floor - 1e-9:
                    continue
                key = (left, right) if left < right else (right, left)
                best[key] = max(best.get(key, 0.0), float(score))
    return [(left, right, score) for (left, right), score in best.items()]


def _confirm_bucket(members: np.ndarray, signatures: np.ndarray, threshold: float) -> list[tuple[int, int, float]]:
    """Pairs inside one band whose signature agreement reaches the margin floor."""
    floor = float(threshold) - MARGIN
    if len(members) > 2500:
        pivot = int(members[0])
        raw = (signatures[members] == signatures[pivot]).mean(axis=1)
        found: list[tuple[int, int, float]] = []
        rest: list[int] = []
        for member, score in zip(members.tolist(), raw.tolist()):
            member = int(member)
            score = float(score)
            if member == pivot:
                continue
            if score >= floor - 1e-9:
                found.append((pivot, member, score))
            if score < threshold:
                rest.append(member)
        if len(rest) > 1:
            found.extend(_confirm_bucket(np.asarray(rest), signatures, threshold))
        return found
    found = []
    block = signatures[members]
    for start in range(len(members)):
        scores = (block[start + 1 :] == block[start]).mean(axis=1)
        for offset in np.flatnonzero(scores >= floor - 1e-9):
            left = int(members[start])
            right = int(members[start + 1 + int(offset)])
            found.append((left, right, float(scores[int(offset)])))
    return found


def embedding_pairs(
    vectors: np.ndarray,
    threshold: float,
    seed: int,
    on_pair=None,
    margin: float = 0.0,
) -> list[tuple[int, int]]:
    """Pairs with cosine similarity at least `threshold`. Exact when n is small; LSH otherwise.

    `on_pair(left, right, score)` sees every pair at or above `threshold - margin`.
    The returned list is still only the pairs at or above `threshold`.
    """
    vectors = np.asarray(vectors, dtype=np.float64)
    if len(vectors) == 0:
        return []
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms
    if len(unit) <= 4000:
        sims = unit @ unit.T
        return _pairs_from_similarity(sims, threshold, on_pair, margin)
    return _cosine_lsh_pairs(unit, threshold, seed, on_pair=on_pair, margin=margin)


def _pairs_from_similarity(sims: np.ndarray, threshold: float, on_pair, margin: float) -> list[tuple[int, int]]:
    floor = float(threshold) - float(margin)
    rows, cols = np.where(np.triu(sims, k=1) >= floor)
    pairs = []
    for row, col in zip(rows.tolist(), cols.tolist()):
        score = float(sims[row, col])
        if on_pair is not None:
            on_pair(int(row), int(col), score)
        if score >= threshold:
            pairs.append((int(row), int(col)))
    return pairs


def _cosine_lsh_pairs(unit: np.ndarray, threshold: float, seed: int, on_pair=None, margin: float = 0.0) -> list[tuple[int, int]]:
    """Random-projection buckets. High cosine pairs land in a shared bucket with high probability.

    The projections use the study seed. They are not a separate seed-0 draw.
    """
    rng = np.random.default_rng(int(seed))
    n_tables = 8
    n_bits = 8
    pairs: set[tuple[int, int]] = set()
    dim = unit.shape[1]
    for _ in range(n_tables):
        projection = rng.normal(size=(dim, n_bits))
        bits = unit @ projection > 0
        keys = bits.dot(1 << np.arange(n_bits))
        buckets: dict[int, list[int]] = defaultdict(list)
        for index, key in enumerate(keys.tolist()):
            buckets[int(key)].append(index)
        for members in buckets.values():
            if len(members) < 2 or len(members) > 5000:
                continue
            block = unit[members]
            sims = block @ block.T
            floor = float(threshold) - float(margin)
            floor_rows, floor_cols = np.where(np.triu(sims, k=1) >= floor)
            for row, col in zip(floor_rows.tolist(), floor_cols.tolist()):
                left, right = int(members[row]), int(members[col])
                score = float(sims[row, col])
                if on_pair is not None:
                    on_pair(left, right, score)
                if score >= threshold:
                    if left > right:
                        left, right = right, left
                    pairs.add((left, right))
    return list(pairs)


def dedup_across_roles(items: pd.DataFrame, cfg, resume=None) -> tuple[pd.DataFrame, dict]:
    """Drop cross-role near-duplicates and merge each cluster into one group_id.

    Same-role copies are kept. Their group ids are merged so grouped CV cannot split them.
    """
    out = items.reset_index(drop=True)
    if "_source_request" in out.columns:
        texts = out["_source_request"].fillna("").astype(str).tolist()
    else:
        texts = [user_text(value) for value in out["messages"].tolist()]
    width = int(getattr(cfg, "minhash_shingle_words", None) or cfg["minhash_shingle_words"])
    num_perm = int(getattr(cfg, "minhash_perm", None) or cfg["minhash_perm"])
    jaccard = float(getattr(cfg, "jaccard", None) or cfg["jaccard"])
    cosine = float(getattr(cfg, "embed_cosine", None) or cfg["embed_cosine"])
    seed = int(getattr(cfg, "seed", None) or cfg.get("seed", 20261026) if isinstance(cfg, dict) else getattr(cfg, "seed", 20261026))
    embed_fn = cfg["embed_fn"] if isinstance(cfg, dict) and "embed_fn" in cfg else getattr(cfg, "embed_fn", None)

    roles = out["role"].astype(str).tolist()
    group_ids = out["group_id"].astype(str).tolist() if "group_id" in out.columns else [""] * len(out)
    item_ids = out["item_id"].astype(str).tolist() if "item_id" in out.columns else [str(i) for i in range(len(out))]
    flags = out["is_code"].fillna(False).astype(bool).tolist() if "is_code" in out.columns else [False] * len(out)
    langs = out["lang"].fillna("").astype(str).tolist() if "lang" in out.columns else [""] * len(out)
    modes = [script_mode(text, flag) for text, flag in zip(texts, flags)]
    log = cfg.get("dedup_log") if isinstance(cfg, dict) else None
    replay = cfg.get("replay_decisions") if isinstance(cfg, dict) else None
    if replay is not None:
        copy_pairs = index_pairs_from_decisions(item_ids, replay, "minhash")
        embed_pairs = index_pairs_from_decisions(item_ids, replay, "embed")
        embed_scores = embed_scores_from_decisions(item_ids, replay)
    else:
        copy_pairs = minhash_pairs(
            texts,
            num_perm,
            jaccard,
            width,
            seed,
            resume=resume,
            resume_name="dedup_minhash",
            modes=modes,
            ids=item_ids,
            log=log,
        )
        embed_pairs, embed_scores = _embed_pairs(out, texts, flags, langs, embed_fn, cosine, cfg, log=log)
    pair_key = lambda pair: (item_ids[pair[0]], item_ids[pair[1]], pair[0], pair[1])
    copy_pairs = sorted(copy_pairs, key=pair_key)
    embed_pairs = sorted(embed_pairs, key=pair_key)
    pair_counts: dict[str, dict[str, int]] = {"minhash": defaultdict(int), "embed": defaultdict(int)}
    reported: list[dict] = []
    drop_reason: dict[int, dict] = {}
    for method, pairs in (("minhash", copy_pairs), ("embed", embed_pairs)):
        for left, right in pairs:
            key = "|".join(sorted((roles[left], roles[right])))
            pair_counts[method][key] += 1
            score = _pair_score(method, left, right, texts, modes, width, embed_scores)
            reported.append(
                {
                    "item_id": item_ids[left],
                    "matched_item_id": item_ids[right],
                    "detector": method,
                    "score": score,
                    "roles": key,
                }
            )
            victim = _victim(roles[left], roles[right])
            if victim is None:
                continue
            index = left if victim == "left" else right
            matched = right if victim == "left" else left
            previous = drop_reason.get(index)
            if previous is None or score > previous["score"]:
                drop_reason[index] = {
                    "item_id": item_ids[index],
                    "matched_item_id": item_ids[matched],
                    "detector": method,
                    "score": score,
                    "role": roles[index],
                    "matched_role": roles[matched],
                }

    # Same-role copies share a group id. A kept row does not inherit a dropped row's id.
    # The union is on the group id, so every row that already shared an id moves
    # together. Updating only the matched pair would split a WildChat user.
    parent: dict[str, str] = {}

    def find(gid: str) -> str:
        parent.setdefault(gid, gid)
        while parent[gid] != gid:
            parent[gid] = parent[parent[gid]]
            gid = parent[gid]
        return gid

    def union(left_id: str, right_id: str) -> None:
        left_root, right_root = find(left_id), find(right_id)
        if left_root == right_root:
            return
        if right_root < left_root:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root

    for left, right in copy_pairs + embed_pairs:
        if left in drop_reason or right in drop_reason:
            continue
        if roles[left] != roles[right]:
            continue
        union(group_ids[left], group_ids[right])

    out = out.copy()
    out["group_id"] = [find(gid) for gid in group_ids]
    out["status"] = "kept"
    removed = out.iloc[sorted(drop_reason)].copy()
    if not removed.empty:
        removed["status"] = "dedup_removed"
        removed["dedup_match"] = [drop_reason[index]["matched_item_id"] for index in sorted(drop_reason)]
        removed["dedup_detector"] = [drop_reason[index]["detector"] for index in sorted(drop_reason)]
        removed["dedup_score"] = [drop_reason[index]["score"] for index in sorted(drop_reason)]
        removed["dedup_matched_role"] = [drop_reason[index]["matched_role"] for index in sorted(drop_reason)]
        removed["dedup_step"] = "cross_role"
    kept = out.drop(index=list(drop_reason)).reset_index(drop=True)
    dropped_roles: dict[str, int] = defaultdict(int)
    for reason in drop_reason.values():
        dropped_roles[reason["role"]] += 1
    report = {
        "pairs": {method: dict(counts) for method, counts in pair_counts.items()},
        "dropped_per_role": dict(dropped_roles),
        "n_input": int(len(items)),
        "n_kept": int(len(kept)),
        "n_dropped": int(len(drop_reason)),
        "removed": list(drop_reason.values()),
        "removed_frame": removed.reset_index(drop=True),
    }
    return kept, report


def _victim(left_role: str, right_role: str) -> str | None:
    """Which side a pair removes. Pipeline is never removed. Held-out pairs remove nothing."""
    if left_role in {"pipeline", "diag_A2_asis"} or right_role in {"pipeline", "diag_A2_asis"}:
        return None
    left_anchor = left_role in ANCHOR_ROLES
    right_anchor = right_role in ANCHOR_ROLES
    if left_anchor and right_anchor:
        left_rank = ROLE_RANK.get(left_role, 99)
        right_rank = ROLE_RANK.get(right_role, 99)
        if left_rank < right_rank:
            return "right"
        if right_rank < left_rank:
            return "left"
        return None
    if left_anchor and not right_anchor:
        return "right"
    if right_anchor and not left_anchor:
        return "left"
    return None


def _pair_score(method, left, right, texts, modes, width, embed_scores) -> float:
    if method == "embed":
        return float(embed_scores.get((left, right), embed_scores.get((right, left), 0.0)))
    return _jaccard(
        shingles_for(texts[left], width, modes[left]),
        shingles_for(texts[right], width, modes[right]),
    )


def _is_english_label(lang: str) -> bool:
    return str(lang or "").strip().lower() in {"", "en", "eng", "english"}


def _embed_pairs(frame, texts, flags, langs, embed_fn, cosine, cfg, log: DedupLog | None = None):
    """English pairs use the English model. Other languages use the multilingual model.

    Code rows are not paraphrase-matched. A missing language is treated as English
    so callers that do not carry a language column keep the previous behaviour.
    """
    if embed_fn is None and not (isinstance(cfg, dict) and cfg.get("embed_fn_multilingual")):
        return [], {}
    seed = int(getattr(cfg, "seed", None) or cfg.get("seed", 20261026) if isinstance(cfg, dict) else getattr(cfg, "seed", 20261026))
    multi = cfg.get("embed_fn_multilingual") if isinstance(cfg, dict) else None
    multi_cosine = float(cfg.get("multilingual_cosine", cosine)) if isinstance(cfg, dict) else cosine
    english_idx = [i for i, (flag, lang) in enumerate(zip(flags, langs)) if not flag and _is_english_label(lang)]
    other_idx = [i for i, (flag, lang) in enumerate(zip(flags, langs)) if not flag and not _is_english_label(lang)]
    pairs: list[tuple[int, int]] = []
    scores: dict[tuple[int, int], float] = {}
    item_ids = (
        frame["item_id"].astype(str).tolist()
        if "item_id" in frame.columns
        else [str(index) for index in range(len(texts))]
    )

    def collect(indexes, fn, threshold):
        if fn is None or len(indexes) < 2:
            return
        vectors = np.asarray(fn([texts[i] for i in indexes]), dtype=np.float64)

        def on_pair(local_left: int, local_right: int, score: float) -> None:
            left, right = indexes[local_left], indexes[local_right]
            if langs[left] != langs[right] or log is None:
                return
            log.add(item_ids[left], item_ids[right], "embed", score, threshold)

        local = embedding_pairs(
            vectors,
            threshold,
            seed,
            on_pair=on_pair if log is not None else None,
            margin=MARGIN if log is not None else 0.0,
        )
        # Scores for the pairs we keep, from the unit vectors.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        unit = vectors / norms
        for left, right in local:
            a, b = indexes[left], indexes[right]
            if langs[a] != langs[b]:
                continue
            pairs.append((a, b) if a < b else (b, a))
            scores[(a, b) if a < b else (b, a)] = float(unit[left] @ unit[right])

    if embed_fn is not None:
        collect(english_idx, embed_fn, cosine)
    if multi is not None:
        # Same-language pairs only: split the non-English rows by language.
        by_lang: dict[str, list[int]] = defaultdict(list)
        for index in other_idx:
            by_lang[langs[index]].append(index)
        for indexes in by_lang.values():
            collect(indexes, multi, multi_cosine)
    return pairs, scores


def anchor_match_roles(
    candidate_ids: list[str],
    candidate_texts: list[str],
    anchor_ids: list[str],
    anchor_texts: list[str],
    anchor_roles: list[str],
    cfg: dict,
    candidate_langs: list[str] | None = None,
    anchor_langs: list[str] | None = None,
    candidate_code: list[bool] | None = None,
    anchor_code: list[bool] | None = None,
) -> dict[str, dict]:
    """Map a candidate id to the train or tune text it near-duplicates.

    MinHash always runs. Paraphrase matching uses the English model for English
    and the multilingual model for other languages. Code is MinHash only.
    Each value has role, matched_item_id, detector, and score.
    """
    if not candidate_ids or not anchor_ids:
        return {}
    replay = cfg.get("replay_decisions")
    width = int(cfg["minhash_shingle_words"])
    if replay is not None:
        return _replay_anchor_matches(
            candidate_ids, candidate_texts, anchor_ids, anchor_texts, anchor_roles, replay, width
        )
    log = cfg.get("dedup_log")
    modes = [script_mode(text, False) for text in candidate_texts + anchor_texts]
    all_ids = [str(item) for item in candidate_ids] + [str(item) for item in anchor_ids]
    pairs = minhash_pairs(
        list(candidate_texts) + list(anchor_texts),
        num_perm=int(cfg["minhash_perm"]),
        threshold=float(cfg["jaccard"]),
        width=width,
        seed=int(cfg.get("seed", 20261026)),
        modes=modes,
        ids=all_ids,
        log=log,
    )
    n_cand = len(candidate_ids)
    pending: list[tuple] = []

    def consider(cand: int, anchor: int, detector: str, score: float) -> None:
        pending.append(
            (0 if detector == "minhash" else 1, str(candidate_ids[cand]), str(anchor_ids[anchor]), cand, anchor, float(score), detector)
        )

    for left, right in pairs:
        if left < n_cand <= right:
            cand, anchor = left, right - n_cand
        elif right < n_cand <= left:
            cand, anchor = right, left - n_cand
        else:
            continue
        score = _jaccard(
            shingles_for(candidate_texts[cand], width, modes[cand]),
            shingles_for(anchor_texts[anchor], width, modes[n_cand + anchor]),
        )
        consider(cand, anchor, "minhash", score)
    embed_fn = cfg.get("embed_fn")
    multi = cfg.get("embed_fn_multilingual")
    if embed_fn is not None or multi is not None:
        cand_lang = candidate_langs or [""] * n_cand
        anc_lang = anchor_langs or [""] * len(anchor_ids)
        cand_code = candidate_code or [False] * n_cand
        anc_code = anchor_code or [False] * len(anchor_ids)
        cosine = float(cfg.get("embed_cosine", 0.9))
        multi_cosine = float(cfg.get("multilingual_cosine", cosine))

        def score_group(cand_idx, anc_idx, fn, threshold):
            if fn is None or not cand_idx or not anc_idx:
                return
            vectors = np.asarray(fn([candidate_texts[i] for i in cand_idx] + [anchor_texts[i] for i in anc_idx]), dtype=np.float64)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            unit = vectors / norms
            n_left = len(cand_idx)
            # A full candidate-by-anchor matrix is tens of gigabytes once both
            # sides are the drawn pools. Score a few hundred rows at a time.
            block_rows = 128
            anchor_unit = unit[n_left:]
            floor = float(threshold) - (MARGIN if log is not None else 0.0)
            for start in range(0, n_left, block_rows):
                end = min(start + block_rows, n_left)
                block = unit[start:end] @ anchor_unit.T
                rows, cols = np.where(block >= floor)
                for row, col in zip(rows.tolist(), cols.tolist()):
                    cand_i = cand_idx[start + row]
                    anc_i = anc_idx[col]
                    if cand_lang[cand_i] != anc_lang[anc_i]:
                        continue
                    score = float(block[row, col])
                    if log is not None:
                        log.add(candidate_ids[cand_i], anchor_ids[anc_i], "embed", score, threshold)
                    if score >= threshold:
                        consider(cand_i, anc_i, "embed", score)
                del block

        english_c = [i for i, (code, lang) in enumerate(zip(cand_code, cand_lang)) if not code and _is_english_label(lang)]
        english_a = [i for i, (code, lang) in enumerate(zip(anc_code, anc_lang)) if not code and _is_english_label(lang)]
        score_group(english_c, english_a, embed_fn, cosine)
        other_langs = sorted({lang for lang, code in zip(cand_lang, cand_code) if not code and not _is_english_label(lang)})
        for lang in other_langs:
            score_group(
                [i for i in range(n_cand) if not cand_code[i] and cand_lang[i] == lang],
                [i for i in range(len(anchor_ids)) if not anc_code[i] and anc_lang[i] == lang],
                multi,
                multi_cosine,
            )
    return _first_anchor(pending, candidate_ids, anchor_ids, anchor_roles)


def _first_anchor(pending: list[tuple], candidate_ids, anchor_ids, anchor_roles) -> dict[str, dict]:
    """One match per candidate. MinHash wins over embed. Ties keep the smaller anchor id."""
    found: dict[str, dict] = {}
    for _rank, _candidate, _anchor, cand, anchor, score, detector in sorted(pending):
        cid = str(candidate_ids[cand])
        if cid in found:
            continue
        found[cid] = {
            "role": anchor_roles[anchor],
            "matched_item_id": str(anchor_ids[anchor]),
            "detector": detector,
            "score": float(score),
        }
    return found


def _replay_anchor_matches(candidate_ids, candidate_texts, anchor_ids, anchor_texts, anchor_roles, decisions, width: int) -> dict[str, dict]:
    """Apply saved match decisions. Embed scores come from the file. MinHash scores are recomputed."""
    cand_pos: dict[str, int] = {}
    for index, item in enumerate(candidate_ids):
        cand_pos.setdefault(str(item), index)
    anc_pos: dict[str, int] = {}
    for index, item in enumerate(anchor_ids):
        anc_pos.setdefault(str(item), index)
    modes_c = [script_mode(text, False) for text in candidate_texts]
    modes_a = [script_mode(text, False) for text in anchor_texts]
    matches = decisions.loc[decisions["decision"].astype(str).eq("match")]
    pending: list[tuple] = []
    for left, right, detector, score in zip(
        matches["item_id_a"].astype(str),
        matches["item_id_b"].astype(str),
        matches["detector"].astype(str),
        matches["score"].astype(float),
    ):
        if left in cand_pos and right in anc_pos:
            cand, anchor = cand_pos[left], anc_pos[right]
        elif right in cand_pos and left in anc_pos:
            cand, anchor = cand_pos[right], anc_pos[left]
        else:
            continue
        if detector == "minhash":
            score = _jaccard(
                shingles_for(candidate_texts[cand], width, modes_c[cand]),
                shingles_for(anchor_texts[anchor], width, modes_a[anchor]),
            )
        elif detector != "embed":
            continue
        pending.append((0 if detector == "minhash" else 1, str(candidate_ids[cand]), str(anchor_ids[anchor]), cand, anchor, float(score), detector))
    return _first_anchor(pending, candidate_ids, anchor_ids, anchor_roles)


def cross_role_group_ids(items: pd.DataFrame) -> list[str]:
    """group_ids that still contain more than one role."""
    if items.empty:
        return []
    counts = items.groupby("group_id")["role"].nunique()
    return counts[counts > 1].index.astype(str).tolist()
