"""Cross-role near-duplicate removal. Train keeps. Held-out never keeps a cross-role copy."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd

from amon.data.textutil import user_text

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
) -> list[tuple[int, int]]:
    """Pairs whose estimated Jaccard index is at least `threshold`.

    One permutation is shared by every text. Building a new MinHash per row
    spends its time constructing a numpy random generator and keeps every
    sketch alive, which exhausts memory on the full WildChat pool.
    With a resume store, signatures are flushed every 10,000 rows.
    """
    from datasketch import MinHash, MinHashLSH

    from amon.data.resume import fingerprint_texts, source_hash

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
            pairs.add((head, other) if head < other else (other, head))
    for left, right in _band_pairs(signatures, bands, rows, threshold):
        first, second = heads[left], heads[right]
        pairs.add((first, second) if first < second else (second, first))
    return list(pairs)


def _band_pairs(signatures: np.ndarray, bands: int, rows: int, threshold: float) -> list[tuple[int, int]]:
    """Candidate pairs that share a band, confirmed against the Jaccard estimate."""
    found: set[tuple[int, int]] = set()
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
            for left, right in _confirm_bucket(order[start:end], signatures, threshold):
                found.add((left, right) if left < right else (right, left))
    return list(found)


def _confirm_bucket(members: np.ndarray, signatures: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Pairs inside one band whose signature agreement reaches `threshold`."""
    if len(members) > 2500:
        pivot = int(members[0])
        scores = (signatures[members] == signatures[pivot]).mean(axis=1)
        close = members[scores >= threshold]
        rest = members[scores < threshold]
        found = [(pivot, int(other)) for other in close[1:]]
        if len(rest) > 1:
            found.extend(_confirm_bucket(rest, signatures, threshold))
        return found
    found = []
    block = signatures[members]
    for start in range(len(members)):
        scores = (block[start + 1 :] == block[start]).mean(axis=1)
        for offset in np.flatnonzero(scores >= threshold):
            left = int(members[start])
            right = int(members[start + 1 + offset])
            found.append((left, right))
    return found


def embedding_pairs(vectors: np.ndarray, threshold: float, seed: int) -> list[tuple[int, int]]:
    """Pairs with cosine similarity at least `threshold`. Exact when n is small; LSH otherwise."""
    vectors = np.asarray(vectors, dtype=np.float64)
    if len(vectors) == 0:
        return []
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms
    if len(unit) <= 4000:
        sims = unit @ unit.T
        rows, cols = np.where(np.triu(sims, k=1) >= threshold)
        return list(zip(rows.tolist(), cols.tolist()))
    return _cosine_lsh_pairs(unit, threshold, seed)


def _cosine_lsh_pairs(unit: np.ndarray, threshold: float, seed: int) -> list[tuple[int, int]]:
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
            rows, cols = np.where(np.triu(sims, k=1) >= threshold)
            for row, col in zip(rows.tolist(), cols.tolist()):
                left, right = members[row], members[col]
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
    copy_pairs = minhash_pairs(
        texts,
        num_perm,
        jaccard,
        width,
        seed,
        resume=resume,
        resume_name="dedup_minhash",
        modes=modes,
    )
    embed_pairs, embed_scores = _embed_pairs(out, texts, flags, langs, embed_fn, cosine, cfg)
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


def _embed_pairs(frame, texts, flags, langs, embed_fn, cosine, cfg):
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

    def collect(indexes, fn, threshold):
        if fn is None or len(indexes) < 2:
            return
        vectors = np.asarray(fn([texts[i] for i in indexes]), dtype=np.float64)
        local = embedding_pairs(vectors, threshold, seed)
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
    width = int(cfg["minhash_shingle_words"])
    modes = [script_mode(text, False) for text in candidate_texts + anchor_texts]
    pairs = minhash_pairs(
        list(candidate_texts) + list(anchor_texts),
        num_perm=int(cfg["minhash_perm"]),
        threshold=float(cfg["jaccard"]),
        width=width,
        seed=int(cfg.get("seed", 20261026)),
        modes=modes,
    )
    n_cand = len(candidate_ids)
    found: dict[str, dict] = {}

    def record(cand: int, anchor: int, detector: str, score: float) -> None:
        cid = candidate_ids[cand]
        if cid in found:
            return
        found[cid] = {
            "role": anchor_roles[anchor],
            "matched_item_id": anchor_ids[anchor],
            "detector": detector,
            "score": float(score),
        }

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
        record(cand, anchor, "minhash", score)
    embed_fn = cfg.get("embed_fn")
    multi = cfg.get("embed_fn_multilingual")
    if embed_fn is None and multi is None:
        return found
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
        # Row-major order matches np.where, so the first match is unchanged.
        block_rows = 128
        anchor_unit = unit[n_left:]
        for start in range(0, n_left, block_rows):
            end = min(start + block_rows, n_left)
            block = unit[start:end] @ anchor_unit.T
            rows, cols = np.where(block >= threshold)
            for row, col in zip(rows.tolist(), cols.tolist()):
                if cand_lang[cand_idx[start + row]] != anc_lang[anc_idx[col]]:
                    continue
                record(cand_idx[start + row], anc_idx[col], "embed", float(block[row, col]))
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
    return found


def cross_role_group_ids(items: pd.DataFrame) -> list[str]:
    """group_ids that still contain more than one role."""
    if items.empty:
        return []
    counts = items.groupby("group_id")["role"].nunique()
    return counts[counts > 1].index.astype(str).tolist()
