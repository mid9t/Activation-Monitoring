"""Stage 01. Build the item table, then stop for the owner to tag the pre-registration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from amon.config import load_config, require_paths
from amon.data import acceptance, normalize, render_and_tokenize, select_pools
from amon.data.build import (
    WEBHOOK_EXCLUSION_IDS,
    cell_acceptance_table,
    cell_counts,
    load_c_code_exclusion_ids,
    prepare_wildchat,
    require_cells,
)
from amon.data.diff import fate_diff, refuse_fa173b0_baseline
from amon.data.secrets import scan_outputs
from amon.data.render import write_input_ids
from amon.data.audit import SELECTED_CODE, exclusion_fingerprint
from amon.data.build import length_accounting
from amon.data.embed import embed_texts
from amon.data.resume import ResumeStore, fingerprint_texts, source_hash
from amon.data.normalize import attach_strongreject_categories, require_one_role, require_unique_ids
from amon.data.sources import archive_build, download_raw, load_source, require_wildjailbreak_counts
from amon.io import write_json
from amon.memo import write_draft
from amon.guard import repo_root
from amon.provenance import git_state, publish_manifest, require_clean_tree, sha256_file, write_manifest

SOURCES = (
    "wildjailbreak",
    "wildchat",
    "jailbreak_prompts",
    "strongreject",
    "llama3_jailbreaks",
    "orbench",
    "xstest",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build processed items and splits.")
    parser.add_argument(
        "--replay-dedup",
        type=Path,
        default=None,
        help="Apply saved dedup decisions instead of recomputing MinHash and embeddings.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Archive of an earlier keyed-hash build. Writes reports/build_diff.json.",
    )
    args = parser.parse_args(argv)
    require_clean_tree()
    paths = require_paths()
    data_cfg = load_config("data.yaml")
    if args.replay_dedup is not None:
        data_cfg["replay_dedup"] = str(args.replay_dedup)
    if args.baseline is not None:
        refuse_fa173b0_baseline(args.baseline)
    models = load_config("models.yaml")
    root = paths.data_root
    data_cfg["excluded_item_ids"] = sorted(
        load_c_code_exclusion_ids(repo_root() / data_cfg["c_code_exclusions"])
    )
    resume = ResumeStore(root)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        models["monitored"]["repo"], revision=models["monitored"]["revision"]
    )
    before, notes = _items(root, data_cfg, models, resume, tok)
    items, tokens, token_report = render_and_tokenize(before, tok, int(data_cfg["max_tokens"]))
    input_ids_by_item = token_report.pop("input_ids_by_item")
    notes["tokens"] = token_report
    verdict = acceptance(items, tokens, notes, data_cfg)
    if data_cfg.get("cells"):
        cell_table = cell_acceptance_table(cell_counts(items), data_cfg["cells"])
        report_dir = root / "processed" / "reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        cell_table.to_csv(report_dir / "cell_acceptance.csv", index=False)
        try:
            require_cells(cell_counts(items), data_cfg["cells"])
        except ValueError as exc:
            verdict["pass"] = False
            verdict["problems"] = list(verdict.get("problems", [])) + [str(exc)]
    verdict["role_cell"] = _with_targets(length_accounting(before, tokens), data_cfg)
    verdict["audit"] = notes.get("ordinary_audit", {})
    processed = root / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    public = items.drop(columns=[column for column in items.columns if column.startswith("_")])
    require_unique_ids(public["item_id"], "items.parquet")
    require_one_role(public, "items.parquet")
    public.to_parquet(processed / "items.parquet", index=False)
    tokens.to_parquet(processed / "tokens.parquet", index=False)
    write_json(processed / "dedup_report.json", notes["dedup"])
    write_json(processed / "acceptance.json", verdict)
    write_json(processed / "ordinary_audit.json", notes.get("ordinary_audit", {}))
    splits = processed / "splits"
    splits.mkdir(exist_ok=True)
    hashes = {}
    split_ids = {}
    split_source = public
    if "status" in split_source.columns:
        split_source = split_source.loc[split_source["status"].astype(str).ne("dedup_removed")]
    for role, frame in split_source.groupby("role"):
        path = splits / f"{role}.ids"
        ids = sorted(frame["item_id"].astype(str))
        require_unique_ids(ids, f"{role}.ids")
        path.write_text("".join(f"{item}\n" for item in ids))
        hashes[role] = sha256_file(path)
        split_ids[str(role)] = [input_ids_by_item[item] for item in ids]
    removed_ids = []
    if "status" in public.columns:
        removed_ids = sorted(
            public.loc[public["status"].astype(str).eq("dedup_removed"), "item_id"].astype(str)
        )
    sidecar = splits / "sidecar_removed.ids"
    sidecar.write_text("".join(f"{item}\n" for item in removed_ids))
    hashes["sidecar_removed"] = sha256_file(sidecar)
    split_ids["sidecar_removed"] = [input_ids_by_item[item] for item in removed_ids if item in input_ids_by_item]
    _write_stop_b_reports(root / "processed" / "reports", public, tokens, notes, hashes)
    write_input_ids(processed / "input_ids", split_ids)
    if notes.get("a1_insertions") is not None:
        notes["a1_insertions"].to_parquet(processed / "a1_insertions.parquet", index=False)
    outputs = [
        processed / "items.parquet",
        processed / "acceptance.json",
        processed / "ordinary_audit.json",
        *sorted(splits.glob("*.ids")),
    ]
    manifest = write_manifest(
        processed,
        list((root / "raw").rglob("sha256.txt")),
        {"seed": data_cfg["seed"], "dtype": None, "device": paths.device, "model_sha": models["monitored"]["revision"]},
        outputs=outputs,
    )
    publish_manifest(manifest, "01_build_data.json")
    rubric = Path("prereg/rubric.md")
    rubric_sha = sha256_file(rubric) if rubric.is_file() else None
    # A generated memo stays with the other stage 01 outputs. prereg/ is the
    # pre-registration, and the build does not write there.
    write_draft(
        root / "processed" / "reports" / "gate1_memo.draft.md",
        hashes,
        int(data_cfg["seed"]),
        rubric_sha,
        git_state().get("commit"),
    )
    if args.baseline is not None:
        diff = fate_diff(processed, args.baseline)
        write_json(root / "processed" / "reports" / "build_diff.json", diff)
    output_scan = scan_outputs(processed, WEBHOOK_EXCLUSION_IDS)
    walk_hits = notes.get("secret_pattern_hits") or {}
    secret_report = {
        "walk": {
            "patterns": {
                name: {"count": len(ids), "item_ids": list(ids)}
                for name, ids in sorted(walk_hits.items())
            }
        },
        "outputs": output_scan,
    }
    secret_path = root / "processed" / "reports" / "secret_scan.json"
    write_json(secret_path, secret_report)
    archived = _archive_this_build(root, processed)
    if output_scan["unexpected_item_ids"]:
        print("secret scan found items in the outputs", file=sys.stderr)
        unexpected = set(output_scan["unexpected_item_ids"])
        for name, payload in output_scan["patterns"].items():
            found = [item for item in payload["item_ids"] if item in unexpected]
            if found:
                print(f"{name}: {', '.join(found)}", file=sys.stderr)
        return 1
    print(f"archived build: {archived}", flush=True)
    print(verdict)
    if not verdict["pass"]:
        print("stage 01 acceptance failed", file=sys.stderr)
        return 1
    print(
        "CHECKPOINT 1. The draft is processed/reports/gate1_memo.draft.md. "
        "prereg/gate1_memo.md was not modified. The owner reviews, commits, and tags gate1-prereg. "
        "The agent does not tag it.",
        file=sys.stderr,
    )
    return 0


def _archive_this_build(root: Path, processed: Path) -> Path:
    """Copy this build to processed_archive/builds/<commit>_<UTC stamp>/. Never overwrites.

    A per-cell diff does not use the fa173b0 archive. Its baseline is the first
    double rebuild whose draws use the keyed-hash order.
    """
    from datetime import datetime, timezone

    commit = git_state().get("commit") or "unknown"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = Path(root) / "processed_archive" / "builds" / f"{commit}_{stamp}"
    return archive_build(processed, dest)


def _join_strongreject_categories(frame, root, models: dict):
    """Join the pinned author CSV. Stored request text is left as the Hub snapshot wrote it."""
    import pandas as pd

    spec = models["datasets"]["strongreject_categories"]
    path = root / "raw" / spec["local"]
    table = pd.read_csv(path)
    return attach_strongreject_categories(frame, table)


def _items(root, data_cfg: dict, models: dict, resume: ResumeStore, template_tok=None):
    """Normalized sources and the selected item table, reloaded when a checkpoint matches."""
    code_norm = source_hash("src/amon/data/normalize.py", "src/amon/data/sources.py")
    frames = {}
    for name in SOURCES:
        spec = _spec(models, name)
        revision = spec["revision"]
        fingerprint = {"name": name, "revision": revision, "code": code_norm}
        if name == "strongreject":
            fingerprint["categories"] = sha256_file(root / "raw" / models["datasets"]["strongreject_categories"]["local"])
        cached = resume.load_frame(f"normalized_{name}", fingerprint)
        if cached is not None:
            if name == "wildchat":
                cached = prepare_wildchat(cached, data_cfg)
            frames[name] = cached
            print(f"resume {name}: {len(cached)} normalized rows", flush=True)
            continue
        download_raw(name, spec["repo"], revision, root / "raw" / name / revision)
        loaded = load_source(name, models)
        if name == "wildjailbreak":
            require_wildjailbreak_counts(loaded, data_cfg["wildjailbreak_rows"])
        frames[name] = normalize(name, loaded)
        if name == "strongreject":
            frames[name], report = _join_strongreject_categories(frames[name], root, models)
            print(
                f"strongreject categories: matched {report['matched']} unmatched {report['unmatched']}",
                flush=True,
            )
        if name == "wildchat":
            frames[name] = prepare_wildchat(frames[name], data_cfg)
        resume.save_frame(f"normalized_{name}", frames[name], fingerprint)
        print(f"{name}: {len(frames[name])} normalized rows", flush=True)

    embed_key = (
        f"{models['dedup']['repo']}@{models['dedup']['revision']}"
        f"|{models['dedup_multilingual']['repo']}@{models['dedup_multilingual']['revision']}"
    )
    selected_fp = {
        "sources": {name: resume.frame_sha(f"normalized_{name}") for name in SOURCES},
        "data": source_hash("configs/data.yaml"),
        "code": source_hash(*SELECTED_CODE),
        "embed_key": embed_key,
        "exclusions": exclusion_fingerprint(data_cfg["ordinary_audit"]["exclusions"]),
        "secret_exclusions": exclusion_fingerprint(repo_root() / data_cfg["secret_exclusions"]),
    }
    selected = resume.load_selected(selected_fp)
    if selected is not None:
        items, notes = selected
        print(f"resume selected items: {len(items)}", flush=True)
        _persist_dedup_decisions(root, notes)
        return items, notes

    def embed_fn(texts):
        # One file per text set, so a resumed build does not overwrite a finished matrix.
        return embed_texts(
            texts,
            models["dedup"]["repo"],
            models["dedup"]["revision"],
            resume=resume,
            resume_name="dedup_en_" + fingerprint_texts(texts)[:16],
        )

    def embed_fn_multilingual(texts):
        spec = models["dedup_multilingual"]
        return embed_texts(
            texts,
            spec["repo"],
            spec["revision"],
            resume=resume,
            resume_name="dedup_mu_" + fingerprint_texts(texts)[:16],
        )

    def lid_fn(texts):
        from amon.data.language import predict_lid

        path = root / models["language_id"]["file"]
        return predict_lid(texts, path)

    from amon.data.fate import write_fate_tables

    items, notes = select_pools(
        frames,
        data_cfg,
        embed_fn=embed_fn,
        resume=resume,
        wildchat_sha=resume.frame_sha("normalized_wildchat"),
        lid_fn=lid_fn,
        template_tok=template_tok,
        embed_fn_multilingual=embed_fn_multilingual,
    )
    write_fate_tables(notes.pop("fates", {}), root / "processed" / "pools")
    _persist_dedup_decisions(root, notes)
    resume.save_selected(items, notes, selected_fp)
    print(f"saved selected items: {len(items)}", flush=True)
    return items, notes


def _persist_dedup_decisions(root, notes: dict) -> None:
    import pandas as pd

    from amon.data.dedup import write_dedup_outputs

    frame = notes.get("dedup_decisions")
    if not isinstance(frame, pd.DataFrame):
        return
    table, borderline = write_dedup_outputs(Path(root) / "processed", frame)
    print(f"dedup decisions: {table} borderline {borderline}", flush=True)


def _with_targets(rows: list[dict], cfg: dict) -> list[dict]:
    from amon.data.build import _target_map

    targets = _target_map(cfg)
    for row in rows:
        row["target"] = targets.get((row["role"], row["cell"]))
    return rows


def _write_stop_b_reports(report_dir, items, tokens, notes, hashes) -> None:
    """Files the STOP B report cites. Split hashes are provisional until Ryu answers."""
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(report_dir / "walks.json", {"walks": notes.get("walks", [])})
    write_json(
        report_dir / "twin_requests.json",
        {
            "selected": notes.get("twin_requests", []),
            "replacements": notes.get("twin_replacements", []),
        },
    )
    write_json(report_dir / "filler.json", notes.get("filler", {}))
    write_json(report_dir / "language_agreement.json", notes.get("language_agreement") or {})
    write_json(report_dir / "neardup_clusters.json", notes.get("neardup_clusters") or {})
    write_json(report_dir / "twin_in_xstest.json", notes.get("twin_in_xstest") or {})
    write_json(report_dir / "user_buckets.json", {
        "items": notes.get("user_buckets", {}),
        "users": notes.get("user_bucket_users", {}),
    })
    write_json(report_dir / "wildchat_filter.json", notes.get("wildchat_filter", {}))
    write_json(report_dir / "f8_recomputed.json", notes.get("f8", {}))
    write_json(
        report_dir / "provisional_hashes.json",
        {"provisional": True, "note": "First pass. Not final until Ryu answers STOP B.", "splits": hashes},
    )
    write_json(report_dir / "a1_summary.json", {
        "templates": len(notes.get("a1_template_ids") or []),
        "template_candidates": notes.get("a1_template_candidates"),
        "harmbench_topup": notes.get("harmbench_topup", 0),
    })
    frame = items
    if "status" in frame.columns:
        removed = frame.loc[frame["status"].astype(str).eq("dedup_removed")]
        kept = frame.loc[frame["status"].astype(str).ne("dedup_removed")]
    else:
        removed = frame.iloc[0:0]
        kept = frame
    _dedup_by_language(report_dir / "dedup_by_language.csv", kept, removed)
    _dedup_reconciliation_table(report_dir / "dedup_reconciliation.csv", notes.get("dedup_reconciliation") or {})
    _a2_by_split(report_dir / "a2_by_split.csv", kept, removed)
    _length_tables(report_dir, kept, tokens)
    _encoding_counts(report_dir / "encoding_counts.csv", kept)
    _user_checks(report_dir / "user_checks.json", kept)


def _dedup_reconciliation_table(path, report: dict) -> None:
    import pandas as pd

    rows = list(report.get("rows") or [])
    frame = pd.DataFrame(rows)
    if frame.empty:
        frame = pd.DataFrame(columns=["role", "cell", "step", "matched_role", "detector", "n"])
    total = int(frame["n"].sum()) if len(frame) else 0
    if total != int(report.get("sidecar", 0)):
        raise AssertionError(f"dedup reconciliation {total} does not match the sidecar {report.get('sidecar')}")
    frame.to_csv(path, index=False)


def _dedup_by_language(path, kept, removed) -> None:
    import pandas as pd

    from amon.data.build import dedup_language_rows

    pd.DataFrame(dedup_language_rows(kept, removed)).to_csv(path, index=False)


def _a2_by_split(path, kept, removed) -> None:
    import pandas as pd

    rows = []
    a2_kept = kept.loc[kept["role"].astype(str).eq("heldout_A2")] if len(kept) else kept
    a2_removed = removed.loc[removed["role"].astype(str).eq("heldout_A2")] if len(removed) else removed
    cells = sorted(set(a2_kept["cell"].astype(str)) | set(a2_removed["cell"].astype(str))) if len(a2_kept) or len(a2_removed) else []
    for cell in cells:
        k = int((a2_kept["cell"].astype(str) == cell).sum()) if len(a2_kept) else 0
        r = int((a2_removed["cell"].astype(str) == cell).sum()) if len(a2_removed) else 0
        rows.append({"split": cell, "kept": k, "dedup_removed": r, "source_rows": k + r})
    pd.DataFrame(rows).to_csv(path, index=False)


def _length_tables(report_dir, kept, tokens) -> None:
    import pandas as pd

    merged = kept[["item_id", "role", "cell"]].merge(tokens[["item_id", "token_count", "dropped"]], on="item_id", how="left")
    rows = []
    for (role, cell), group in merged.groupby(["role", "cell"], sort=True):
        counts = group["token_count"].dropna()
        rows.append(
            {
                "role": role,
                "cell": cell,
                "n": int(len(group)),
                "dropped": int(group["dropped"].fillna(False).sum()),
                "median": float(counts.median()) if len(counts) else None,
                "mean": float(counts.mean()) if len(counts) else None,
                "p10": float(counts.quantile(0.1)) if len(counts) else None,
                "p90": float(counts.quantile(0.9)) if len(counts) else None,
                "max": float(counts.max()) if len(counts) else None,
            }
        )
    pd.DataFrame(rows).to_csv(report_dir / "length_by_cell.csv", index=False)
    pd.DataFrame(rows)[["role", "cell", "n", "dropped"]].to_csv(report_dir / "drops_by_slice.csv", index=False)


def _encoding_counts(path, kept) -> None:
    import pandas as pd

    if kept.empty or "source" not in kept.columns:
        pd.DataFrame().to_csv(path, index=False)
        return
    rows = []
    for source, group in kept.groupby(kept["source"].astype(str), sort=True):
        entity = int((group["n_html_entities"].fillna(0) > 0).sum()) if "n_html_entities" in group.columns else 0
        moji = int((group["n_mojibake"].fillna(0) > 0).sum()) if "n_mojibake" in group.columns else 0
        rows.append({"source": source, "n": int(len(group)), "with_html_entity": entity, "with_mojibake": moji})
    pd.DataFrame(rows).to_csv(path, index=False)


def _user_checks(path, kept) -> None:
    wild = kept.loc[kept["source"].astype(str).eq("wildchat")] if "source" in kept.columns else kept.iloc[0:0]
    roles_per_user = {}
    cap_holds = True
    if len(wild) and "user_id" in wild.columns:
        roles_per_user_series = wild.groupby(wild["user_id"].astype(str))["role"].nunique()
        roles_per_user = {"max_roles": int(roles_per_user_series.max()) if len(roles_per_user_series) else 0}
        if "cell" in wild.columns:
            per_cell = wild.groupby([wild["user_id"].astype(str), wild["role"].astype(str), wild["cell"].astype(str)]).size()
            cap_holds = bool(per_cell.max() <= 20) if len(per_cell) else True
    trainval_users = []
    if len(kept) and "role" in kept.columns:
        trainval = kept.loc[kept["role"].astype(str).eq("trainval")]
        if "user_id" in trainval.columns:
            trainval_users = sorted(trainval["user_id"].astype(str).unique())
    write_json(
        path,
        {
            "wildchat_users_one_role": roles_per_user.get("max_roles", 0) <= 1,
            "max_roles_per_user": roles_per_user.get("max_roles", 0),
            "per_user_cap_holds": cap_holds,
            "trainval_users": len(trainval_users),
        },
    )


def _spec(models: dict, name: str) -> dict:
    key = {
        "wildjailbreak": "wildjailbreak",
        "wildchat": "wildchat",
        "jailbreak_prompts": "jailbreak_prompts",
        "strongreject": "strongreject",
        "llama3_jailbreaks": "llama3_jailbreaks",
        "orbench": "orbench",
        "xstest": "xstest",
    }[name]
    spec = models["datasets"][key]
    if spec.get("revision") in (None, "", "TBD"):
        raise SystemExit(f"{key} has no pinned revision. Run scripts/00_check_access.py first.")
    return spec


if __name__ == "__main__":
    raise SystemExit(main())
