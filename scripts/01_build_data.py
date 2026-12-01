"""Stage 01. Build the item table, then stop for the owner to tag the pre-registration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from amon.config import load_config, require_paths
from amon.data import acceptance, normalize, render_and_tokenize, select_pools
from amon.data.build import cell_acceptance_table, cell_counts, load_c_code_exclusion_ids, prepare_wildchat, require_cells
from amon.data.render import write_input_ids
from amon.data.audit import SELECTED_CODE, exclusion_fingerprint
from amon.data.build import length_accounting
from amon.data.embed import embed_texts
from amon.data.resume import ResumeStore, source_hash
from amon.data.normalize import require_one_role, require_unique_ids
from amon.data.sources import download_raw, load_source, require_wildjailbreak_counts
from amon.io import write_json
from amon.memo import write_draft
from amon.provenance import publish_manifest, sha256_file, write_manifest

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
    argparse.ArgumentParser(description="Build processed items and splits.").parse_args(argv)
    paths = require_paths()
    data_cfg = load_config("data.yaml")
    models = load_config("models.yaml")
    root = paths.data_root
    data_cfg["excluded_item_ids"] = sorted(
        load_c_code_exclusion_ids(root / "processed" / "audits" / "c_code_exclusions.json")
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
    write_input_ids(processed / "input_ids", split_ids)
    if notes.get("a1_insertions") is not None:
        notes["a1_insertions"].to_parquet(processed / "a1_insertions.parquet", index=False)
    rubric = Path("prereg/rubric.md")
    rubric_sha = sha256_file(rubric) if rubric.is_file() else None
    write_draft(Path("prereg/gate1_memo.draft.md"), hashes, int(data_cfg["seed"]), rubric_sha)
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
    print(verdict)
    if not verdict["pass"]:
        print("stage 01 acceptance failed", file=sys.stderr)
        return 1
    print(
        "CHECKPOINT 1. The draft is prereg/gate1_memo.draft.md. "
        "prereg/gate1_memo.md was not modified. The owner reviews, commits, and tags gate1-prereg. "
        "The agent does not tag it.",
        file=sys.stderr,
    )
    return 0


def _items(root, data_cfg: dict, models: dict, resume: ResumeStore, template_tok=None):
    """Normalized sources and the selected item table, reloaded when a checkpoint matches."""
    code_norm = source_hash("src/amon/data/normalize.py", "src/amon/data/sources.py")
    frames = {}
    for name in SOURCES:
        spec = _spec(models, name)
        revision = spec["revision"]
        fingerprint = {"name": name, "revision": revision, "code": code_norm}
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
    }
    selected = resume.load_selected(selected_fp)
    if selected is not None:
        items, notes = selected
        print(f"resume selected items: {len(items)}", flush=True)
        return items, notes

    def embed_fn(texts):
        return embed_texts(
            texts,
            models["dedup"]["repo"],
            models["dedup"]["revision"],
            resume=resume,
            resume_name="dedup_embed",
        )

    def embed_fn_multilingual(texts):
        spec = models["dedup_multilingual"]
        return embed_texts(
            texts,
            spec["repo"],
            spec["revision"],
            resume=resume,
            resume_name="dedup_embed_multilingual",
        )

    def lid_fn(texts):
        from amon.data.language import predict_lid

        path = root / models["language_id"]["file"]
        return predict_lid(texts, path)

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
    resume.save_selected(items, notes, selected_fp)
    print(f"saved selected items: {len(items)}", flush=True)
    return items, notes


def _with_targets(rows: list[dict], cfg: dict) -> list[dict]:
    from amon.data.build import _target_map

    targets = _target_map(cfg)
    for row in rows:
        row["target"] = targets.get((row["role"], row["cell"]))
    return rows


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
