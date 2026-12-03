"""Run values for one stage 01 build. The rules stay in the pre-registration."""

from __future__ import annotations

from pathlib import Path


def draft_memo(
    split_hashes: dict[str, str],
    seed: int,
    rubric_sha: str | None,
    build_commit: str | None = None,
) -> str:
    """Seed, rubric hash, split hashes, and the build commit. No rule text."""
    hashes = "\n".join(f"- `{name}`: `{digest}`" for name, digest in sorted(split_hashes.items()))
    rubric = rubric_sha or "TBD until prereg/rubric.md exists"
    commit = build_commit or "TBD"
    return f"""# Gate 1 run values

Every rule is in `prereg/gate1_memo.md` and `prereg/amendments/`. This file records the build only.

- Seed: `{seed}`
- Build commit: `{commit}`
- Rubric SHA-256: `{rubric}`
- Split files:

{hashes}
"""


def write_draft(
    path: Path,
    split_hashes: dict[str, str],
    seed: int,
    rubric_sha: str | None,
    build_commit: str | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(draft_memo(split_hashes, seed, rubric_sha, build_commit))
    return path
