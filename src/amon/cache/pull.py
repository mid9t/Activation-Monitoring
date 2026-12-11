"""T9: pull the cache from the Modal Volume and check every byte, and compare two cache copies.

The pull fetches exactly one directory, the build's cache (`<model_key>/<build>`), into an empty
local directory, then checks every file against the sha256.txt the job wrote (check_transfer).
compare_dirs compares two copies of the same splits byte for byte; it runs on Modal for the
interrupted copy, which never leaves the Volume.
"""

from __future__ import annotations

import filecmp
import subprocess
from pathlib import Path

from amon.provenance import sha256_file


def _files(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file())


def compare_dirs(old: Path, new: Path, splits: list[str]) -> dict:
    """Per split: every file of `old` against the same file in `new`, byte for byte."""
    old, new = Path(old), Path(new)
    result: dict = {"old": str(old), "new": str(new), "splits": {}}
    for split in splits:
        a, b = set(_files(old / split)), set(_files(new / split))
        same, differ = [], []
        for name in sorted(a & b):
            left, right = old / split / name, new / split / name
            equal = left.stat().st_size == right.stat().st_size and filecmp.cmp(left, right, shallow=False)
            (same if equal else differ).append(name)
        result["splits"][split] = {
            "files_old": len(a), "files_new": len(b), "identical": len(same), "different": differ,
            "only_old": sorted(a - b), "only_new": sorted(b - a),
            "bytes_old": sum((old / split / n).stat().st_size for n in a),
        }
    result["identical_files"] = sum(s["identical"] for s in result["splits"].values())
    result["different_files"] = sum(len(s["different"]) for s in result["splits"].values())
    return result


def modal_volume_fetch(volume: str, remote_dir: str, local_parent: Path) -> None:
    """`modal volume get <volume> <remote_dir> <local_parent>` puts the folder at local_parent/<name>."""
    modal = Path(__file__).resolve().parents[3] / ".venv" / "bin" / "modal"
    subprocess.run([str(modal), "volume", "get", volume, remote_dir, str(local_parent)], check=True)


def pull_cache(*, volume: str, remote_dir: str, local_dir: Path, fetch=modal_volume_fetch) -> dict:
    """Fetch remote_dir into the empty local_dir, then check every file against sha256.txt."""
    from amon.cache.verify import check_transfer

    local_dir = Path(local_dir)
    if Path(remote_dir).name != local_dir.name:
        raise ValueError(f"remote {remote_dir} and local {local_dir} name different directories")
    if local_dir.exists() and any(local_dir.iterdir()):
        raise FileExistsError(f"{local_dir} is not empty; pull into an empty directory")
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    if local_dir.exists():
        local_dir.rmdir()
    fetch(volume, remote_dir, local_dir.parent)
    transfer = check_transfer(local_dir)
    return {"local": str(local_dir), "remote": f"{volume}:{remote_dir}", "files": len(_files(local_dir)),
            "sha256_txt": sha256_file(local_dir / "sha256.txt") if (local_dir / "sha256.txt").is_file() else None,
            "transfer": transfer}
