"""T11: pull step 03's outputs from the data Volume file by file, then hash every file.

The Volume is V1 and `modal volume get` can leave a partial file and still exit 0, so the pull
reads the job's sha256.txt first, fetches each listed file on its own, and checks every
SHA-256 (CLAUDE.md, Modal practice). Any mismatch raises; nothing is accepted on trust.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from amon.provenance import sha256_file


class PullError(RuntimeError):
    pass


def modal_fetch_file(volume: str, remote: str, local: Path) -> None:
    modal = Path(__file__).resolve().parents[3] / ".venv" / "bin" / "modal"
    subprocess.run([str(modal), "volume", "get", volume, remote, str(local)], check=True, capture_output=True)


def pull_files(*, volume: str, remote_dir: str, local_dir: Path, extra: dict[str, str] | None = None, fetch=modal_fetch_file) -> dict:
    """Fetch sha256.txt, then every file it lists, into the empty local_dir, and check each hash.
    `extra` maps remote names to local names for files written after sha256.txt (verify report)."""
    local_dir = Path(local_dir)
    if local_dir.exists() and any(local_dir.iterdir()):
        raise PullError(f"{local_dir} is not empty; pull into an empty directory")
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = remote_dir.rstrip("/")
    fetch(volume, f"{remote_dir}/sha256.txt", local_dir / "sha256.txt")
    listed = {name: digest for digest, name in (line.split("  ", 1) for line in (local_dir / "sha256.txt").read_text().splitlines() if line)}
    for name in sorted(listed):
        dest = local_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        fetch(volume, f"{remote_dir}/{name}", dest)
    problems = [f"missing {n}" for n in sorted(listed) if not (local_dir / n).is_file()]
    problems += [f"{n} does not match sha256.txt" for n in sorted(listed) if (local_dir / n).is_file() and sha256_file(local_dir / n) != listed[n]]
    if problems:
        raise PullError("; ".join(problems[:20]))
    extras = {}
    for remote, local in (extra or {}).items():
        dest = local_dir / local
        dest.parent.mkdir(parents=True, exist_ok=True)
        fetch(volume, f"{remote_dir}/{remote}", dest)
        extras[local] = sha256_file(dest)
    return {"files": len(listed), "bytes": sum((local_dir / n).stat().st_size for n in listed), "sha256_txt": sha256_file(local_dir / "sha256.txt"),
            "extras": extras, "remote": f"{volume}:{remote_dir}", "local": str(local_dir)}
