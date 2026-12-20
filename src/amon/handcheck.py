"""The hand-check key's hash. The draw is amon.cascade.handcheck_draw (step 07); the score, the discount and the
tie-break are amon.cascade.score_compute (step 08 retired the old scoring functions here)."""

from __future__ import annotations

import hashlib
from pathlib import Path


def key_sha256(path: Path) -> str:
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return digest
