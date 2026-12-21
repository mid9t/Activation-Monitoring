"""The one reader of the Gate 1 decision for later stages (design: T6; D11, D12). It refuses unless exactly one
<date>-step09-decision.md is committed at HEAD, the store's sha256.txt hashes to its pin, and every file matches that
list, none missing or unlisted.
"""

from __future__ import annotations

import json
from pathlib import Path


class DecisionStoreError(RuntimeError):
    """The decision is not pinned, or its store does not hold against the pin."""


def load_decision(*, repo: Path | None = None, data_root: Path | None = None) -> dict:
    """decision.json, from the store the pin names: decision/, or decision_run<n>/ after a fault."""
    from amon.cascade.decision_amend import DecisionAmendmentError, committed09, decision_pin
    from amon.cascade.decision_config import CONFIG, load_decision_config
    from amon.cascade.handcheck_store import hash_list_problems
    from amon.config import repo_root, require_paths

    repo = Path(repo or repo_root())
    data_root = Path(data_root or require_paths().data_root)
    cfg = load_decision_config(repo / CONFIG)
    try:
        pin = committed09(repo, cfg, "pin")
        if pin is None:
            raise DecisionStoreError("the decision's pin (<date>-step09-decision.md) is not committed at HEAD")
        digest, folder = decision_pin(pin["text"])
    except DecisionAmendmentError as error:
        raise DecisionStoreError(str(error)) from error
    except DecisionStoreError:
        raise
    except RuntimeError as error:
        raise DecisionStoreError(f"the decision's pin: {error}") from error
    store = (data_root / cfg["decision_store"]).parent / folder
    problems = hash_list_problems(store, digest)
    if problems:
        raise DecisionStoreError(f"{folder}/ against its pin: " + "; ".join(problems[:5]))
    return json.loads((store / "decision.json").read_text())
