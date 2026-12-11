"""Step 03 on Modal: Llama Guard scoring on step 02's image, unchanged (D9).

    modal run src/amon/llm/modal_app.py --mode weights    # CPU: Llama-Guard-3-8B into Volume amon-hf
"""

from __future__ import annotations

from pathlib import Path

from amon.cache.modal_app import HF_SECRET, HF_SECRET_KEY, VOLUME_HF, download_snapshot

GUARD_REPO = "meta-llama/Llama-Guard-3-8B"
GUARD_REVISION = "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425"


def download_guard(hf_root: Path) -> dict:
    """Llama-Guard-3-8B at the pinned revision, with step 02's file patterns, and its weights list."""
    return download_snapshot(hf_root, GUARD_REPO, GUARD_REVISION)


# --- Modal objects, defined only where modal is installed --------------------------------

try:
    import modal
except ImportError:
    modal = None

if modal is not None:
    from amon.cache.modal_app import hf_volume, image  # step 02's image object itself

    app = modal.App("amon-step03-guard")

    @app.function(image=image, volumes={str(VOLUME_HF): hf_volume},
                  secrets=[modal.Secret.from_name(HF_SECRET, required_keys=[HF_SECRET_KEY])],
                  cpu=4, memory=16384, timeout=2 * 3600, retries=0)
    def download_guard_weights() -> dict:
        listed = download_guard(VOLUME_HF)
        hf_volume.commit()
        return listed
