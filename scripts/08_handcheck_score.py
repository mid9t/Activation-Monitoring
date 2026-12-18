"""Stage 08. Score the hand check.

Locked by Ryu's ruling on step 07 (2026-12-18, O2): stage 08 refuses unconditionally, before it opens any file, until
step 08's design replaces it. The design will move it onto labels_committed() and counts_unsealed(), keep the B supplement
out of the pooled rates (step 07 rules amendment, section 4), and set its blind output's allowlist.
"""

from __future__ import annotations

import argparse


class LockedError(SystemExit):
    pass


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Score hand-check labels (locked until step 08's design).").parse_args(argv)
    raise LockedError("08 refuses: stage 08 is locked until step 08's design (docs/Step 08 design) replaces it")


if __name__ == "__main__":
    raise SystemExit(main())
