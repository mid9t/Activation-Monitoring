"""Stage 06b. The full counts report, counts_report.md, from the pinned counts store.

Locked. The counts stay sealed until Ryu's hand-check labels are committed (design: What Ryu sees before labelling,
D4, D9). Step 07's design names the committed file that proves the labels are done; until it does, this script
refuses, whatever the arguments, and opens no file of the store.
"""

from __future__ import annotations

import argparse

class LockedError(SystemExit):
    pass


def labels_committed() -> bool:
    """Step 07's design names the committed file that proves the labels are done, and this check is written then.
    Until it is, the answer is always no."""
    return False


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Write counts_report.md once the hand-check labels are committed.").parse_args(argv)
    if not labels_committed():
        raise LockedError("06b refuses: the counts are sealed until the hand-check labels are committed, and step 07's "
                          "design has not yet named the proof it looks for")
    raise LockedError("06b refuses: the report is written once step 07 names the proof")


if __name__ == "__main__":
    raise SystemExit(main())
