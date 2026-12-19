"""Stage 06b. The full counts report, counts_report.md, from the pinned counts store.

Locked. The counts stay sealed until counts_unsealed holds (step 07, D2; rules amendment section 8): every drawn hand-check
round's labels are committed, and stage 08's sealed blind record says no tie-break round is owed. Until then this
script refuses, whatever the arguments, and opens no file of the store.
"""

from __future__ import annotations

import argparse

from amon.cascade.handcheck_labels import counts_unsealed


class LockedError(SystemExit):
    pass


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Write counts_report.md once the seal is open.").parse_args(argv)
    if not counts_unsealed():
        raise LockedError("06b refuses: the counts are sealed until counts_unsealed holds (every drawn round's labels "
                          "committed, and stage 08's blind record owes no tie-break round)")
    raise LockedError("06b refuses: the counts report's writer comes with step 08's design")


if __name__ == "__main__":
    raise SystemExit(main())
