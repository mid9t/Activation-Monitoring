"""Stage 06b. The full counts report, counts_report.md, from the pinned counts store (step 08's D15).

The counts stay sealed until counts_unsealed holds (step 07 rules section 8, as step 08's rules amend it): every drawn
hand-check round's labels are committed, the latest pinned stage 08 blind record owes no tie-break round, and kill
criterion 2 did not fire or an exit amendment is committed. Until then this script refuses, whatever the arguments,
and opens no file of the store. Then it writes reports/step06/counts_report.md once.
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
                          "committed, stage 08's pinned blind record owes no tie-break round, and kill criterion 2 is "
                          "cleared)")
    from amon.cascade.counts_report import CountsReportError, write_counts_report
    from amon.cascade.handcheck_config import load_handcheck_config
    from amon.guard import repo_root

    try:
        write_counts_report(repo=repo_root(), cfg=load_handcheck_config())
    except CountsReportError as error:
        print(str(error))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
