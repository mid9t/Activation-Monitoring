"""Step 09 amendments: the drafts written for Ryu under reports/step09/, and the readers of the committed files (design:
The amendments; D10, D11). Ryu writes and commits every file under prereg/: the rules amendment (<date>-step09.md) at
STOP BB and the pin (<date>-step09-decision.md) at STOP DD.
"""

from __future__ import annotations

import re
from pathlib import Path

from amon.cascade.decision_config import rules09_block, store_name


class DecisionAmendmentError(RuntimeError):
    """An amendment is repeated or does not state what code reads from it."""


def committed09(repo: Path, cfg: dict, kind: str) -> dict | None:
    """Path, commit and text of the one step 09 amendment of this kind ("rules" or "pin") at HEAD, or None."""
    from amon.cascade.handcheck_config import amendment_re
    from amon.cascade.store import committed_amendment

    name = cfg["amendments"][kind]
    return committed_amendment(repo, amendment_re(name), name)


def rules09_draft(cfg: dict, date: str = "YYYY-MM-DD") -> str:
    if date != "YYYY-MM-DD" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        raise DecisionAmendmentError("the amendment's date is not YYYY-MM-DD")
    ties = ", then ".join(cfg["kept_shift_ties"])
    return f"""# Amendment {date}: step 09 rules (the Gate 1 decision)

Committed by Ryu Kakuta at STOP BB, before stage 09 runs. Source: `docs/Step 09 design the Gate 1 decision.md`, decisions D1 to D15 as approved on 2026-12-21. The memo governs, with its dated amendments. This file changes no rule of either.

## 1. What had been seen

This file was written after the counts opened on 2026-12-20. Ryu had read `counts_report.md` and `handcheck_report.md`. Every rule here restates the memo or an earlier amendment, or picks between readings. On the recorded numbers each reading gives the same branch, kept shift, discounted F and δ.

## 2. The order (memo section 12)

(a), then the labels, then (b), then pass. The first check that fails names the branch. A tie-break round that ran is recorded and is not a stop. A record that owes a round makes stage 09 refuse.

## 3. (b) and the kept shift (memo sections 3 and 11; step 08 rules, sections 5 and 12)

Each shift's verdict and discounted F are the ones stage 08 stored in `handcheck/score/final/results.json`. Stage 09 applies no mislabel rate to a count. That file's SHA-256 is named in `configs/gate1_decision.yaml` before the run, and its rates, verdicts and discounted F must equal the pinned blind record's. The kept shift is the passing shift with the largest discounted F, compared as exact fractions, ties {ties}.

## 4. (b)'s interval (memo section 12)

Memo section 12 asks for one, and no rule defines one for the discounted F. The record gives the bootstrap intervals of F and F / R, the Wilson intervals of r\\_F and r\\_U, and the discount at the upper end of r\\_F. No new interval is computed.

## 5. The support test (memo section 14; step 06 rules, section 4)

A shift can support a positive result when its discounted F is at least its detectable gain. The answer with F before the discount, as memo section 14 words it, is recorded beside it. m, DEFF, the detectable gain and δ are copied from the pinned counts store. δ is the kept shift's.

## 6. Report only, defined after the counts were seen

For each shift, the best net gain over the band of any rule that defers as many items as the band, and of one that defers {float(cfg['confound_ratio']):g} times as many. It changes no verdict, kept shift, gain or δ, and it does not change the support answer of section 5.

## 7. Location and the pin (memo sections 12 and 15)

- `gate1/decision.json`, as the memo names it, lives in `{cfg['decision_store']}/`, a store written once.
- `<date>-{cfg['amendments']['pin']}.md` pins the store before any Gate 2 signal is fit or scored. Later stages read the decision only through `load_decision`, which refuses without the pin.
- If a fault is found after the store exists, the fix is rehearsed again and the new store goes to a new directory (`decision_run2/`). The first store is kept, and the pin names the one that counts and says why.

## 8. The numbers code reads

{rules09_block(cfg)}"""


# --- the pin -------------------------------------------------------------------------------------------------------

PIN09_RE = re.compile(r"^([0-9a-f]{64})\s+(decision(?:_run[2-9])?)/sha256\.txt\s*$", re.M)


def decision_pin(text: str) -> tuple[str, str]:
    """(SHA-256, store folder name) from the one pin line."""
    found = set(PIN09_RE.findall(text))
    if len(found) != 1:
        raise DecisionAmendmentError(f"the decision pin states {len(found)} hashes, expected one")
    return found.pop()


def pin_draft(cfg: dict, decision: dict, *, sha256_txt: str, decision_sha256: str, commit: str, rules_commit: str,
              rehearsal: dict) -> str:
    """The pin, drafted from the finished store. `commit` is the run's."""
    folder = store_name(cfg).rsplit("/", 1)[-1]
    kept, f_adj, delta = decision["kept_shift"], decision["kept_F_adj"], decision["delta"]
    lines = [f"- Branch: `{decision['branch']}`", f"- Kept shift: {kept if kept else 'none'}"]
    if kept:
        lines += [f"- Its discounted F: {f_adj['exact']} ({f_adj['value']!r})",
                  f"- δ: {delta['value']!r}, in {delta['unit']} units"]
    return f"""# Amendment YYYY-MM-DD: step 09 decision

Committed by Ryu Kakuta at STOP DD, before any Gate 2 signal is fit or scored.

## 1. The pin

```text
{sha256_txt}  {folder}/sha256.txt
```

The store is `$AMON_DATA/{store_name(cfg)}/`. `load_decision` returns the decision only when the store's `sha256.txt` hashes to this pin and every file matches that list.

- decision.json SHA-256: `{decision_sha256}`

## 2. The decision

{chr(10).join(lines)}

## 3. The run

- Stage 09 ran `decide` once at commit `{commit}`, from a clean tree, after the step 09 rules amendment (commit `{rules_commit}`).
- The approved rehearsal is `rehearsal.json`, SHA-256 `{rehearsal['sha256']}`, rehearsing commit `{rehearsal['commit']}`.
- A second process wrote the same files, byte for byte, and all ten verify checks passed.
"""
