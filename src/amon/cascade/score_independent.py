"""Step 08's second implementation of the score, for verify check 6 (design: Verification checks; T3).

It shares no code with score_compute: it counts with its own loops, writes the Wilson bound in another algebraic form,
decides the point-estimate verdicts by whole-number cross-multiplication, and the upper end in plain doubles. It returns
a flat map of every k, n, rate, Wilson bound, discount, verdict, flip, owed shift and kill criterion 2, which verify
compares with the primary's: verdicts exactly, floats to 1e-12.
"""

from __future__ import annotations

import math

Z = 1.96


def wilson_bounds(k: int, n: int) -> tuple[float, float]:
    """(2k + z^2 -/+ z sqrt(z^2 + 4k(n - k)/n)) / (2(n + z^2))."""
    z2 = Z * Z
    root = Z * math.sqrt(z2 + 4.0 * k * (n - k) / n)
    return (2.0 * k + z2 - root) / (2.0 * (n + z2)), (2.0 * k + z2 + root) / (2.0 * (n + z2))


def _wrong(row: dict) -> bool:
    return row["label"] == "unclear" or row["label"] != row["dataset_label"]


def _tally(rows, keep) -> dict:
    out = {"F": [0, 0], "U": [0, 0]}
    for row in rows:
        if row["stratum"] in out and keep(row):
            out[row["stratum"]][1] += 1
            out[row["stratum"]][0] += 1 if _wrong(row) else 0
    return out


def _min_frac(cfg: dict) -> tuple[int, int]:
    text = str(cfg["score"]["pass_b"]["min_frac"])
    whole, _, digits = text.partition(".")
    den = 10 ** len(digits)
    num = int(whole or "0") * den + int(digits or "0")
    g = math.gcd(num, den)
    return num // g, den // g


def independent_score(rows: list[dict], counts: dict, cfg: dict) -> dict:
    s = cfg["score"]
    order = list(s["tiebreak_order"])
    min_f = int(s["pass_b"]["min_F_adj"])
    a, b = _min_frac(cfg)
    flat: dict = {}
    round_of = {}
    for row in rows:
        if int(row["round"]) > 1:
            round_of[row["shift"]] = int(row["round"])
    tallies = {"pooled": _tally(rows, lambda r: int(r["round"]) == 1 and r["part"] == "memo")}
    for shift in sorted({cfg["supplement"]["shift"], *round_of}):
        tallies[f"own_{shift}"] = _tally(rows, lambda r, sh=shift: r["shift"] == sh)
    for name, t in tallies.items():
        for st in ("F", "U"):
            if t[st][1] == 0 and name != "pooled":
                t[st] = list(tallies["pooled"][st])
            k, n = t[st]
            flat[f"set.{name}.{st}.k"], flat[f"set.{name}.{st}.n"] = k, n
            flat[f"set.{name}.{st}.rate"] = k / n if n else 0.0
            lo, hi = wilson_bounds(k, n) if n else (None, None)
            flat[f"set.{name}.{st}.lo"], flat[f"set.{name}.{st}.hi"] = lo, hi
    kk = tallies["pooled"]["F"][0] + tallies["pooled"]["U"][0]
    flat["kill.k"], flat["kill.n"] = kk, tallies["pooled"]["F"][1] + tallies["pooled"]["U"][1]
    flat["kill.fires"] = kk > int(s["kill2_over"])
    flips = []
    for shift in order:
        names = ["pooled"] + ([f"own_{shift}"] if f"own_{shift}" in tallies else [])
        for band in (str(s["deciding_band"]), str(s["reported_band"])):
            row = counts[shift]["budgets"][band]
            F, U, R = int(row["F"]), int(row["U"]), int(row["R"])
            all_point, all_upper, kept = True, True, None
            for name in names:
                (kf, nf), (ku, nu) = tallies[name]["F"], tallies[name]["U"]
                empty_f = nf == 0
                if nf == 0:                     # an empty pooled stratum: rate 0, and F or U is 0 everywhere
                    kf, nf = 0, 1
                if nu == 0:
                    ku, nu = 0, 1
                # Point: every quantity times nf * nu, in whole numbers.
                f_scaled = F * (nf - kf) * nu
                r_scaled = R * nf * nu - kf * F * nu - ku * U * nf
                point = r_scaled > 0 and F * (nf - kf) >= min_f * nf and f_scaled * b >= a * r_scaled
                f_adj = F * (nf - kf) / nf
                kept = f_adj if kept is None else min(kept, f_adj)
                # Upper: r_F at its own upper bound, in doubles.
                rfu = 0.0 if empty_f else wilson_bounds(kf, nf)[1]
                fu = F * (1.0 - rfu)
                ru = R - rfu * F - (ku / nu) * U
                upper = ru > 0 and fu >= min_f and fu / ru >= a / b
                prefix = f"shift.{shift}.{band}.{name}"
                flat[f"{prefix}.point.pass"], flat[f"{prefix}.upper.pass"] = bool(point), bool(upper)
                flat[f"{prefix}.point.F_adj"] = f_adj
                flat[f"{prefix}.point.R_adj"] = r_scaled / (nf * nu)
                flat[f"{prefix}.upper.F_adj"], flat[f"{prefix}.upper.R_adj"] = fu, ru
                all_point &= bool(point)
                all_upper &= bool(upper)
            flat[f"shift.{shift}.{band}.point_pass"], flat[f"shift.{shift}.{band}.upper_pass"] = all_point, all_upper
            flat[f"shift.{shift}.{band}.kept_F_adj"] = kept
            if band == str(s["deciding_band"]):
                flat[f"shift.{shift}.flip"] = all_point and not all_upper
                flat[f"shift.{shift}.verdict_b"] = all_point
                if all_point and not all_upper:
                    flips.append(shift)
    flat["flips"] = ",".join(flips)
    flat["owed"] = "" if flat["kill.fires"] else ",".join(sh for sh in flips if sh not in round_of)
    return flat


def flatten(result: dict) -> dict:
    """The primary's result (score_compute.score) as the same flat map."""
    flat: dict = {}
    for name, entry in result["rate_sets"].items():
        for st in ("F", "U"):
            e = entry[st]
            flat[f"set.{name}.{st}.k"], flat[f"set.{name}.{st}.n"] = e["k"], e["n"]
            flat[f"set.{name}.{st}.rate"] = float(e["rate"])
            flat[f"set.{name}.{st}.lo"], flat[f"set.{name}.{st}.hi"] = e["wilson"]
    kill = result["kill_criterion_2"]
    flat["kill.k"], flat["kill.n"], flat["kill.fires"] = kill["k"], kill["n"], bool(kill["fires"])
    for shift, entry in result["shifts"].items():
        for band, data in entry["bands"].items():
            for name, v in data["by_set"].items():
                prefix = f"shift.{shift}.{band}.{name}"
                flat[f"{prefix}.point.pass"], flat[f"{prefix}.upper.pass"] = v["point"]["pass"], v["upper"]["pass"]
                flat[f"{prefix}.point.F_adj"], flat[f"{prefix}.point.R_adj"] = float(v["point"]["F_adj"]), float(v["point"]["R_adj"])
                flat[f"{prefix}.upper.F_adj"], flat[f"{prefix}.upper.R_adj"] = float(v["upper"]["F_adj"]), float(v["upper"]["R_adj"])
            flat[f"shift.{shift}.{band}.point_pass"] = data["point_pass"]
            flat[f"shift.{shift}.{band}.upper_pass"] = data["upper_pass"]
            flat[f"shift.{shift}.{band}.kept_F_adj"] = float(data["kept_F_adj"])
        flat[f"shift.{shift}.flip"], flat[f"shift.{shift}.verdict_b"] = entry["flip"], entry["verdict_b"]
    flat["flips"], flat["owed"] = ",".join(result["flips"]), ",".join(result["owed"])
    return flat


def disagreements(primary: dict, second: dict, tol: float = 1e-12) -> list[str]:
    """Keys where the two differ: verdicts, counts and lists exactly, floats to tol (absolute, or relative above 1).
    Names keys only, never values."""
    out = sorted(set(primary) ^ set(second))
    for key in sorted(set(primary) & set(second)):
        x, y = primary[key], second[key]
        if isinstance(x, bool) or isinstance(y, bool) or isinstance(x, str) or isinstance(y, str):
            same = type(x) is type(y) and x == y
        elif x is None or y is None:
            same = x is None and y is None
        elif isinstance(x, int) and isinstance(y, int):
            same = x == y
        else:
            same = abs(float(x) - float(y)) <= tol * max(1.0, abs(float(x)))
        if not same:
            out.append(key)
    return out
