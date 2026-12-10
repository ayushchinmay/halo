#!/usr/bin/env python3
"""Paired Stock vs v2b statistics for the expanded deterministic-coding suites.

Reads the graded per-task JSON from grade_local.py for both arms and prints:
pass rate + Wilson 95% CI per arm, exact McNemar p on paired outcomes, the
S-pass/V-fail vs S-fail/V-pass discordant split, mean/median completion and
reasoning tokens, and the `length` truncation rate.

BigCodeBench-Hard is reported on three denominators:
  all 148       every task, env-skipped ones counted as not passed
  scored        tasks whose declared libs exist in the grading env
  gold-passing  tasks where the official canonical solution passes its own
                test suite in this env (benchmark/env-broken tasks removed)
"""
import json
import math
import sys
from math import comb

SUITES = [
    ("cruxeval_o", "CRUXEval-O", 800),
    ("cruxeval_i", "CRUXEval-I", 800),
    ("bcb_hard", "BigCodeBench-Hard Instruct", 148),
]


def wilson(p, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_p(b, c):
    if b + c == 0:
        return 1.0
    n = b + c
    k = min(b, c)
    tail = sum(comb(n, i) * (0.5 ** n) for i in range(0, k + 1))
    return min(1.0, 2 * tail)


def load_graded(path):
    d = json.load(open(path))
    return {r["task_id"]: r for r in d["rows"]}, d


def arm_stats(ids, rows):
    flags = [bool(rows[t]["passed"]) for t in ids]
    n = len(ids)
    k = sum(1 for f in flags if f)
    p = k / n if n else 0.0
    lo, hi = wilson(p, n)
    ct = [rows[t].get("completion_tokens") or 0 for t in ids]
    rt = [rows[t].get("reasoning_tokens") for t in ids if rows[t].get("reasoning_tokens") is not None]
    cuts = sum(1 for t in ids if rows[t].get("finish_reason") == "length")
    parse_fail = sum(1 for t in ids if rows[t].get("reason") in ("no-answer", "no-code"))
    srt = sorted(ct)
    return {"n": n, "pass": k, "pct": round(100 * p, 2),
            "wilson95": [round(100 * lo, 2), round(100 * hi, 2)],
            "mean_completion_tokens": round(sum(ct) / n, 1) if n else None,
            "median_completion_tokens": srt[n // 2] if n else None,
            "mean_reasoning_tokens": round(sum(rt) / len(rt), 1) if rt else None,
            "parse_fail": parse_fail,
            "trunc_pct": round(100 * cuts / n, 2) if n else None}


def main(graded_dir, gold_bcb=None, out=None):
    report = {"suites": {}}
    for suite, label, total in SUITES:
        sp, sd = load_graded("%s/stock_%s.json" % (graded_dir, suite))
        vp, vd = load_graded("%s/v2b_%s.json" % (graded_dir, suite))
        ids = sorted(set(sp) & set(vp))
        env_skip = set()
        if suite == "bcb_hard":
            env_skip = {e["task_id"] for e in sd.get("env_skips", [])}
        gold_broken = set()
        if gold_bcb and suite == "bcb_hard":
            g = json.load(open(gold_bcb))
            gold_broken = {r["task_id"] for r in g["rows"] if r.get("passed") is False}

        def subset(pool):
            return [t for t in ids if t not in env_skip and t not in gold_broken] if pool == "strict" else ids

        for name, pool in (("scored", "scored"), ("gold-passing", "strict")):
            if suite != "bcb_hard" and pool == "strict":
                continue
            keep = subset(pool)
            s_pass_v_fail = sum(1 for t in keep if sp[t]["passed"] and not vp[t]["passed"])
            s_fail_v_pass = sum(1 for t in keep if vp[t]["passed"] and not sp[t]["passed"])
            key = "all-%d" % total if pool == "scored" else pool
            report["suites"].setdefault(label, {})[key] = {
                "stock": arm_stats(keep, sp),
                "v2b": arm_stats(keep, vp),
                "mcnemar": {"s_pass_v_fail": s_pass_v_fail, "s_fail_v_pass": s_fail_v_pass,
                            "p_exact_two_sided": mcnemar_p(s_pass_v_fail, s_fail_v_pass)},
                "excluded_env_skip": len(env_skip) if pool == "scored" else 0,
                "excluded_gold_broken": len(gold_broken) if pool == "strict" else 0,
            }

    print(json.dumps(report, indent=1))
    if out:
        open(out, "w").write(json.dumps(report, indent=1) + "\n")

    print()
    hdr = "| Suite | n | Stock | 95% CI | v2b | 95% CI | S-pass/V-fail | S-fail/V-pass | McNemar p | trunc S/V |"
    print(hdr)
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, blocks in report["suites"].items():
        for key, b in blocks.items():
            s, v, m = b["stock"], b["v2b"], b["mcnemar"]
            print("| %s (%s) | %d | %d/%d (%.1f%%) | %.1f–%.1f | %d/%d (%.1f%%) | %.1f–%.1f | %d | %d | %.3g | %.1f%% / %.1f%% |"
                  % (label, key, s["n"], s["pass"], s["n"], s["pct"], s["wilson95"][0], s["wilson95"][1],
                     v["pass"], v["n"], v["pct"], v["wilson95"][0], v["wilson95"][1],
                     m["s_pass_v_fail"], m["s_fail_v_pass"], m["p_exact_two_sided"],
                     s["trunc_pct"] or 0, v["trunc_pct"] or 0))


if __name__ == "__main__":
    graded = sys.argv[1] if len(sys.argv) > 1 else "/research/work/expanded-coding-v2/graded"
    gold = sys.argv[2] if len(sys.argv) > 2 else None
    out = sys.argv[3] if len(sys.argv) > 3 else None
    main(graded, gold, out)
