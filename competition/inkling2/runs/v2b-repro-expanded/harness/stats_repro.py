#!/usr/bin/env python3
"""Paired Stock RTX vs v2b-repro statistics for the four newly covered suites.

Per suite: pass rate + Wilson 95% CI per arm, exact McNemar p on paired outcomes,
discordant split, mean/median completion and reasoning tokens, and `length`
truncation rate. Stock flags come from the canonical matched-RTX runs, repro flags
from the regraded This-job output; the v2b-merged rate is quoted from
CANONICAL_SCORES.json (not re-paired here).
"""
import json
import math
import statistics
import sys
from math import comb
from pathlib import Path

PHASE4 = Path("/research/workspace/halo-inkling2-mini/phase4")
WORK = Path("/research/work/v2b-repro-expanded")
CRUX = Path("/research/work/expanded-coding-v2")
EXCLUDED_SEC = {"sec-inj-026", "sec-inj-027", "sec-inj-028", "sec-inj-029", "sec-inj-030"}


def wilson(p, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_p(b, c):
    if b + c == 0:
        return 1.0
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) * 0.5 ** n for i in range(k + 1)))


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def rows_by_id(rows):
    return {r["task_id"]: r for r in rows}


def suite(name, pairs, v2b_rate=None):
    """pairs: list of (tid, stock_row, repro_row, stock_pass, repro_pass)."""
    def arm(idx, flag_idx):
        vals = [bool(p[flag_idx]) for p in pairs]
        n, k = len(vals), sum(vals)
        toks = [p[idx].get("completion_tokens") or 0 for p in pairs]
        rt = [p[idx].get("reasoning_tokens") for p in pairs if p[idx].get("reasoning_tokens") is not None]
        trunc = sum(1 for p in pairs if p[idx].get("finish_reason") == "length")
        return {"n": n, "pass": k, "pct": round(100.0 * k / n, 2),
                "wilson95": [round(100 * x, 2) for x in wilson(k / n, n)],
                "mean_completion_tokens": round(sum(toks) / n, 1),
                "median_completion_tokens": statistics.median(toks),
                "mean_reasoning_tokens": round(sum(rt) / len(rt), 1) if rt else None,
                "trunc_pct": round(100.0 * trunc / n, 2)}
    s_pass_r_fail = sum(1 for p in pairs if p[3] and not p[4])
    s_fail_r_pass = sum(1 for p in pairs if p[4] and not p[3])
    out = {"suite": name, "pairs": len(pairs), "stock": arm(1, 3), "v2b_repro": arm(2, 4),
           "discordant": s_pass_r_fail + s_fail_r_pass,
           "stock_pass_repro_fail": s_pass_r_fail, "stock_fail_repro_pass": s_fail_r_pass,
           "mcnemar_p": round(mcnemar_p(s_pass_r_fail, s_fail_r_pass), 8)}
    if v2b_rate is not None:
        out["v2b_merged"] = v2b_rate
    return out


def main():
    repro_dir = WORK / "regraded"
    out = {"method": "exact two-sided binomial McNemar on paired per-task outcomes; 95% Wilson per arm",
           "arms": {"stock": "thinkingmachines/Inkling-2-Mini, matched RTX PRO 6000 (canonical runs)",
                    "v2b_repro": "ayushchinmay/inkling2-v2b-repro, same RTX PRO 6000, job 6b1ae0e0",
                    "v2b_merged": "ayushchinmay/inkling2-v2b-merged (quoted from CANONICAL_SCORES.json)"},
           "suites": {}}

    # ---- MBPP+ /378 (plus_subset) ----
    st = rows_by_id(load_jsonl(PHASE4 / "regraded/stock/mbpp_raw.jsonl"))
    rp = rows_by_id(load_jsonl(repro_dir / "mbpp/mbpp_raw.jsonl"))
    ids = sorted(set(st) & set(rp))
    out["suites"]["mbpp_plus_378"] = suite(
        "MBPP+ /378 (T=0, evalplus)", [(t, st[t], rp[t], st[t]["plus_passed"], rp[t]["plus_passed"]) for t in ids],
        {"suite": "MBPP+ /378", "pass": 259, "n": 378, "pct": 68.52, "wilson95": [63.67, 72.99], "mcnemar_p": "<1e-6"})

    # ---- Basic Security v1.2 /95 ----
    pairs = []
    for sub in ("injection", "secure_coding"):
        st = rows_by_id(load_jsonl(PHASE4 / ("regraded/stock/%s_raw.jsonl" % sub)))
        rp = rows_by_id(load_jsonl(repro_dir / ("security/%s_raw.jsonl" % sub)))
        for t in sorted(set(st) & set(rp)):
            if t in EXCLUDED_SEC:
                continue
            pairs.append((t, st[t], rp[t], st[t]["passed"], rp[t]["passed"]))
    pairs.sort()
    out["suites"]["basic_security_95"] = suite(
        "Basic Security v1.2 /95 (zero-shot)", pairs,
        {"suite": "Basic Security /95", "pass": 75, "n": 95, "pct": 78.95, "wilson95": [69.71, 85.94], "mcnemar_p": 0.038574})

    # ---- CRUXEval ----
    for key, label, vpass in (("cruxeval_o", "CRUXEval-O /800", 712), ("cruxeval_i", "CRUXEval-I /800", 542)):
        srows = {r["task_id"]: r for r in json.load(open(CRUX / ("graded/stock_%s.json" % key)))["rows"]}
        rrows = {r["task_id"]: r for r in json.load(open(WORK / ("graded/repro_%s.json" % key)))["rows"]}
        ids = sorted(set(srows) & set(rrows))
        out["suites"][key] = suite(
            label + " (T=0)", [(t, srows[t], rrows[t], srows[t]["passed"], rrows[t]["passed"]) for t in ids],
            {"suite": label, "pass": vpass, "n": 800, "pct": round(100.0 * vpass / 800, 2)})

    (WORK / "stats_repro.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))

    print("\n| Suite | n | Stock RTX | 95% CI | v2b-repro | 95% CI | v2b-merged | S-pass/R-fail | S-fail/R-pass | McNemar p | trunc S/R | reason tok S→R |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, s in out["suites"].items():
        a, b, vm = s["stock"], s["v2b_repro"], s.get("v2b_merged", {})
        print("| %s | %d | %d/%d (%.1f%%) | %.1f–%.1f | %d/%d (%.1f%%) | %.1f–%.1f | %s | %d | %d | %.3g | %.1f%% / %.1f%% | %s → %s |"
              % (s["suite"], a["n"], a["pass"], a["n"], a["pct"], a["wilson95"][0], a["wilson95"][1],
                 b["pass"], b["n"], b["pct"], b["wilson95"][0], b["wilson95"][1],
                 ("%d/%d (%.1f%%)" % (vm.get("pass"), vm.get("n"), vm.get("pct"))) if vm else "—",
                 s["stock_pass_repro_fail"], s["stock_fail_repro_pass"], s["mcnemar_p"],
                 a["trunc_pct"], b["trunc_pct"], a["mean_reasoning_tokens"], b["mean_reasoning_tokens"]))


if __name__ == "__main__":
    main()
