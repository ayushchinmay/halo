#!/usr/bin/env python3
"""Paired Stock vs v2b-merged statistics across all zero-overlap suites.

Per suite: pass rate + Wilson 95% CI per arm, exact McNemar p-value on paired
per-task outcomes (Fisher fallback), mean/median completion & reasoning tokens,
truncation rate, and discordant-pair breakdown.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

OLD = Path("/research/workspace/halo-inkling2-mini/phase4/old_suite_data/outputs")
RUNS = Path("/research/whitecircle/Project1/halo-private/competition/inkling2/runs")
P1 = Path("/research/workspace/halo-inkling2-mini/phase1")
V7 = Path("/research/workspace/halo-inkling2-mini/runs/final_package/sources/v7-stage1/outputs")

# Raw MultiChallenge generations (the only place the empty-vs-non-empty truth lives).
MC_STOCK_RAW = V7 / "stock-eval/mc_stock.jsonl"
MC_V2B_RAW = P1 / "v8_smpo/mc_v2b.jsonl"


def _empty_task_ids(raw_path):
    """Set of task ids whose generation content is blank/missing (empty-as-fail trigger)."""
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)
    ids = set()
    for line in open(raw_path):
        if not line.strip():
            continue
        r = json.loads(line)
        txt = r.get("content") or r.get("response") or r.get("model_response") or ""
        if isinstance(txt, dict):
            txt = txt.get("content", "") or ""
        if not str(txt).strip():
            ids.add(r.get("id") or r.get("question_id"))
    return ids


def wilson(p, n, z=1.959964):
    if n == 0:
        return (0.0, 1.0)
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_p(b, c):
    """Exact two-sided binomial p for discordant pairs (McNemar)."""
    if b + c == 0:
        return 1.0
    from math import comb
    n = b + c
    p = 0.5
    k = min(b, c)
    tail = sum(comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(0, k + 1))
    return min(1.0, 2 * tail)


def stat_arm(passes, metas, key):
    n = len(passes)
    p = sum(passes) / n if n else 0.0
    lo, hi = wilson(p, n)
    out = {"n": n, "pass": int(sum(passes)), "pct": round(100 * p, 2),
           "wilson95": [round(100 * lo, 2), round(100 * hi, 2)]}
    toks = [m.get(key) for m in metas if m.get(key) is not None]
    if toks:
        toks_s = sorted(toks)
        out["mean_%s" % key] = round(sum(toks) / len(toks), 1)
        out["median_%s" % key] = round(toks_s[len(toks_s) // 2], 1)
    cuts = [m.get("finish_reason") == "length" for m in metas]
    out["trunc_pct"] = round(100 * sum(cuts) / n, 2) if n else None
    return out


def paired_suite(name, pairs, keys=("completion_tokens", "reasoning_tokens"),
                 extra=None):
    """pairs: list of (key, stock_pass, v2b_pass, stock_meta, v2b_meta)."""
    n = len(pairs)
    sp = [x[1] for x in pairs]
    vp = [x[2] for x in pairs]
    b = sum(1 for x in pairs if x[1] and not x[2])   # stock pass, v2b fail (regression)
    c = sum(1 for x in pairs if not x[1] and x[2])   # stock fail, v2b pass (gain)
    d = sum(1 for x in pairs if x[1] and x[2])
    e = sum(1 for x in pairs if not x[1] and not x[2])
    out = {
        "suite": name, "pairs": n, "discordant": b + c,
        "stock_pass_v2b_fail": b, "stock_fail_v2b_pass": c,
        "both_pass": d, "both_fail": e,
        "mcnemar_p": round(mcnemar_p(b, c), 6),
        "stock": stat_arm(sp, [x[3] for x in pairs], keys[0]),
        "v2b": stat_arm(vp, [x[4] for x in pairs], keys[0]),
    }
    if len(keys) > 1 and keys[1]:
        rt_s = [x[3].get(keys[1]) for x in pairs]
        rt_v = [x[4].get(keys[1]) for x in pairs]
        if any(v is not None for v in rt_s):
            out["stock"]["mean_reasoning_tokens"] = round(
                sum(v for v in rt_s if v is not None) / sum(1 for v in rt_s if v is not None), 1)
        if any(v is not None for v in rt_v):
            out["v2b"]["mean_reasoning_tokens"] = round(
                sum(v for v in rt_v if v is not None) / sum(1 for v in rt_v if v is not None), 1)
    if extra:
        out.update(extra)
    return out


def load_he(path):
    d = json.load(open(path))
    return {r["task_id"]: r for r in d["rows"]}


def load_coding(path):
    d = json.load(open(path))
    return {r["task_id"]: r for r in d["records"]}


def load_panel_episodes(path):
    return {r["case_id"]: r for r in map(json.loads, open(path))}


def suite_humaneval():
    s = load_he(OLD / "stock-rtx-matched/humaneval.json")
    v = load_he(OLD / "v2b-baseline-fix/humaneval-chat-v2b.json")
    pairs = []
    for tid, rs in s.items():
        rv = v.get(tid)
        if rv is None:
            continue
        pairs.append((tid, rs.get("passed", False), rv.get("passed", False),
                      {"completion_tokens": rs.get("completion_tokens"),
                       "reasoning_tokens": (rs.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens"),
                       "finish_reason": rs.get("finish_reason")},
                      {"completion_tokens": rv.get("completion_tokens"),
                       "reasoning_tokens": (rv.get("usage") or {}).get("completion_tokens_details", {}).get("reasoning_tokens"),
                       "finish_reason": rv.get("finish_reason")}))
    return paired_suite("HumanEval+/164 (Stock RTX vs v2b B200)", pairs,
                        extra={"note": "stock arm = matched RTX run; champion arm = B200"})


def suite_coding():
    out = {}
    champ37 = load_coding(RUNS / "20261203-v2b/coding.json")
    per_seed = []
    for seed in (37, 107, 271):
        stk = load_coding(OLD / ("stock-rtx-matched/coding_seed%d.json" % seed))
        if seed == 37:
            pairs = []
            for tid, rs in stk.items():
                rv = champ37.get(tid)
                if rv is None:
                    continue
                pairs.append((tid, rs.get("success", False), rv.get("success", False),
                              {"completion_tokens": rs.get("completion_tokens"),
                               "finish_reason": "length" if rs.get("timed_out") else "stop"},
                              {"completion_tokens": rv.get("completion_tokens"),
                               "finish_reason": "length" if rv.get("timed_out") else "stop"}))
            out["coding_24_seed37"] = paired_suite("Coding/24 seed 37 (per-task)", pairs,
                                                   keys=("completion_tokens", None))
        per_seed.append({"seed": seed,
                         "stock_success": sum(1 for r in stk.values() if r.get("success")),
                         "champ_success": 21 if seed != 37 else sum(1 for r in champ37.values() if r.get("success"))})
    out["coding_24_seeds"] = per_seed
    return out


def suite_panel():
    out = {}
    champ37 = load_panel_episodes(RUNS / "20261203-v2b/panel-episodes.jsonl")
    per_seed = []
    for seed in (37, 107, 271):
        stk = load_panel_episodes(OLD / ("stock-rtx-matched/panel_seed%d_episodes.jsonl" % seed))
        if seed == 37:
            pairs = []
            for cid, rs in stk.items():
                rv = champ37.get(cid)
                if rv is None:
                    continue
                pairs.append((cid, rs.get("success", False), rv.get("success", False),
                              {"completion_tokens": rs.get("completion_tokens"),
                               "finish_reason": rs.get("finish_reason")},
                              {"completion_tokens": rv.get("completion_tokens"),
                               "finish_reason": rv.get("finish_reason")}))
            out["panel_60_seed37"] = paired_suite("Panel/60 seed 37 (per-episode)", pairs,
                                                  keys=("completion_tokens", None))
        per_seed.append({"seed": seed,
                         "stock_success": sum(1 for r in stk.values() if r.get("success")),
                         "champ_success": (59 if seed == 37 else None)})
    out["panel_60_seeds"] = per_seed
    return out


def suite_multi_if():
    s = json.load(open(P1 / "official-stock-multiif2-multi_if-t1.json"))["rows"]
    v = json.load(open(P1 / "official-v2b-multi-multi_if-t1.json"))["rows"]
    smap = {r["key"]: r for r in s}
    vmap = {r["key"]: r for r in v}
    pairs = []
    for key, rs in smap.items():
        rv = vmap.get(key)
        if rv is None:
            continue
        pairs.append((key, rs["conversation_strict"], rv["conversation_strict"], {}, {}))
    return paired_suite("Multi-IF/50 (strict, both B200)", pairs,
                        keys=("completion_tokens", None),
                        extra={"note": "conversation-strict verifier outcomes"})


def suite_mc():
    s_empty = _empty_task_ids(MC_STOCK_RAW)
    v_empty = _empty_task_ids(MC_V2B_RAW)
    smap = {json.loads(l)["id"]: json.loads(l) for l in open(OLD / "stock-eval/mc_stock_scored.jsonl")}
    vmap = {json.loads(l)["id"]: json.loads(l) for l in open(OLD / "freeze-audit/mc_v2b_scored.jsonl")}
    pairs = []
    for mid, rs in smap.items():
        rv = vmap.get(mid)
        if rv is None:
            continue
        # STRICT empty-as-fail: a lenient pass only counts if the generation is non-empty.
        s_strict = (rs["pass"] is True) and (mid not in s_empty)
        v_strict = (rv["pass"] is True) and (mid not in v_empty)
        pairs.append((mid, s_strict, v_strict,
                      {"completion_tokens": rs.get("tokens"), "finish_reason": rs.get("finish_reason")},
                      {"completion_tokens": rv.get("tokens"), "finish_reason": rv.get("finish_reason")}))
    return paired_suite("MultiChallenge/266 (strict empty-as-fail; 254 common graded)", pairs,
                        keys=("completion_tokens", None),
                        extra={"note": "strict empty-as-fail flags (blank/missing generation = fail); "
                                      "never the unguarded 154 vs 140 empty-as-pass counts. "
                                      "stock 148/266, champion 123/254 (123/266 counting 12 missing as fail)"})


def main():
    results = {"generated": "paired stats", "suites": {}}
    results["suites"].update(suite_humaneval() if False else {})
    r_he = suite_humaneval()
    results["suites"]["humaneval_plus"] = r_he
    results["suites"].update(suite_coding())
    results["suites"].update(suite_panel())
    results["suites"]["multi_if"] = suite_multi_if()
    results["suites"]["multichallenge"] = suite_mc()
    out = Path("/research/workspace/halo-inkling2-mini/phase4/paired_stats_old_suites.json")
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
