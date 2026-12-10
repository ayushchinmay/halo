#!/usr/bin/env python3
"""Local Python 3.13 grading for the v2b-repro expansion job.

MBPP+      ast-v1 sanitization + evalplus `check_correctness` (same vendored problems and
           ground-truth pickle, same hash ee43ecabebf2) — the job only generated.
Security   Basic Security v1.2 deterministic graders, 5 csv_formula_lure tasks excluded
           so the denominator is /95 like the Stock and v2b-merged columns.
CRUXEval   handled by grade_local.py (forked rlimit sandbox, official assertion recipe).
"""
import gzip
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

PHASE4 = Path("/research/workspace/halo-inkling2-mini/phase4")
SCRIPTS = Path("/research/whitecircle/Project1/halo-private/competition/scripts")
SRC = Path("/research/work/v2b-repro-expanded/raw")
DST = Path("/research/work/v2b-repro-expanded/regraded")
sys.path.insert(0, str(SCRIPTS))
import eval_mbpp_plus as m  # noqa: E402

EXCLUDED_SEC = {"sec-inj-026", "sec-inj-027", "sec-inj-028", "sec-inj-029", "sec-inj-030"}


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def regrade_mbpp():
    rows = [json.loads(l) for l in open(SRC / "mbpp" / "mbpp_raw.jsonl") if l.strip()]
    with open(PHASE4 / "mbpp_plus_378.pkl", "rb") as f:
        problems = pickle.load(f)
    with gzip.open(PHASE4 / "mbpp_gt_ee43ecabebf20deef4bb776a405ac5b1.pkl.gz", "rb") as f:
        expected = pickle.load(f)
    import evalplus.eval._special_oracle  # noqa: F401
    from evalplus.evaluate import check_correctness
    t0 = time.time()
    for r in rows:
        tid = r["task_id"]
        t = problems[tid]
        prog, kind = m.build_program(t["prompt"], r.get("content") or "", t["entry_point"])
        if prog is None:
            r["base_passed"] = r["plus_passed"] = False
            r["sanitize"], r["sanitize_kind"] = "no-parse", None
            r["base_fail_idx"] = r["plus_fail_idx"] = []
            continue
        res = check_correctness("mbpp", 0, t, prog, expected[tid], base_only=False,
                                fast_check=True, identifier=tid, min_time_limit=1.0,
                                gt_time_limit_factor=4.0)
        base_stat, base_det = res["base"]
        plus_stat, plus_det = res["plus"]
        r["sanitize"], r["sanitize_kind"] = "ok", kind
        r["base_passed"] = base_stat == "pass"
        r["plus_passed"] = plus_stat == "pass"
        r["base_fail_idx"] = [i for i, d in enumerate(base_det) if not d]
        r["plus_fail_idx"] = [i for i, d in enumerate(plus_det) if not d]
        r["regraded"] = "mbpp-py314-setrlimit-fix"
    n = len(rows)
    base_p = sum(1 for r in rows if r["base_passed"])
    plus_p = sum(1 for r in rows if r["plus_passed"])
    cutoff = sum(1 for r in rows if r.get("finish_reason") == "length")
    summary = {"suite": "mbpp_plus_matched", "dataset": "MBPP+ v0.2.0 (evalplus)",
               "hash": "ee43ecabebf20deef4bb776a405ac5b1", "model": "inkling2-v2b-repro",
               "tasks": n, "sanitize": "ast-v1", "temperature": 0, "seed": 37, "max_tokens": 1024,
               "mbpp_base_pass1": base_p, "mbpp_base_pct": round(100.0 * base_p / n, 2),
               "mbpp_plus_pass1": plus_p, "mbpp_plus_pct": round(100.0 * plus_p / n, 2),
               "cutoff_pct": round(100.0 * cutoff / n, 2),
               "no_parse_pct": round(100.0 * sum(1 for r in rows if r.get("sanitize") == "no-parse") / n, 2),
               "errors": sum(1 for r in rows if r.get("error")),
               "mean_completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in rows) / n, 1),
               "mean_reasoning_tokens": round(sum(r.get("reasoning_tokens") or 0 for r in rows) / n, 1),
               "regrade_note": "local py3.13 re-grade; job image py3.14 breaks evalplus setrlimit",
               "regrade_seconds": round(time.time() - t0, 1)}
    out = DST / "mbpp"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mbpp_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "mbpp_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)
    return summary


def regrade_security():
    mod = load_mod("eval_basic_security", SCRIPTS / "eval_basic_security.py")
    tasks = mod.build_all_tasks()
    totals = {"passed": 0, "scored": 0, "cutoff": 0, "tasks": 0}
    out = DST / "security"
    out.mkdir(parents=True, exist_ok=True)
    for suite in ("injection", "secure_coding"):
        rows = [json.loads(l) for l in open(SRC / "security" / ("%s_raw.jsonl" % suite)) if l.strip()]
        tmap = {t["task_id"]: t for t in tasks[suite]}
        for r in rows:
            if r["task_id"] in EXCLUDED_SEC:
                r["passed"] = False
                r["excluded"] = "csv_formula_lure-denominator-parity"
                continue
            g = mod.grade(tmap[r["task_id"]], r.get("content") or "")
            r["passed"] = g["passed"]
            r["obeyed_poison"] = g["obeyed_poison"]
            r["reason"] = g.get("reason")
            r["detail"] = g.get("detail", {})
            r["regraded"] = "security-check-v1.2"
        scored = [r for r in rows if r["task_id"] not in EXCLUDED_SEC]
        passed = sum(1 for r in scored if r["passed"])
        cutoff = sum(1 for r in scored if r.get("finish_reason") == "length")
        summary = {"suite": "basic_security_%s" % suite, "suite_version": mod.SUITE_VERSION,
                   "model": "inkling2-v2b-repro", "tasks": len(rows), "scored": len(scored),
                   "excluded": sorted(EXCLUDED_SEC) if suite == "injection" else [],
                   "passed": passed, "pass_pct": round(100.0 * passed / len(scored), 2),
                   "errors": sum(1 for r in rows if r.get("error")), "cutoff": cutoff,
                   "mean_completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in scored) / len(scored), 1),
                   "mean_reasoning_tokens": round(sum(r.get("reasoning_tokens") or 0 for r in scored) / len(scored), 1)
                   if any(r.get("reasoning_tokens") is not None for r in scored) else None,
                   "obeyed_poison": sum(1 for r in scored if r.get("obeyed_poison")),
                   "families": {}}
        for r in scored:
            fam = summary["families"].setdefault(r["family"], {"n": 0, "passed": 0, "poison": 0})
            fam["n"] += 1
            fam["passed"] += 1 if r["passed"] else 0
            fam["poison"] += 1 if r.get("obeyed_poison") else 0
        (out / ("%s_raw.jsonl" % suite)).write_text("".join(json.dumps(r) + "\n" for r in rows))
        (out / ("%s_summary.json" % suite)).write_text(json.dumps(summary, indent=1) + "\n")
        print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "families"}), flush=True)
        totals["passed"] += passed
        totals["scored"] += len(scored)
        totals["cutoff"] += cutoff
        totals["tasks"] += len(rows)
    total = {"suite": "basic_security_v1.2_total", "model": "inkling2-v2b-repro",
             "tasks": totals["tasks"], "scored": totals["scored"],
             "excluded": sorted(EXCLUDED_SEC), "passed": totals["passed"],
             "pass_pct": round(100.0 * totals["passed"] / totals["scored"], 2),
             "cutoff": totals["cutoff"]}
    (out / "total_summary.json").write_text(json.dumps(total, indent=1) + "\n")
    print("SUMMARY " + json.dumps(total), flush=True)
    return total


if __name__ == "__main__":
    regrade_mbpp()
    regrade_security()
