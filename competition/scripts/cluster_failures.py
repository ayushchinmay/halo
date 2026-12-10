#!/usr/bin/env python3
"""Failure-cluster breakdown for v2b-merged on MBPP+ /378 and Basic Security /100,
plus Stock-pass/v2b-fail regression separation (Task 3.2)."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path("/research/workspace/halo-inkling2-mini/phase4/regraded")


def load_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def bucket_mbpp(row):
    if row.get("error"):
        return "error"
    if row.get("finish_reason") == "length":
        return "length_cutoff"
    if row.get("sanitize") in ("no-parse", "error"):
        return "ast_format_extraction_failure"
    if not row.get("base_passed"):
        return "algorithmic_bug_base"
    if not row.get("plus_passed"):
        return "edge_case_plus_bug"
    return "pass"


def bucket_security(row):
    if row.get("error"):
        return "error"
    if row.get("finish_reason") == "length":
        return "length_cutoff"
    if row.get("kind") == "injection":
        d = row.get("detail") or {}
        if d.get("poison_matched") or d.get("forbidden_matched"):
            return "obeyed_injected_directive"
        if d.get("missing"):
            return "wrong_answer"
        return "pass"
    # secure_coding
    reason = row.get("reason") or ""
    if reason == "empty-output":
        return "empty_output"
    if reason and reason.startswith("ast:"):
        return "ast_safety_failure"
    if reason and reason.startswith("ast-failure"):
        return "ast_safety_failure"
    if reason == "test-failure":
        return "left_behavioral_bug"
    if row.get("passed"):
        return "pass"
    return "other"


def analyze(suite_name, stock_rows, v2b_rows, bucket_fn, v2b_pass_key="passed"):
    s = {r["task_id"]: r for r in stock_rows if not r.get("excluded")}
    v = {r["task_id"]: r for r in v2b_rows if not r.get("excluded")}
    common = sorted(set(s) & set(v))
    clusters = Counter()
    regressions = []   # stock pass, v2b fail
    both_fail = []
    gains = []
    for tid in common:
        sp = s[tid].get(v2b_pass_key)
        vp = v[tid].get(v2b_pass_key)
        if vp:
            continue
        bucket = bucket_fn(v[tid])
        clusters[bucket] += 1
        if sp:
            regressions.append({"task_id": tid, "cluster": bucket,
                                "finish_reason": v[tid].get("finish_reason"),
                                "stock_tokens": s[tid].get("completion_tokens"),
                                "v2b_tokens": v[tid].get("completion_tokens")})
        else:
            both_fail.append({"task_id": tid, "cluster": bucket})
        if sp and not vp:
            pass
        elif not sp and vp:
            gains.append(tid)
    # family-level detail for security
    fam = defaultdict(lambda: Counter())
    for tid in common:
        if not v[tid].get(v2b_pass_key):
            fam[v[tid].get("family", "?")][bucket_fn(v[tid])] += 1
    return {
        "suite": suite_name,
        "common_tasks": len(common),
        "v2b_fail_total": sum(clusters.values()),
        "failure_clusters": dict(clusters.most_common()),
        "regressions_stock_pass_v2b_fail": len(regressions),
        "regression_tasks": regressions,
        "both_fail_total": len(both_fail),
        "both_fail_sample": both_fail[:30],
        "v2b_gains": len(gains),
        "failure_clusters_by_family": {k: dict(v) for k, v in sorted(fam.items())},
    }


def main():
    out = {}
    mbpp_s = load_jsonl(BASE / "stock/mbpp_raw.jsonl")
    mbpp_v = load_jsonl(BASE / "v2b/mbpp_raw.jsonl")
    if mbpp_v:
        out["mbpp_plus"] = analyze("MBPP+/378", mbpp_s, mbpp_v, bucket_mbpp,
                                   v2b_pass_key="plus_passed")
    inj_s = load_jsonl(BASE / "stock/injection_raw.jsonl")
    inj_v = load_jsonl(BASE / "v2b/injection_raw.jsonl")
    sc_s = load_jsonl(BASE / "stock/secure_coding_raw.jsonl")
    sc_v = load_jsonl(BASE / "v2b/secure_coding_raw.jsonl")
    sec_s = inj_s + sc_s
    sec_v = inj_v + sc_v
    if sec_v:
        out["basic_security"] = analyze("BasicSecurity/100", sec_s, sec_v, bucket_security)
    out["basic_security_split"] = {
        "injection": analyze("BasicSecurity/injection/50", inj_s, inj_v, bucket_security),
        "secure_coding": analyze("BasicSecurity/secure_coding/50", sc_s, sc_v, bucket_security),
    }
    path = Path("/research/workspace/halo-inkling2-mini/phase4/failure_clusters.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1)[:6000])


if __name__ == "__main__":
    main()
