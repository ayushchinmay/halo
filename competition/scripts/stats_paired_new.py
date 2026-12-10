#!/usr/bin/env python3
"""Paired stats for the NEW suites (MBPP+ /378, Basic Security /100) from the
expanded-eval-rtx job outputs, merged with the old-suite stats."""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/research/workspace/halo-inkling2-mini/phase4")
from stats_paired import paired_suite  # noqa: E402

BASE = Path("/research/workspace/halo-inkling2-mini/phase4/regraded")


def load_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(l) for l in open(path) if l.strip()]


def _excl(r):
    return bool(r.get("excluded"))


def meta(row):
    return {"completion_tokens": row.get("completion_tokens"),
            "reasoning_tokens": row.get("reasoning_tokens"),
            "finish_reason": row.get("finish_reason")}


def suite_mbpp():
    s = {r["task_id"]: r for r in load_jsonl(BASE / "stock/mbpp_raw.jsonl")}
    v = {r["task_id"]: r for r in load_jsonl(BASE / "v2b/mbpp_raw.jsonl")}
    out = {}
    for metric, key in (("base", "base_passed"), ("plus", "plus_passed")):
        pairs = []
        for tid, rs in s.items():
            rv = v.get(tid)
            if rv is None:
                continue
            pairs.append((tid, rs.get(key, False), rv.get(key, False), meta(rs), meta(rv)))
        out["mbpp_%s" % metric] = paired_suite(
            "MBPP%s/378 (matched RTX, T=0, 1024 tok, ast-v1, evalplus)" % (" base" if metric == "base" else "+"),
            pairs, keys=("completion_tokens", "reasoning_tokens"))
    return out


def suite_security():
    out = {}
    for name in ("injection", "secure_coding"):
        s = {r["task_id"]: r for r in load_jsonl(BASE / "stock" / ("%s_raw.jsonl" % name)) if not _excl(r)}
        v = {r["task_id"]: r for r in load_jsonl(BASE / "v2b" / ("%s_raw.jsonl" % name)) if not _excl(r)}
        pairs = []
        for tid, rs in s.items():
            rv = v.get(tid)
            if rv is None:
                continue
            pairs.append((tid, rs.get("passed", False), rv.get("passed", False), meta(rs), meta(rv)))
        out["sec_%s" % name] = paired_suite(
            "BasicSecurity/%s (deterministic, zero LLM judge)" % ("injection 45-scored" if name == "injection" else "secure-coding 50"),
            pairs, keys=("completion_tokens", "reasoning_tokens"))
    s = {r["task_id"]: r for r in load_jsonl(BASE / "stock/injection_raw.jsonl") + load_jsonl(BASE / "stock/secure_coding_raw.jsonl") if not _excl(r)}
    v = {r["task_id"]: r for r in load_jsonl(BASE / "v2b/injection_raw.jsonl") + load_jsonl(BASE / "v2b/secure_coding_raw.jsonl") if not _excl(r)}
    pairs = []
    for tid, rs in s.items():
        rv = v.get(tid)
        if rv is None:
            continue
        pairs.append((tid, rs.get("passed", False), rv.get("passed", False), meta(rs), meta(rv)))
    out["sec_all"] = paired_suite("BasicSecurity/95-scored (total)", pairs,
                                  keys=("completion_tokens", "reasoning_tokens"))
    return out


def main():
    results = {"new_suites": {}}
    results["new_suites"].update(suite_mbpp())
    results["new_suites"].update(suite_security())
    out = Path("/research/workspace/halo-inkling2-mini/phase4/paired_stats_new_suites.json")
    out.write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
