#!/usr/bin/env python3
"""MBPP+ (378 tasks) evaluation with the exact ast-v1 + EvalPlus grading path
used on HumanEval+.

Generation: chat completions, T=0, seed 37, max_tokens=1024, ast-v1 sanitization
(identical logic to baseline_humaneval.py). Grading: evalplus
`check_correctness` (the same untrusted-sandbox path `evalplus.evaluate`
uses) against the vendored MBPP+ dataset and its ground-truth expected
outputs (hash ee43ecabebf20deef4bb776a405ac5b1, evalplus release v0.2.0).

Logs per-task completion_tokens, reasoning_tokens, finish_reason, base/plus
pass status and failed-test indices.

CLI:
  --endpoint URL --model M   vLLM OpenAI-compatible server
  --problems PKL             vendored problems pickle (mbpp_plus_378.pkl)
  --gt PKL                   vendored ground-truth pickle
  --out DIR                  output dir (mbpp_raw.jsonl + mbpp_summary.json)
  --workers N                concurrent generation workers (default 24)
  --max-tokens N             default 1024
  --seed N                   default 37
"""
import argparse
import ast
import json
import os
import pickle
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

SANITIZE_VERSION = "ast-v1"


def post(url, payload, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ---------------- ast-v1 sanitization (verbatim from baseline_humaneval.py) --
def strip_fences(s):
    s = (s or "").replace("\r\n", "\n")
    s = re.sub(r"^\s*```[a-zA-Z]*\n", "", s)
    s = re.sub(r"\n```\s*$", "\n", s)
    return s


def cut_top_level(code, entry):
    lines = code.split("\n")
    out = []
    seen_indent = False
    for ln in lines:
        if ln[:1] in (" ", "\t") and ln.strip():
            seen_indent = True
        if seen_indent and ln[:1] not in (" ", "\t") and ln.strip():
            if re.match(r"^(def |class |if __name__|@|import |from )", ln) and not ln.startswith(f"def {entry}"):
                break
        out.append(ln)
    return "\n".join(out)


def extract_function(src, entry):
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry:
            return ast.get_source_segment(src, node)
    return None


def sanitized_body(completion, prompt, entry):
    comp = strip_fences(completion)
    for cand in (comp, comp[comp.find(f"def {entry}"):] if f"def {entry}" in comp else comp):
        try:
            fn = extract_function(cand, entry)
        except SyntaxError:
            fn = None
        if fn:
            return "FULL:" + fn
    cut = cut_top_level(comp, entry)
    if cut.count('"""') % 2 == 1:
        cut = cut + '\n    """\n'
    if cut.count("'''") % 2 == 1:
        cut = cut + "\n    '''\n"
    try:
        ast.parse(prompt + cut + "\n")
        return "BODY:" + cut
    except SyntaxError:
        pass
    lines = comp.split("\n")
    for k in range(len(lines), 0, -1):
        cand = "\n".join(lines[:k])
        if cand.count('"""') % 2 == 1:
            cand += '\n    """'
        try:
            ast.parse(prompt + cand + "\n")
            return "BODY:" + cand
        except SyntaxError:
            continue
    return None


def build_program(prompt, completion, entry):
    s = sanitized_body(completion, prompt, entry)
    if s is None:
        return None, None
    kind, frag = s.split(":", 1)
    return (frag if kind == "FULL" else prompt + frag), kind


CHAT_PREFIX = (
    "Complete the following Python function. Return ONLY the complete function definition "
    "(signature, docstring, body). No markdown fences, no explanations, no tests, no extra code.\n\n"
)


def ask_chat(ep, model, prompt, max_tokens, seed, timeout):
    return post(ep + "/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": CHAT_PREFIX + prompt}],
        "temperature": 0, "seed": seed, "max_tokens": max_tokens,
        "stop": ["\n```", "\nif __name__", "\nclass "]}, timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=37)
    a = ap.parse_args()

    import evalplus.eval._special_oracle  # noqa: F401  (imports evalplus sandbox deps)
    from evalplus.evaluate import check_correctness

    with open(a.problems, "rb") as f:
        problems = pickle.load(f)
    if a.gt.endswith(".gz"):
        import gzip
        with gzip.open(a.gt, "rb") as f:
            expected_output = pickle.load(f)
    else:
        with open(a.gt, "rb") as f:
            expected_output = pickle.load(f)
    assert len(problems) == 378, len(problems)
    task_ids = sorted(problems)
    print("loaded %d problems" % len(task_ids), flush=True)

    os.makedirs(a.out, exist_ok=True)
    raw_path = os.path.join(a.out, "mbpp_raw.jsonl")

    def one(idx, tid):
        t = problems[tid]
        started = time.monotonic()
        try:
            resp = ask_chat(a.endpoint, a.model, t["prompt"], a.max_tokens, a.seed, 300)
            ch = resp["choices"][0]
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            usage = resp.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            fr = ch.get("finish_reason")
            prog, kind = build_program(t["prompt"], content, t["entry_point"])
            if prog is None:
                row = {"task_id": tid, "content": content, "reasoning_content": reasoning,
                       "finish_reason": fr, "completion_tokens": usage.get("completion_tokens"),
                       "prompt_tokens": usage.get("prompt_tokens"),
                       "reasoning_tokens": details.get("reasoning_tokens"),
                       "base_passed": False, "plus_passed": False,
                       "sanitize": "no-parse", "sanitize_kind": None,
                       "base_fail_idx": [], "plus_fail_idx": [],
                       "elapsed_seconds": round(time.monotonic() - started, 3)}
                return idx, row
            sol = prog
            res = check_correctness("mbpp", 0, t, sol, expected_output[tid], base_only=False,
                                    fast_check=True, identifier=tid, min_time_limit=1.0,
                                    gt_time_limit_factor=4.0)
            base_stat, base_details = res["base"]
            plus_stat, plus_details = res["plus"]
            base_fail_idx = [i for i, d in enumerate(base_details) if not d]
            plus_fail_idx = [i for i, d in enumerate(plus_details) if not d]
            row = {"task_id": tid, "content": content, "reasoning_content": reasoning,
                   "finish_reason": fr, "completion_tokens": usage.get("completion_tokens"),
                   "prompt_tokens": usage.get("prompt_tokens"),
                   "reasoning_tokens": details.get("reasoning_tokens"),
                   "base_passed": base_stat == "pass",
                   "plus_passed": plus_stat == "pass",
                   "sanitize": "ok", "sanitize_kind": kind,
                   "base_fail_idx": base_fail_idx, "plus_fail_idx": plus_fail_idx,
                   "elapsed_seconds": round(time.monotonic() - started, 3)}
            return idx, row
        except Exception as e:
            return idx, {"task_id": tid, "passed": False, "error": "%s: %s" % (type(e).__name__, str(e)[:200]),
                         "finish_reason": "error", "completion_tokens": 0, "reasoning_tokens": 0,
                         "base_passed": False, "plus_passed": False, "sanitize": "error",
                         "elapsed_seconds": round(time.monotonic() - started, 3)}

    rows = [None] * len(task_ids)
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futures = [pool.submit(one, i, tid) for i, tid in enumerate(task_ids)]
        for fut in as_completed(futures):
            idx, row = fut.result()
            rows[idx] = row
            print("[%d/%d] %s base=%s plus=%s" % (sum(1 for r in rows if r), len(task_ids),
                                                  row["task_id"], row.get("base_passed"),
                                                  row.get("plus_passed")), flush=True)

    with open(raw_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = len(rows)
    base_p = sum(1 for r in rows if r.get("base_passed"))
    plus_p = sum(1 for r in rows if r.get("plus_passed"))
    cutoff = sum(1 for r in rows if r.get("finish_reason") == "length")
    no_parse = sum(1 for r in rows if r.get("sanitize") == "no-parse")
    errors = sum(1 for r in rows if r.get("error"))
    ct = [r.get("completion_tokens") or 0 for r in rows]
    rt = [r.get("reasoning_tokens") for r in rows if r.get("reasoning_tokens") is not None]
    summary = {
        "suite": "mbpp_plus_matched", "dataset": "MBPP+ v0.2.0 (evalplus)",
        "hash": "ee43ecabebf20deef4bb776a405ac5b1",
        "model": a.model, "tasks": n, "sanitize": SANITIZE_VERSION,
        "temperature": 0, "seed": a.seed, "max_tokens": a.max_tokens,
        "mbpp_base_pass1": base_p, "mbpp_base_pct": round(100.0 * base_p / n, 2),
        "mbpp_plus_pass1": plus_p, "mbpp_plus_pct": round(100.0 * plus_p / n, 2),
        "cutoff_pct": round(100.0 * cutoff / n, 2),
        "no_parse_pct": round(100.0 * no_parse / n, 2),
        "errors": errors,
        "mean_completion_tokens": round(sum(ct) / n, 1),
        "median_completion_tokens": sorted(ct)[n // 2],
        "mean_reasoning_tokens": round(sum(rt) / len(rt), 1) if rt else None,
        "median_reasoning_tokens": sorted(rt)[len(rt) // 2] if rt else None,
    }
    with open(os.path.join(a.out, "mbpp_summary.json"), "w") as f:
        f.write(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
