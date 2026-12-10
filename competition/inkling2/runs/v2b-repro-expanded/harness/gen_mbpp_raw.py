#!/usr/bin/env python3
"""MBPP+ /378 generation ONLY (no in-job grading).

The job image is Python 3.14, where evalplus's reliability_guard raises on
`resource.setrlimit(RLIMIT_STACK)` and every task is graded FAIL without being
executed. So this script only generates, in the exact request shape used by
`eval_mbpp_plus.py` (same CHAT_PREFIX, same stop sequences, T=0, seed 37,
max_tokens 1024), and the ast-v1 sanitization + evalplus `check_correctness`
grading runs afterwards on Python 3.13 from these raw rows.
"""
import argparse
import json
import os
import pickle
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

CHAT_PREFIX = (
    "Complete the following Python function. Return ONLY the complete function definition "
    "(signature, docstring, body). No markdown fences, no explanations, no tests, no extra code.\n\n"
)


def post(url, payload, timeout=300):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ask(ep, model, prompt, max_tokens, seed):
    return post(ep + "/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": CHAT_PREFIX + prompt}],
        "temperature": 0, "seed": seed, "max_tokens": max_tokens,
        "stop": ["\n```", "\nif __name__", "\nclass "]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--budget-secs", type=int, default=420)
    a = ap.parse_args()

    with open(a.problems, "rb") as f:
        problems = pickle.load(f)
    task_ids = sorted(problems)
    assert len(task_ids) == 378, len(task_ids)
    print("loaded %d MBPP+ problems" % len(task_ids), flush=True)
    os.makedirs(a.out, exist_ok=True)
    deadline = time.monotonic() + a.budget_secs
    rows = [None] * len(task_ids)

    def one(idx, tid):
        t0 = time.monotonic()
        row = {"task_id": tid, "content": "", "reasoning_content": None, "finish_reason": None,
               "completion_tokens": None, "prompt_tokens": None, "reasoning_tokens": None,
               "elapsed_seconds": None, "error": None}
        if time.monotonic() > deadline:
            row["error"] = "deadline-not-generated"
            return idx, row
        for attempt in range(3):
            try:
                resp = ask(a.endpoint, a.model, problems[tid]["prompt"], a.max_tokens, a.seed)
                ch = resp["choices"][0]
                msg = ch.get("message") or {}
                usage = resp.get("usage") or {}
                details = usage.get("completion_tokens_details") or {}
                row.update({"content": msg.get("content") or "",
                            "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning"),
                            "finish_reason": ch.get("finish_reason"),
                            "completion_tokens": usage.get("completion_tokens"),
                            "prompt_tokens": usage.get("prompt_tokens"),
                            "reasoning_tokens": details.get("reasoning_tokens"),
                            "elapsed_seconds": round(time.monotonic() - t0, 3)})
                return idx, row
            except Exception as exc:  # noqa: BLE001
                row["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:200])
                time.sleep(1.5 * (attempt + 1))
        row["elapsed_seconds"] = round(time.monotonic() - t0, 3)
        return idx, row

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futs = {pool.submit(one, i, tid): i for i, tid in enumerate(task_ids)}
        for fut in as_completed(futs):
            i, row = fut.result()
            rows[i] = row
            if (sum(1 for r in rows if r)) % 100 == 0:
                print("  [%d/%d] %s finish=%s" % (sum(1 for r in rows if r), len(task_ids),
                                                  row["task_id"], row["finish_reason"]), flush=True)

    with open(os.path.join(a.out, "mbpp_raw.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    got = [r for r in rows if r and not r.get("error")]
    summary = {"suite": "mbpp_plus_378", "model": a.model, "tasks": len(rows),
               "generated": len(got),
               "errors": sum(1 for r in rows if r.get("error") and r["error"] != "deadline-not-generated"),
               "not_generated_deadline": sum(1 for r in rows if r.get("error") == "deadline-not-generated"),
               "finish_length": sum(1 for r in got if r.get("finish_reason") == "length"),
               "mean_completion_tokens": round(sum((r.get("completion_tokens") or 0) for r in got) / max(len(got), 1), 1),
               "mean_reasoning_tokens": round(sum((r.get("reasoning_tokens") or 0) for r in got) / max(len(got), 1), 1)}
    with open(os.path.join(a.out, "mbpp_gen_summary.json"), "w") as f:
        f.write(json.dumps(summary, indent=1) + "\n")
    print("MBPP_GEN_DONE " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
