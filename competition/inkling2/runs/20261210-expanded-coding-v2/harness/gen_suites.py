#!/usr/bin/env python3
"""Paired generation for the expanded deterministic-coding suites.

Suites (bundled JSONL, prompts are the official ones):
  cruxeval_o   CRUXEval output prediction, 800 tasks
  cruxeval_i   CRUXEval input prediction, 800 tasks
  bcb_hard     BigCodeBench-Hard Instruct, 148 tasks

Protocol: vLLM OpenAI-compatible chat completions, temperature 0, seed 37,
max_tokens 1024, one greedy generation per task, async concurrency --workers.
Records completion_tokens, reasoning_tokens and finish_reason per task so the
length-truncation rate is measurable. Grading is done later on CPU.

Rows are appended to <out>/<suite>_raw.jsonl as they finish, so a wall-clock
guard that stops early still leaves usable data.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

_LOCK = threading.Lock()
_DONE = {"n": 0}


def post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ask(ep, model, prompt, max_tokens, seed):
    return post(ep + "/chat/completions", {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": seed,
        "max_tokens": max_tokens,
    })


def one(ep, model, task, args, deadline):
    started = time.monotonic()
    row = {"task_id": task["task_id"], "suite": task["suite"], "prompt_tokens": None,
           "completion_tokens": None, "reasoning_tokens": None, "finish_reason": None,
           "content": "", "reasoning_content": None, "elapsed_seconds": None, "error": None}
    if time.monotonic() > deadline:
        row["error"] = "deadline-not-generated"
        return row
    for attempt in range(3):
        try:
            resp = ask(ep, model, task["prompt"], args.max_tokens, args.seed)
            ch = resp["choices"][0]
            msg = ch.get("message") or {}
            usage = resp.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            row.update({
                "content": msg.get("content") or "",
                "reasoning_content": msg.get("reasoning_content") or msg.get("reasoning"),
                "finish_reason": ch.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "reasoning_tokens": details.get("reasoning_tokens"),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            })
            return row
        except Exception as exc:  # noqa: BLE001
            row["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:200])
            time.sleep(1.5 * (attempt + 1))
    row["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--suites", default="cruxeval_o,cruxeval_i,bcb_hard")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=37)
    ap.add_argument("--budget-secs", type=int, default=1500, help="wall budget for this arm")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    arm_deadline = time.monotonic() + a.budget_secs
    t0 = time.monotonic()
    summaries = {}

    for suite in a.suites.split(","):
        suite = suite.strip()
        if not suite:
            continue
        tasks = [json.loads(l) for l in open("%s/%s.jsonl" % (a.bundle, suite)) if l.strip()]
        raw_path = os.path.join(a.out, "%s_raw.jsonl" % suite)
        done_path = os.path.join(a.out, "%s_done.json" % suite)
        if os.path.exists(done_path):
            print("SKIP_ALREADY_DONE", suite, flush=True)
            continue
        suite_deadline = arm_deadline
        print("=== %s: %d tasks, workers=%d, deadline_in=%ds ===" %
              (suite, len(tasks), a.workers, max(0, suite_deadline - time.monotonic())), flush=True)
        rows = [None] * len(tasks)
        with open(raw_path, "w") as fh, ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = {pool.submit(one, a.endpoint, a.model, t, a, suite_deadline): i
                    for i, t in enumerate(tasks)}
            for fut in as_completed(futs):
                i = futs[fut]
                row = fut.result()
                rows[i] = row
                with _LOCK:
                    _DONE["n"] += 1
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    n = _DONE["n"]
                if n % 100 == 0:
                    print("  [%d] %s %s finish=%s ctok=%s" % (n, suite, row["task_id"],
                                                              row["finish_reason"], row["completion_tokens"]),
                          flush=True)
        got = [r for r in rows if r and not r.get("error")]
        truncated = sum(1 for r in got if r.get("finish_reason") == "length")
        summaries[suite] = {
            "tasks": len(tasks), "generated": len(got),
            "errors": sum(1 for r in rows if r and r.get("error") and r["error"] != "deadline-not-generated"),
            "not_generated_deadline": sum(1 for r in rows if r and r.get("error") == "deadline-not-generated"),
            "finish_length": truncated,
            "finish_length_pct": round(100.0 * truncated / max(len(got), 1), 2),
            "mean_completion_tokens": round(sum((r.get("completion_tokens") or 0) for r in got) / max(len(got), 1), 1),
            "elapsed_secs": round(time.monotonic() - t0, 1),
        }
        print("SUITE_DONE " + json.dumps(summaries[suite]), flush=True)
        with open(done_path, "w") as f:
            f.write(json.dumps(summaries[suite], indent=1) + "\n")

    with open(os.path.join(a.out, "gen_summary.json"), "w") as f:
        f.write(json.dumps({"model": a.model, "endpoint": a.endpoint, "workers": a.workers,
                            "max_tokens": a.max_tokens, "seed": a.seed,
                            "temperature": 0.0, "elapsed_secs": round(time.monotonic() - t0, 1),
                            "suites": summaries}, indent=1) + "\n")
    print("GEN_DONE " + json.dumps(summaries), flush=True)


if __name__ == "__main__":
    main()
