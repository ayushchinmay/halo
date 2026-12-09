#!/usr/bin/env python3
"""Generate ScaleAI/MultiChallenge /266 at concurrency 2; grading is done offline."""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed


def one(row, endpoint, model, attempts=2):
    body = {"model": model, "messages": row["messages"], "temperature": 0.0,
            "max_tokens": 4096, "seed": 37}
    last = None
    for _ in range(attempts):
        try:
            req = urllib.request.Request(endpoint + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as resp:
                d = json.load(resp)
            m = d["choices"][0]
            return {"id": row["id"], "axis": row["axis"], "content": m["message"].get("content") or "",
                    "reasoning_content": m["message"].get("reasoning_content") or "",
                    "finish_reason": m.get("finish_reason"), "usage": d.get("usage")}
        except Exception as exc:
            last = exc
            time.sleep(2)
    return {"id": row["id"], "axis": row["axis"], "error": f"{type(last).__name__}: {str(last)[:150]}"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--requests", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    rows = [json.loads(line) for line in open(args.requests) if line.strip()]
    print(f"mc rows={len(rows)} workers={args.workers}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one, row, args.endpoint, args.model) for row in rows]
        with open(args.output, "w") as handle:
            for i, fut in enumerate(as_completed(futs), 1):
                handle.write(json.dumps(fut.result()) + "\n")
                handle.flush()
                if i % 50 == 0:
                    print(f"mc {i}/{len(rows)}", flush=True)
    errors = sum(1 for line in open(args.output) if '"error"' in line)
    print(f"mc done errors={errors}", flush=True)


if __name__ == "__main__":
    main()
