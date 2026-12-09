"""HumanEval+ runner: greedy completion, hidden-test execution, JSON metrics."""

import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time


def request(endpoint: str, path: str, payload: dict, timeout: float) -> dict:
    prefix = "http://127.0.0.1:"
    if not endpoint.startswith(prefix) or not endpoint.endswith("/v1"):
        raise ValueError("endpoint must be http://127.0.0.1:<port>/v1")
    port = endpoint[len(prefix):-3]
    connection = HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    try:
        connection.request("POST", path, body=json.dumps(payload).encode(),
                           headers={"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw[:300]!r}")
        return json.loads(raw)
    finally:
        connection.close()


def clean_completion(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"^```(?:python)?\n", "", text)
    text = re.sub(r"\n```\s*$", "\n", text)
    return text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    tasks = [json.loads(line) for line in args.dataset.read_text().splitlines() if line]
    if args.limit:
        tasks = tasks[:args.limit]
    rows = []
    for index, task in enumerate(tasks, 1):
        prompt = task["prompt"]
        started = time.monotonic()
        response = request(args.endpoint, "/v1/completions", {
            "model": args.model, "prompt": prompt, "max_tokens": args.max_tokens,
            "temperature": 0, "seed": args.seed,
            "stop": ["\nclass ", "\nif __name__", "\nprint("],
        }, args.timeout)
        choice = response["choices"][0]
        completion = clean_completion(choice.get("text", ""))
        usage = response.get("usage", {})
        program = prompt + completion + "\n\n" + task["test"] + f"\ncheck({task['entry_point']})\n"
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "solution.py"
            path.write_text(program, encoding="utf-8")
            try:
                run = subprocess.run([sys.executable, "-B", str(path)], capture_output=True,
                                     text=True, timeout=10, check=False,
                                     env={"PYTHONPATH": td, "PYTHONDONTWRITEBYTECODE": "1",
                                          "PATH": "/usr/bin:/bin"})
                passed = run.returncode == 0
                detail = (run.stdout + run.stderr)[-800:]
            except subprocess.TimeoutExpired:
                passed, detail = False, "timeout"
        rows.append({
            "task_id": task["task_id"], "passed": passed,
            "completion": choice.get("text", ""),
            "reasoning_content": choice.get("reasoning_content"),
            "usage": usage,
            "finish_reason": choice.get("finish_reason"),
            "completion_tokens": usage.get("completion_tokens"),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "detail": detail,
        })
        print(f"[{index}/{len(tasks)}] {task['task_id']} pass={passed}", flush=True)
    total = len(rows)
    summary = {
        "benchmark": "humaneval_plus",
        "tasks": total,
        "solved": sum(row["passed"] for row in rows),
        "solve_rate_pct": round(100 * sum(row["passed"] for row in rows) / total, 2),
        "tool_error_rate_pct": 0.0,
        "loop_or_cutoff_rate_pct": round(100 * sum(
            row["finish_reason"] == "length" for row in rows) / total, 2),
        "mean_completion_tokens": round(sum(
            row["completion_tokens"] or 0 for row in rows) / total, 1),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
