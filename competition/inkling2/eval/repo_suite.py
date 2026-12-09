"""Held-out multi-file / algorithmic / CLI suite from v2 dev variants."""

import argparse
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from coding_eval.runner import SYSTEM_PROMPT, grade_task
from coding_eval.tools import decode_arguments, execute, schemas as coding_schemas
from posttrain import v2_coding
from posttrain.common import tool_schema

MAX_TURNS = 12
MAX_CALLS = 40
MAX_TOKENS = 1024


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


def run_command(repo: Path, arguments: dict) -> dict:
    command = arguments.get("command")
    if not isinstance(command, str) or not command.startswith("bash run.sh"):
        return {"error": "only `bash run.sh` is allowed"}
    completed = subprocess.run(["bash", "run.sh"], cwd=repo, capture_output=True, text=True,
                               timeout=30, check=False,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return {"exit_code": completed.returncode, "stdout": completed.stdout[-3000:],
            "stderr": completed.stderr[-3000:]}


def grade(case: v2_coding.RepoCase, repo: Path, root: Path) -> dict:
    destination = root / f"{case.id}-grade"
    if destination.exists():
        destination.unlink() if destination.is_file() else None
    import shutil
    if destination.exists():
        shutil.rmtree(destination)
    shutil.copytree(repo, destination)
    for name, content in case.hidden.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    (destination / "hidden_tests" / "__init__.py").write_text("", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "hidden_tests", "-t", ".", "-v"],
        cwd=destination, capture_output=True, text=True, timeout=90, check=False,
        env={"PYTHONPATH": str(destination), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    return {"passed": completed.returncode == 0,
            "detail": (completed.stdout + completed.stderr)[-1000:]}


def run_case(case, endpoint, model, seed, root, timeout):
    repo = root / case.id
    repo.mkdir(parents=True)
    for name, content in case.files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    tools = coding_schemas()
    if case.kind == "cli":
        tools = tools + [tool_schema("run_command", "Run the project check command.",
                                     {"command": {"type": "string"}}, ["command"])]
    messages = [{"role": "system", "content": SYSTEM_PROMPT + " Keep reasoning under 50 words."},
                {"role": "user", "content": case.prompt}]
    transcript = []
    turns = calls = errors = completion_tokens = 0
    finished = False
    finish_reason = None
    started = time.monotonic()
    while turns < MAX_TURNS and calls < MAX_CALLS:
        turns += 1
        response = request(endpoint, "/v1/chat/completions", {
            "model": model, "messages": messages, "tools": tools, "stream": False,
            "temperature": 0, "seed": seed, "max_tokens": MAX_TOKENS,
        }, timeout)
        choice = response["choices"][0]
        finish_reason = choice.get("finish_reason")
        usage = response.get("usage", {})
        completion_tokens += usage.get("completion_tokens") or 0
        message = choice.get("message") or {}
        transcript.append({
            "role": message.get("role", "assistant"), "content": message.get("content"),
            "reasoning_content": message.get("reasoning_content"), "tool_calls": message.get("tool_calls"),
            "finish_reason": finish_reason, "usage": usage,
        })
        pending = message.get("tool_calls") or []
        if not pending:
            break
        messages.append({"role": "assistant", "content": message.get("content"),
                         "tool_calls": pending, **({"reasoning_content": message["reasoning_content"]}
                                                   if message.get("reasoning_content") else {})})
        for tool_call in pending:
            calls += 1
            function = tool_call.get("function") or {}
            try:
                arguments = decode_arguments(function.get("arguments"))
            except Exception as exc:
                errors += 1
                messages.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                                 "content": json.dumps({"error": str(exc)}, sort_keys=True)})
                continue
            if function.get("name") == "run_command":
                observation = run_command(repo, arguments)
                failed = "error" in observation
            else:
                outcome = execute(repo, function.get("name"), arguments)
                observation = outcome.observation
                failed = outcome.error
            errors += int(failed)
            if function.get("name") == "finish":
                finished = True
            messages.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                             "content": json.dumps(observation, sort_keys=True)})
        if finished:
            break
    graded = grade(case, repo, root)
    last_output = transcript[-1] if transcript else {}
    return {
        "id": case.id, "kind": case.kind, "passed": graded["passed"],
        "content": last_output.get("content"), "reasoning_content": last_output.get("reasoning_content"),
        "finish_reason": finish_reason, "usage": last_output.get("usage"), "transcript": transcript,
        "tool_calls": calls, "tool_errors": errors,
        "loop_or_cutoff": (turns >= MAX_TURNS or calls >= MAX_CALLS or finish_reason == "length"
                           or not finished),
        "completion_tokens": completion_tokens, "turns": turns,
        "elapsed_seconds": round(time.monotonic() - started, 3), "detail": graded["detail"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    cases = [case for case in v2_coding.cases()
             if int(case.id.rsplit("-", 1)[-1]) % 6 == 0]
    if args.limit:
        cases = cases[:args.limit]
    rows = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for index, case in enumerate(cases, 1):
            result = run_case(case, args.endpoint, args.model, args.seed, root, args.timeout)
            rows.append(result)
            print(f"[{index}/{len(cases)}] {case.id} pass={result['passed']} "
                  f"errors={result['tool_errors']} turns={result['turns']}", flush=True)
    total = len(rows)
    calls = sum(row["tool_calls"] for row in rows)
    summary = {
        "benchmark": "v2_multi_file_dev",
        "tasks": total,
        "solved": sum(row["passed"] for row in rows),
        "solve_rate_pct": round(100 * sum(row["passed"] for row in rows) / total, 2),
        "tool_error_rate_pct": round(100 * sum(row["tool_errors"] for row in rows) / max(1, calls), 2),
        "loop_or_cutoff_rate_pct": round(100 * sum(row["loop_or_cutoff"] for row in rows) / total, 2),
        "mean_completion_tokens": round(sum(row["completion_tokens"] for row in rows) / total, 1),
        "mean_turns": round(sum(row["turns"] for row in rows) / total, 2),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
