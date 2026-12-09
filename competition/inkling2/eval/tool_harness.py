"""Held-out tool/agentic scenarios under Hermes, Pi and OpenCode schemas."""

import argparse
from copy import deepcopy
from http.client import HTTPConnection
import json
from pathlib import Path
import sys
import time

from posttrain import agentic, tooluse, v2_harness

MAX_TURNS = 8
MAX_TOKENS = 768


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


def canonical_tools(scenario, harness):
    mapping = {}
    for tool in scenario.tools:
        canonical = tool["function"]["name"]
        mapping[v2_harness._name(canonical, harness)] = canonical
    return mapping


def canonical_args(harness, args):
    reverse = {}
    for canonical, aliases in v2_harness.ARG_ALIASES.items():
        reverse[aliases.get(harness, canonical)] = canonical
    return {reverse.get(key, key): value for key, value in args.items()}


def parse_final(text):
    if not isinstance(text, str):
        return None
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.split("\n", 1)[-1]
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            value = json.loads(text[start:end + 1])
            return value if isinstance(value, dict) else None
        except ValueError:
            return None


def run_case(scenario, harness, endpoint, model, seed, timeout):
    state = deepcopy(scenario.initial)
    names = canonical_tools(scenario, harness)
    tools = [v2_harness._schema(tool, harness) for tool in scenario.tools]
    messages = [{"role": "system", "content": v2_harness.HARNESS_PROMPT[harness]},
                {"role": "user", "content": scenario.prompt}]
    transcript = []
    calls = errors = completion_tokens = 0
    final = None
    finish_reason = None
    turns = 0
    started = time.monotonic()
    while turns < MAX_TURNS:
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
            final = parse_final(message.get("content"))
            break
        messages.append({"role": "assistant", "content": message.get("content"),
                         "tool_calls": pending, **({"reasoning_content": message["reasoning_content"]}
                                                   if message.get("reasoning_content") else {})})
        for tool_call in pending:
            calls += 1
            function = tool_call.get("function") or {}
            name = names.get(function.get("name"))
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except ValueError:
                arguments = None
            if name is None or not isinstance(arguments, dict):
                errors += 1
                observation = {"error": "UNKNOWN_TOOL_OR_ARGUMENTS"}
            else:
                observation = scenario.handlers[name](state, canonical_args(harness, arguments))
                if isinstance(observation, dict) and "error" in observation:
                    errors += 1
            messages.append({"role": "tool", "tool_call_id": tool_call.get("id"),
                             "content": json.dumps(observation, sort_keys=True)})
    passed = final is not None and scenario.verify(state, final)
    last_output = transcript[-1] if transcript else {}
    return {
        "id": scenario.id, "harness": harness, "passed": passed,
        "content": last_output.get("content"), "reasoning_content": last_output.get("reasoning_content"),
        "finish_reason": finish_reason, "usage": last_output.get("usage"), "transcript": transcript,
        "tool_calls": calls, "tool_errors": errors,
        "loop_or_cutoff": (turns >= MAX_TURNS or finish_reason == "length" or final is None),
        "completion_tokens": completion_tokens, "turns": turns,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "final": final,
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
    scenarios = [s for s in tooluse.cases() + agentic.cases() if s.variant == 3]
    rows = []
    for index, scenario in enumerate(scenarios, 1):
        for harness in v2_harness.HARNESSES:
            result = run_case(scenario, harness, args.endpoint, args.model, args.seed, args.timeout)
            rows.append(result)
            print(f"[{index}/{len(scenarios)}] {scenario.id}/{harness} pass={result['passed']} "
                  f"errors={result['tool_errors']}", flush=True)
            if args.limit and len(rows) >= args.limit:
                break
        if args.limit and len(rows) >= args.limit:
            break
    total = len(rows)
    calls = sum(row["tool_calls"] for row in rows)
    by_harness = {}
    for harness in v2_harness.HARNESSES:
        subset = [row for row in rows if row["harness"] == harness]
        if subset:
            by_harness[harness] = {
                "tasks": len(subset),
                "solve_rate_pct": round(100 * sum(row["passed"] for row in subset) / len(subset), 2),
                "tool_error_rate_pct": round(100 * sum(row["tool_errors"] for row in subset)
                                             / max(1, sum(row["tool_calls"] for row in subset)), 2),
                "loop_or_cutoff_rate_pct": round(100 * sum(row["loop_or_cutoff"] for row in subset)
                                                 / len(subset), 2),
                "mean_completion_tokens": round(sum(row["completion_tokens"] for row in subset)
                                                / len(subset), 1),
            }
    summary = {
        "benchmark": "multi_harness_tool_dev",
        "tasks": total,
        "solved": sum(row["passed"] for row in rows),
        "solve_rate_pct": round(100 * sum(row["passed"] for row in rows) / total, 2),
        "tool_error_rate_pct": round(100 * sum(row["tool_errors"] for row in rows) / max(1, calls), 2),
        "loop_or_cutoff_rate_pct": round(100 * sum(row["loop_or_cutoff"] for row in rows) / total, 2),
        "mean_completion_tokens": round(sum(row["completion_tokens"] for row in rows) / total, 1),
        "by_harness": by_harness,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
