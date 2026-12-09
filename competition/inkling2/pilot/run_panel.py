"""Run the staged development panel against one local endpoint and grade every episode.

This is the measurement half of the stock-versus-adapted comparison: it drives the tool
loop itself, executes the declared tools against the deterministic `Replay` state
machine, records its own timing and calls, and grades with `pilot.grade`. It never
trusts a model's account of its own tool use or elapsed time, never executes candidate
code, and never scores anything from an infrastructure failure.
"""

import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
import time

from pilot.families import make_cases, task_tools
from pilot.grade import Replay, grade, parse_object
from pilot.prepare import DECODE_SEEDS
from pilot.probe_stock_endpoint import connect_target

ARMS = ("stock", "challenger")
MAX_RESPONSE = 262_144
MAX_TOKENS = 1024
MAX_CALLS = 12
FINAL_TEXT_LIMIT = 8192


def request(target: tuple[str, int], path: str, deadline: float, payload: dict | None = None) -> dict:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Episode budget exhausted")
    connection = HTTPConnection(*target, timeout=remaining)
    try:
        method = "GET" if payload is None else "POST"
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json", "Content-Type": "application/json", "Connection": "close"}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"{path}: expected HTTP 200, got {response.status}; no redirect or fallback")
        if response.headers.get_content_type() != "application/json":
            raise ValueError(f"{path}: expected application/json")
        return parse_object(response.read(MAX_RESPONSE + 1).decode("utf-8"))
    finally:
        connection.close()


def advertised(target: tuple[str, int], model: str, deadline: float) -> None:
    data = request(target, "/v1/models", deadline).get("data")
    if not isinstance(data, list) or sum(isinstance(row, dict) and row.get("id") == model for row in data) != 1:
        raise ValueError("Requested model ID is not uniquely advertised; no episode started")


def choose(response: dict, model: str) -> tuple[dict, str]:
    if response.get("model") != model:
        raise ValueError("Completion reported a different model ID")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected exactly one completion choice")
    message, status = choices[0].get("message"), choices[0].get("finish_reason")
    if not isinstance(message, dict) or message.get("role") != "assistant" or not isinstance(status, str):
        raise ValueError("Unexpected assistant message or missing finish reason")
    return message, status


def calls_in(message: dict, status: str) -> list[dict]:
    """The message's native tool calls, each with parsed arguments; empty for a final answer."""
    raw = message.get("tool_calls")
    if not raw:
        if status not in ("stop", "length"):
            raise ValueError(f"Unexpected finish_reason {status!r} without tool calls")
        return []
    if status != "tool_calls" or not isinstance(raw, list) or len(raw) > MAX_CALLS:
        raise ValueError("Malformed tool-call envelope")
    calls = []
    for entry in raw:
        if not isinstance(entry, dict) or entry.get("type") != "function":
            raise ValueError("Expected a native function call")
        call_id, function = entry.get("id"), entry.get("function")
        if not isinstance(call_id, str) or not call_id or len(call_id) > 128:
            raise ValueError("Malformed tool call ID")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            raise ValueError("Malformed tool call name")
        arguments = function.get("arguments")
        if not isinstance(arguments, str):
            raise ValueError("Tool call arguments must be a JSON string")
        calls.append({"id": call_id, "name": function["name"], "raw": arguments, "arguments": parse_object(arguments)})
    return calls


def episode(case, target: tuple[str, int], model: str, decode_seed: int, deadline: float,
            max_turns: int) -> dict:
    started = time.monotonic()
    budget = started + max(1e-6, deadline)
    messages = [{"role": "user", "content": case.prompt}]
    transcript = messages.copy()
    last_output = {}
    tools = task_tools(case)
    replay = Replay(case)
    recorded: list[dict] = []
    prompt_tokens = completion_tokens = None
    turns = 0
    timed_out = budget_exhausted = False
    protocol_error = None
    final_text = ""

    while True:
        if turns >= max_turns or len(recorded) >= MAX_CALLS:
            budget_exhausted = True
            break
        payload = {"model": model, "messages": messages, "tools": tools, "stream": False,
                   "temperature": 0, "seed": decode_seed, "max_tokens": MAX_TOKENS}
        try:
            response = request(target, "/v1/chat/completions", budget, payload)
        except TimeoutError:
            timed_out = True
            break
        turns += 1
        message, status = choose(response, model)
        usage = response.get("usage")
        last_output = {
            "role": message["role"], "content": message.get("content"),
            "reasoning_content": message.get("reasoning_content"), "tool_calls": message.get("tool_calls"),
            "finish_reason": status, "usage": usage,
        }
        transcript.append(last_output)
        if isinstance(usage, dict):
            prompt_tokens = _add(prompt_tokens, usage.get("prompt_tokens"))
            completion_tokens = _add(completion_tokens, usage.get("completion_tokens"))
        try:
            pending = calls_in(message, status)
        except ValueError as exc:
            protocol_error = str(exc)
            break
        if not pending:
            answer = message.get("content")
            final_text = answer if isinstance(answer, str) else ""
            break
        assistant = {"role": "assistant", "content": message.get("content"),
                     "tool_calls": [{"id": c["id"], "type": "function",
                                     "function": {"name": c["name"], "arguments": c["raw"]}} for c in pending]}
        if isinstance(message.get("reasoning_content"), str):
            assistant["reasoning_content"] = message["reasoning_content"]
        messages.append(assistant)
        for call in pending:
            observation = replay.step({"name": call["name"], "arguments": call["arguments"]})
            recorded.append({"name": call["name"], "arguments": call["arguments"]})
            tool_message = {"role": "tool", "tool_call_id": call["id"],
                            "content": json.dumps(observation, sort_keys=True)}
            messages.append(tool_message)
            transcript.append(tool_message)
        if time.monotonic() > budget:
            timed_out = True
            break

    elapsed = time.monotonic() - started
    if timed_out or protocol_error or budget_exhausted:
        result = {"case_id": case.id, "success": False, "answer_correct": False, "final_state_correct": False,
                  "calls": len(recorded), "schema_valid_calls": replay.schema_valid,
                  "transition_errors": replay.transition_errors, "redundant_calls": replay.redundant,
                  "timed_out": timed_out}
    else:
        result = grade(case, final_text, recorded)
        if time.monotonic() - started > (deadline + 1e-9):
            # A slow episode that still produced a graded answer is reported honestly as a timeout.
            result = {**result, "success": False, "timed_out": True}

    outcome = "timeout" if result["timed_out"] else ("success" if result["success"] else "failure")
    return {
        "case_id": case.id, "family": case.family, "domain": case.domain,
        "arm": None, "decode_seed": decode_seed, "outcome": outcome,
        **{k: result[k] for k in ("success", "answer_correct", "final_state_correct", "calls",
                                  "schema_valid_calls", "transition_errors", "redundant_calls", "timed_out")},
        "budget_exhausted": budget_exhausted, "protocol_error": protocol_error, "turns": turns,
        "elapsed_seconds": round(elapsed, 6), "deadline_seconds": deadline,
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "final_text": final_text[:FINAL_TEXT_LIMIT],
        "final_text_truncated": len(final_text) > FINAL_TEXT_LIMIT,
        "content": last_output.get("content"), "reasoning_content": last_output.get("reasoning_content"),
        "finish_reason": last_output.get("finish_reason"), "usage": last_output.get("usage"),
        "transcript": transcript,
        "scope": "development screening episode; not a final-split or general-capability score",
    }


def _add(total, value):
    if type(value) is not int or value < 0:
        return total
    return value if total is None else total + value


def summarize(records: list[dict]) -> dict:
    by_family: dict[str, dict[str, int]] = {}
    for record in records:
        counts = by_family.setdefault(record["family"], {"episodes": 0, "success": 0, "timeout": 0, "failure": 0,
                                                         "redundant_calls": 0})
        counts["episodes"] += 1
        counts[record["outcome"]] += 1
        counts["redundant_calls"] += record["redundant_calls"]
    tokens = {"prompt_tokens": sum(r["prompt_tokens"] or 0 for r in records),
              "completion_tokens": sum(r["completion_tokens"] or 0 for r in records),
              "observed_for_all_episodes": all(r["prompt_tokens"] is not None for r in records),
              "note": "lower bounds when any response omitted usage"}
    return {"episodes": len(records), "by_family": dict(sorted(by_family.items())),
            "observed_tokens": tokens,
            "elapsed_seconds": round(sum(r["elapsed_seconds"] for r in records), 6)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True, help="Exact served model ID; every response must match it")
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--seed", required=True, type=int, help=f"One of the staged decoding seeds {DECODE_SEEDS}")
    parser.add_argument("--episodes", type=Path, required=True, help="New JSONL path for graded episodes")
    parser.add_argument("--rows", type=Path, required=True, help="New JSON list for pilot.paired_panel")
    parser.add_argument("--deadline", type=float, default=90.0, help="Per-episode wall-clock seconds")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=3600, help="Whole-run process budget in seconds")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--partial-ack", action="store_true", help="Allow fewer than the complete staged panel")
    args = parser.parse_args()

    if args.seed not in DECODE_SEEDS:
        parser.error(f"--seed must be one of {DECODE_SEEDS}")
    if not 1 <= args.deadline <= 600:
        parser.error("--deadline must be between 1 and 600 seconds")
    if not 1 <= args.max_turns <= 6:
        parser.error("--max-turns must be between 1 and 6")
    for path in (args.episodes, args.rows):
        if path.exists():
            parser.error(f"Refusing to overwrite {path}; choose a new path")

    cases = sorted(make_cases("dev"), key=lambda case: case.id)
    if args.limit is not None:
        if not 0 < args.limit <= len(cases):
            parser.error("--limit must be within the staged panel")
        if args.limit < len(cases) and not args.partial_ack:
            parser.error("A partial panel cannot score; pass --partial-ack and label the result as partial")
        cases = cases[: args.limit]

    try:
        target = connect_target(args.endpoint)
    except ValueError as exc:
        parser.error(str(exc))

    run_deadline = time.monotonic() + args.timeout
    try:
        advertised(target, args.model, run_deadline)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Refused before any episode: {exc}\n")

    records = []
    try:
        for case in cases:
            if time.monotonic() >= run_deadline:
                parser.exit(1, "Whole-run budget exhausted before the panel completed; no partial score written\n")
            record = episode(case, target, args.model, args.seed, args.deadline, args.max_turns)
            record["arm"] = args.arm
            records.append(record)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # An infrastructure or wire failure is never a model failure: write nothing.
        parser.exit(1, f"Episode aborted after {len(records)} graded case(s); no score written: {exc}\n")

    summary = summarize(records)
    summary.update({"arm": args.arm, "model": args.model, "decode_seed": args.seed,
                    "panel": "complete" if len(records) == len(make_cases("dev")) else "PARTIAL",
                    "scope": "descriptive development run; not a promotion decision"})
    with args.episodes.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    rows = [{"case_id": r["case_id"], "decode_seed": r["decode_seed"], "arm": r["arm"], "outcome": r["outcome"]}
            for r in records]
    args.rows.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
