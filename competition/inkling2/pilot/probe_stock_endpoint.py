"""Check the local stock Mini wire contract without scoring a benchmark."""

import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import time

from audit_stock_release import MODEL, REVISION
from pilot.grade import parse_object

ENDPOINT = re.compile(r"http://(127\.0\.0\.1|\[::1\]):([0-9]{1,5})/v1/?")
TOOL_NAME = "halo_fixture_lookup"
KEY = "apricot"
VALUE = "fixture-indicator-47"
TOOL = {"type": "function", "function": {"name": TOOL_NAME, "description": "Read a harmless in-memory fixture.",
        "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                       "required": ["key"], "additionalProperties": False}}}
MAX_RESPONSE = 16_384


def connect_target(endpoint: str) -> tuple[str, int]:
    match = ENDPOINT.fullmatch(endpoint)
    if match is None or not 1 <= int(match[2]) <= 65535:
        raise ValueError("Use a literal loopback endpoint: http://127.0.0.1:<port>/v1 or http://[::1]:<port>/v1")
    return match[1].strip("[]"), int(match[2])


def request(target: tuple[str, int], path: str, deadline: float, payload: dict | None = None) -> dict:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Probe budget exhausted")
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


def choice(response: dict) -> tuple[dict, str]:
    if response.get("model") != MODEL:
        raise ValueError("Completion reported a different model ID")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("Expected exactly one completion choice")
    message = choices[0].get("message")
    status = choices[0].get("finish_reason")
    if not isinstance(message, dict) or message.get("role") != "assistant" or not isinstance(status, str):
        raise ValueError("Unexpected assistant message or missing finish reason")
    return message, status


def tool_call(message: dict, status: str) -> tuple[str, str]:
    calls = message.get("tool_calls")
    if status != "tool_calls" or not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("Expected exactly one native tool call")
    call = calls[0]
    call_id, function = call.get("id"), call.get("function")
    if (not isinstance(call_id, str) or not call_id or len(call_id) > 128 or call.get("type") != "function"
            or not isinstance(function, dict) or function.get("name") != TOOL_NAME):
        raise ValueError("Unexpected function name, type or tool call ID")
    raw = function.get("arguments")
    if not isinstance(raw, str) or len(raw) > 256 or parse_object(raw) != {"key": KEY}:
        raise ValueError("Unexpected tool arguments")
    return call_id, raw


def probe(endpoint: str, *, timeout: int) -> dict:
    if not 1 <= timeout <= 120:
        raise ValueError("Socket budget must be between 1 and 120 seconds")
    target = connect_target(endpoint)
    started = time.monotonic()
    deadline = started + timeout
    models = request(target, "/v1/models", deadline).get("data")
    if not isinstance(models, list) or sum(isinstance(row, dict) and row.get("id") == MODEL for row in models) != 1:
        raise ValueError("Required stock model ID was not uniquely advertised; no completion sent")
    messages = [{"role": "user", "content": f"Use {TOOL_NAME} for key {KEY}. After the tool replies, return only its value."}]
    common = {"model": MODEL, "tools": [TOOL], "stream": False, "temperature": 0, "max_tokens": 256}
    first = request(target, "/v1/chat/completions", deadline, {**common, "messages": messages, "tool_choice": "auto"})
    first_message, status = choice(first)
    call_id, args = tool_call(first_message, status)
    assistant = {"role": "assistant", "content": first_message.get("content"), "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": TOOL_NAME, "arguments": args}}]}
    if isinstance(first_message.get("reasoning_content"), str):
        assistant["reasoning_content"] = first_message["reasoning_content"]
    observation = {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"value": VALUE})}
    second = request(target, "/v1/chat/completions", deadline,
                     {**common, "messages": [*messages, assistant, observation], "tool_choice": "auto"})
    result, status = choice(second)
    answer = result.get("content")
    if (status != "stop" or result.get("tool_calls") or not isinstance(answer, str) or answer.strip() != VALUE):
        raise ValueError("Model did not return the tool result as its final answer")
    if time.monotonic() > deadline:
        raise TimeoutError("Probe finished past its budget")
    return {"scope": "direct local API conformance; not Hermes, stock provenance, benchmark or model quality evidence",
            "advertised_model_id": MODEL, "completion_model_id": MODEL, "intended_release_revision": REVISION,
            "release_lineage_verified_by_probe": False, "valid_tool_calls": 1, "accepted_tool_result": True,
            "elapsed_seconds": round(time.monotonic() - started, 6)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Choose a new receipt path")
        result = probe(args.endpoint, timeout=args.timeout)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Stock endpoint probe failed: {exc}\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
