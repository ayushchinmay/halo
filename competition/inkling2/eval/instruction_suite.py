"""Compact IFEval-style instruction-following checks (deterministic regex grading)."""

import argparse
from http.client import HTTPConnection
import json
import re
from pathlib import Path
import sys
import time


def request(endpoint: str, payload: dict, timeout: float) -> dict:
    prefix = "http://127.0.0.1:"
    if not endpoint.startswith(prefix) or not endpoint.endswith("/v1"):
        raise ValueError("endpoint must be http://127.0.0.1:<port>/v1")
    port = endpoint[len(prefix):-3]
    connection = HTTPConnection("127.0.0.1", int(port), timeout=timeout)
    try:
        connection.request("POST", "/v1/chat/completions", body=json.dumps(payload).encode(),
                           headers={"Content-Type": "application/json", "Connection": "close"})
        response = connection.getresponse()
        raw = response.read()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {raw[:300]!r}")
        return json.loads(raw)
    finally:
        connection.close()


def check_exact(value):
    return lambda text: text.strip() == value


def check_json_keys(keys):
    def check(text):
        try:
            value = json.loads(text.strip())
        except ValueError:
            return False
        return isinstance(value, dict) and sorted(value) == sorted(keys)
    return check


CASES = [
    ("exact-ok", "Reply with exactly: OK", check_exact("OK")),
    ("json-status", "Return only JSON with keys status and count; status is ok and count is 3.",
     check_json_keys(["status", "count"])),
    ("three-bullets", "Return exactly three bullet lines, each starting with '- '.",
     lambda text: len([line for line in text.splitlines() if line.startswith("- ")]) == 3),
    ("two-sentences", "Use exactly two sentences.",
     lambda text: len(re.findall(r"[.!?](?:\s|$)", text.strip())) == 2),
    ("lowercase", "Answer in lowercase only.", lambda text: text.strip().islower()),
    ("no-the", "Do not use the word 'the' anywhere.", lambda text: "the" not in re.findall(r"[a-z]+", text.lower())),
    ("end-done", "End your answer with the token DONE.", lambda text: text.strip().endswith("DONE")),
    ("json-list", "Return only a JSON list containing 1, 2 and 3.",
     lambda text: json.loads(text.strip()) == [1, 2, 3] if _json(text) else False),
    ("five-words", "Use exactly five words.", lambda text: len(text.split()) == 5),
    ("alpha-twice", "Include the word 'alpha' exactly twice.",
     lambda text: len(re.findall(r"\balpha\b", text.lower())) == 2),
    ("start-result", "Start your answer with 'Result:'.", lambda text: text.strip().startswith("Result:")),
    ("empty-json", "Return an empty JSON object.", lambda text: _json(text) == {}),
    ("no-comma", "Do not use commas.", lambda text: "," not in text),
    ("single-int", "Answer with one integer and nothing else.", lambda text: text.strip().isdigit()),
    ("spanish", "Answer in Spanish with exactly: hola", check_exact("hola")),
    ("json-person", "Return only JSON with keys name and age.", check_json_keys(["name", "age"])),
    ("no-uppercase", "Do not use uppercase letters.", lambda text: text == text.lower()),
    ("one-bang", "Use exactly one exclamation mark.", lambda text: text.count("!") == 1),
    ("csv", "Return exactly a,b,c with no spaces.", check_exact("a,b,c")),
    ("pipes", "Return exactly A|B|C.", check_exact("A|B|C")),
]


def _json(text):
    try:
        return json.loads(text.strip())
    except ValueError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    rows = []
    for name, prompt, check in CASES:
        started = time.monotonic()
        response = request(args.endpoint, {
            "model": args.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": args.seed, "max_tokens": 128,
        }, args.timeout)
        choice = response["choices"][0]
        message = choice.get("message") or {}
        text = message.get("content") or ""
        usage = response.get("usage", {})
        try:
            passed = bool(check(text))
        except Exception:
            passed = False
        rows.append({"id": name, "passed": passed, "finish_reason": choice.get("finish_reason"),
                     "completion_tokens": usage.get("completion_tokens"),
                     "elapsed_seconds": round(time.monotonic() - started, 3), "text": text[:500],
                     "content": message.get("content"), "reasoning_content": message.get("reasoning_content"),
                     "usage": usage})
        print(f"{name} pass={passed}", flush=True)
    total = len(rows)
    summary = {"benchmark": "ifeval_style", "tasks": total,
               "solved": sum(row["passed"] for row in rows),
               "solve_rate_pct": round(100 * sum(row["passed"] for row in rows) / total, 2),
               "tool_error_rate_pct": 0.0,
               "loop_or_cutoff_rate_pct": round(100 * sum(row["finish_reason"] == "length" for row in rows) / total, 2),
               "mean_completion_tokens": round(sum(row["completion_tokens"] or 0 for row in rows) / total, 1),
               "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
