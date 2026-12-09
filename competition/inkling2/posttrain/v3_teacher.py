"""OpenRouter teacher trajectories for fresh v3 multi-file repos.

One structured JSON response per attempt; every accepted trajectory is replayed through
the sandbox tools and must pass the hidden unittest suite. The client ledger uses the
exact `usage.cost` returned by OpenRouter and refuses to cross the hard cap.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request

from coding_eval.runner import SYSTEM_PROMPT
from coding_eval.tools import execute, schemas as coding_schemas
from posttrain import v2_coding
from posttrain.common import Record, assistant_tool_turn, call, tool_turn
from posttrain.v2_render import _run_hidden

MODEL = "deepseek/deepseek-v3.2"
STRONG_MODEL = "qwen/qwen3.8-max-prime"
PRICE = {"prompt": 0.26 / 1_000_000, "completion": 0.38 / 1_000_000}
CAP_USD = 8.00
STOP_USD = 7.65
ROOT = Path(__file__).resolve().parent.parent.parent
OUT = Path("/research/workspace/halo-inkling2-mini/step3-v3/teacher")

TEACHER_SYSTEM = """You are a coding agent working in a small Python repository.
You must return JSON only, shaped exactly:
{"turns":[{"reasoning_content":"short plan","tool_calls":[{"name":"read_file","arguments":{"path":"..."}}]}]}
Rules:
- Use only the tools listed below.
- Use 6 to 10 turns.
- Batch independent reads, greps, or edits into one turn with multiple tool_calls.
- At least one turn must contain two or more parallel tool calls.
- Inspect the repository, apply the smallest repair, run the public checks with `run_tests`, then call `finish`.
- A verified target repair is provided. Every edit must move the current files toward that target; do not invent a different design.
- Do not call a tool with invalid arguments and do not repeat an identical call.
- Keep every reasoning_content under 50 words.
- Do not include hidden tests; they are not available.
Tools: list_dir(path), read_file(path, limit?, offset?), write_file(path, content),
edit_file(path, old_string, new_string), make_dir(path), delete_file(path),
run_tests(path?) where path is the repository root (use no argument), finish(summary).
"""


class Budget:
    def __init__(self):
        self.lock = threading.Lock()
        self.spent = 0.0
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.requests = []

    def reserve(self) -> bool:
        with self.lock:
            return self.spent < STOP_USD

    def add(self, usage: dict, tag: str):
        cost = float(usage.get("cost", 0.0) or 0.0)
        if cost <= 0:
            cost = (int(usage.get("prompt_tokens", 0)) * PRICE["prompt"]
                    + int(usage.get("completion_tokens", 0)) * PRICE["completion"])
        with self.lock:
            self.spent += cost
            self.calls += 1
            self.prompt_tokens += int(usage.get("prompt_tokens", 0))
            self.completion_tokens += int(usage.get("completion_tokens", 0))
            self.requests.append({"tag": tag, "cost": round(cost, 8),
                                  "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                                  "completion_tokens": int(usage.get("completion_tokens", 0))})
            if self.spent > CAP_USD:
                raise RuntimeError(f"OpenRouter cap crossed: ${self.spent:.4f} > ${CAP_USD:.2f}")
            if self.calls % 10 == 0:
                OUT.mkdir(parents=True, exist_ok=True)
                (OUT / "ledger.json").write_text(json.dumps({
                    "model": MODEL, "cap_usd": CAP_USD, "spent_usd": round(self.spent, 8),
                    "calls": self.calls, "prompt_tokens": self.prompt_tokens,
                    "completion_tokens": self.completion_tokens,
                    "requests": self.requests[-40:],
                }, indent=2) + "\n")


def _request(payload: dict, budget: Budget, tag: str) -> dict:
    if not budget.reserve():
        raise RuntimeError("budget stop reached")
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "HTTP-Referer": "https://whitecircle.local", "X-Title": "halo-v3-teacher"},
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                body = json.load(response)
            budget.add(body.get("usage", {}), tag)
            return body
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise
        except (TimeoutError, urllib.error.URLError):
            if attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("request retries exhausted")


def _repo_files(case: v2_coding.RepoCase) -> str:
    return "\n\n".join(f"### {name}\n```python\n{text}```" for name, text in case.files.items())


def _parse(body: dict) -> dict:
    content = body["choices"][0]["message"].get("content")
    if not isinstance(content, str):
        raise ValueError("missing content")
    data = json.loads(content)
    turns = data.get("turns")
    if not isinstance(turns, list) or not 2 <= len(turns) <= 12:
        raise ValueError("turns must be 2-12")
    for turn in turns:
        if not isinstance(turn.get("tool_calls"), list) or not turn["tool_calls"]:
            raise ValueError("empty tool_calls")
        if len(turn["tool_calls"]) > 6:
            raise ValueError("more than six calls in a turn")
        reasoning = turn.get("reasoning_content", "")
        if not isinstance(reasoning, str) or len(reasoning.split()) > 250:
            raise ValueError("reasoning too long")
        for item in turn["tool_calls"]:
            if not isinstance(item.get("name"), str) or not isinstance(item.get("arguments"), dict):
                raise ValueError("bad tool call")
    if not any(len(turn["tool_calls"]) >= 2 for turn in turns):
        raise ValueError("no parallel tool-call turn")
    if not any(item["name"] == "finish" for turn in turns for item in turn["tool_calls"]):
        raise ValueError("missing finish")
    return data


def _attempt(case: v2_coding.RepoCase, budget: Budget, feedback: str = "",
             model: str = MODEL) -> tuple[Record | None, str]:
    root = Path(tempfile.mkdtemp(prefix=f"v3-{case.id}-"))
    try:
        repo = root / "repo"
        repo.mkdir()
        for name, text in case.files.items():
            path = repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        pre_code, pre_out = _run_hidden(repo, case.hidden)
        if pre_code == 0:
            return None, "hidden tests already pass before repair"
        prompt = (f"Repair this repository.\n\nTask:\n{case.prompt}\n\nCurrent files:\n{_repo_files(case)}")
        prompt += "\n\nVerified target repair (use these exact file contents):\n"
        prompt += "\n\n".join(f"### {name}\n```python\n{text}```" for name, text in case.solution.items())
        if feedback:
            prompt += f"\n\nPrevious attempt failed; fix it. Feedback:\n{feedback[-2500:]}"
        body = _request({
            "model": model,
            "messages": [{"role": "system", "content": TEACHER_SYSTEM},
                         {"role": "user", "content": prompt}],
            "temperature": 0.65, "max_tokens": 4096,
            "response_format": {"type": "json_object"},
        }, budget, f"{case.id}:{model}")
        data = _parse(body)
        messages = [{"role": "system", "content": SYSTEM_PROMPT + " Keep reasoning under 50 words."},
                    {"role": "user", "content": case.prompt}]
        tool_errors = 0
        total_calls = 0
        for turn_index, turn in enumerate(data["turns"]):
            calls = []
            for call_index, item in enumerate(turn["tool_calls"]):
                total_calls += 1
                if total_calls > 40:
                    return None, "too many tool calls"
                calls.append(call(f"t{turn_index:02d}{call_index:02d}", item["name"], item["arguments"]))
            messages.append(assistant_tool_turn(calls, ""))
            messages[-1]["reasoning_content"] = turn.get("reasoning_content", "")[:1200]
            for item in calls:
                try:
                    observation = execute(repo, item["function"]["name"], item["function"]["arguments"]).observation
                except Exception as exc:
                    tool_errors += 1
                    return None, f"tool exception {type(exc).__name__}: {exc}"[:500]
                if isinstance(observation, dict) and observation.get("error"):
                    tool_errors += 1
                    return None, f"tool error from {item['function']['name']}: {observation['error']}"[:500]
                messages.append(tool_turn(item["id"], observation, item["function"]["name"]))
        post_code, post_out = _run_hidden(repo, case.hidden)
        if post_code != 0:
            return None, "hidden tests failed:\n" + post_out[-1800:]
        return Record("v3-teacher-" + case.id, "coding", case.domain, messages, coding_schemas(),
                      tags=("teacher", "parallel-tools", "multi-file", "hidden-tests", "solution-guided",
                            f"teacher-model-{model}", f"variant-{case.variant}")), ""
    finally:
        shutil.rmtree(root, ignore_errors=True)


def generate(target: int = 435, workers: int = 12) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    budget = Budget()
    cases = __import__("posttrain.v3_tasks", fromlist=["teacher_cases"]).teacher_cases()
    accepted: list[Record] = []
    rejected: list[dict] = []
    lock = threading.Lock()

    def run_pass(pending: list[v2_coding.RepoCase], model: str, label: str) -> list[v2_coding.RepoCase]:
        hard_rejects = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_attempt, case, budget, "", model): case for case in pending}
            for future in as_completed(futures):
                case = futures[future]
                try:
                    record, reason = future.result()
                except Exception as exc:
                    record, reason = None, f"{type(exc).__name__}: {exc}"
                with lock:
                    if record is not None and len(accepted) < target:
                        accepted.append(record)
                    else:
                        hard_rejects.append(case)
                        rejected.append({"id": case.id, "reason": reason, "model": model, "pass": label})
                    if len(accepted) % 20 == 0 or len(accepted) == target:
                        (OUT / "teacher.jsonl").write_text(
                            "\n".join(json.dumps({"id": r.id, "track": r.track, "domain": r.domain,
                                                  "messages": r.messages, "tools": r.tools,
                                                  "tags": list(r.tags)}, sort_keys=True) for r in accepted) + "\n")
                    if len(accepted) >= target:
                        for item in futures:
                            item.cancel()
        return hard_rejects

    pass1_rejects = run_pass(cases, MODEL, "deepseek-first")
    models_used = {MODEL: sum(1 for r in rejected if r.get("model") == MODEL)}
    if len(accepted) < target and budget.reserve():
        pass2_rejects = run_pass(pass1_rejects, STRONG_MODEL, "strong-fallback")
        models_used[STRONG_MODEL] = sum(1 for r in rejected if r.get("model") == STRONG_MODEL)
    else:
        pass2_rejects = []
    (OUT / "rejected.json").write_text(json.dumps(rejected, indent=2) + "\n")
    (OUT / "ledger.json").write_text(json.dumps({
        "models": models_used, "first_pass_model": MODEL, "fallback_model": STRONG_MODEL,
        "cap_usd": CAP_USD, "spent_usd": round(budget.spent, 8),
        "calls": budget.calls, "prompt_tokens": budget.prompt_tokens,
        "completion_tokens": budget.completion_tokens, "accepted": len(accepted),
        "unresolved_rejects": len(pass2_rejects), "requests": budget.requests,
    }, indent=2) + "\n")
    return {"accepted": len(accepted), "spent_usd": budget.spent, "calls": budget.calls,
            "rejected": len(rejected), "unresolved_rejects": len(pass2_rejects)}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=435)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(generate(args.target, args.workers), indent=2))
