#!/usr/bin/env python3
"""Official IFBench/Multi-IF scoring with ifbench.instructions_registry."""

import argparse
import ast
import json
import re
import urllib.request
from pathlib import Path

from ifbench import instructions_registry
import evaluation_lib

DATA = Path(__file__).resolve().parent / "public_ood"


def post(url, payload, timeout=240):
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def strip_reasoning(text):
    text = text or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    text = re.sub(r"<\|begin_of_thought\|>.*?<\|end_of_thought\|>", "", text, flags=re.S | re.I)
    return text.strip()


def chat(endpoint, model, messages, temperature, max_tokens, timeout):
    response = post(endpoint + "/chat/completions", {
        "model": model, "messages": messages, "temperature": temperature,
        "seed": 37, "max_tokens": max_tokens,
    }, timeout)
    choice = response["choices"][0]
    message = choice.get("message") or {}
    output = {
        "content": message.get("content"),
        "reasoning_content": message.get("reasoning_content"),
        "finish_reason": choice.get("finish_reason"),
        "usage": response.get("usage"),
    }
    if output["reasoning_content"] is None:
        output["reasoning_content"] = message.get("reasoning")
    content = output["content"]
    if not content:
        content = strip_reasoning(message.get("reasoning") or message.get("reasoning_content") or "")
    return strip_reasoning(content), output


def as_list(value):
    if isinstance(value, list):
        return value
    try:
        return ast.literal_eval(value)
    except Exception:
        return []


def as_kwargs(value):
    values = as_list(value)
    return [ast.literal_eval(item) if isinstance(item, str) else item for item in values]


def eval_rows(rows, answers, prompt_key="prompt"):
    examples = []
    for row in rows:
        examples.append(evaluation_lib.InputExample(
            key=row.get("key", ""),
            instruction_id_list=as_list(row["instruction_id_list"]),
            prompt=row[prompt_key],
            kwargs=as_kwargs(row["kwargs"]),
        ))
    prompt_to_response = {e.prompt: a for e, a in zip(examples, answers)}
    strict = [evaluation_lib.test_instruction_following_strict(e, prompt_to_response) for e in examples]
    loose = [evaluation_lib.test_instruction_following_loose(e, prompt_to_response) for e in examples]
    return {
        "strict_prompt_pct": round(100 * sum(o.follow_all_instructions for o in strict) / len(strict), 2),
        "loose_prompt_pct": round(100 * sum(o.follow_all_instructions for o in loose) / len(loose), 2),
        "instruction_strict_pct": round(100 * sum(sum(o.follow_instruction_list) / len(o.follow_instruction_list)
                                                 for o in strict) / len(strict), 2),
        "rows": [{"strict": a.follow_all_instructions, "loose": b.follow_all_instructions}
                 for a, b in zip(strict, loose)],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--suite", default="ifbench_test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    outputs = []
    if args.suite == "ifbench_test":
        rows = [json.loads(x) for x in (DATA / "ifbench_test.jsonl").read_text().splitlines() if x][:args.limit]
        answers, cutoffs = [], 0
        for row in rows:
            answer, output = chat(args.endpoint, args.model,
                                  [{"role": "user", "content": row["prompt"]}],
                                  args.temperature, args.max_tokens, 240)
            answers.append(answer)
            outputs.append(output)
            cutoffs += int(output["finish_reason"] == "length")
        report = eval_rows(rows, answers)
    elif args.suite == "ifbench_multi":
        rows = [json.loads(x) for x in (DATA / "ifbench_multi.jsonl").read_text().splitlines() if x][:args.limit]
        answers, cutoffs = [], 0
        for row in rows:
            messages = list(row.get("messages") or [])
            if messages and messages[-1].get("role") == "assistant":
                messages = messages[:-1]
            answer, output = chat(args.endpoint, args.model, messages or [{"role": "user", "content": row["prompt"]}],
                                  args.temperature, args.max_tokens, 240)
            answers.append(answer)
            outputs.append(output)
            cutoffs += int(output["finish_reason"] == "length")
        report = eval_rows(rows, answers)
    elif args.suite == "multi_if":
        rows = [json.loads(x) for x in (DATA / "multi_if.jsonl").read_text().splitlines() if x][:args.limit]
        reports = []
        for row in rows:
            history = []
            turns = []
            for turn in (1, 2, 3):
                prompt = row.get(f"turn_{turn}_prompt")
                try:
                    prompt = json.loads(prompt)["content"] if isinstance(prompt, str) else prompt.get("content")
                except Exception:
                    pass
                history.append({"role": "user", "content": str(prompt)})
                answer, output = chat(args.endpoint, args.model, history, args.temperature, args.max_tokens, 240)
                history.append({"role": "assistant", "content": answer})
                turn_rows = [{"key": f"{row.get('key')}:t{turn}",
                              "instruction_id_list": row[f"turn_{turn}_instruction_id_list"],
                              "prompt": str(prompt), "kwargs": row[f"turn_{turn}_kwargs"]}]
                turns.append({**eval_rows(turn_rows, [answer]), **output})
            reports.append({"key": row.get("key"), "turns": turns, **output,
                            "conversation_strict": all(t["strict_prompt_pct"] == 100 for t in turns),
                            "conversation_loose": all(t["loose_prompt_pct"] == 100 for t in turns)})
        report = {"conversation_strict_pct": round(100 * sum(r["conversation_strict"] for r in reports) / len(reports), 2),
                  "conversation_loose_pct": round(100 * sum(r["conversation_loose"] for r in reports) / len(reports), 2),
                  "turn_strict_pct": [round(100 * sum(r["turns"][i]["strict_prompt_pct"] == 100 for r in reports) / len(reports), 2)
                                      for i in range(3)],
                  "turn_loose_pct": [round(100 * sum(r["turns"][i]["loose_prompt_pct"] == 100 for r in reports) / len(reports), 2)
                                     for i in range(3)],
                  "rows": reports}
    else:
        raise SystemExit(f"unsupported suite: {args.suite}")
    if args.suite != "multi_if":
        for scored_row, output in zip(report["rows"], outputs):
            scored_row.update(output)
    report.update({"suite": args.suite, "model": args.model, "temperature": args.temperature,
                   "limit": args.limit, "max_tokens": args.max_tokens, "official": True,
                   "checker": "ifbench.instructions_registry", "cutoff_count": cutoffs if args.suite != "multi_if" else "?"})
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
