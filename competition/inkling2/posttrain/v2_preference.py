"""Build anti-loop preference pairs from the v2 training split.

Chosen is the verified, concise, zero-tool-error trajectory. Rejected is one of:
a tool-error call, a repeated-call loop, a length cutoff before the answer, or a
plain failure/abstention. The pair keeps the same prompt and tool schema, so SMPO
learns the behavioural difference rather than a new task.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from posttrain.common import compact


def _negative(kind: str, chosen: list[dict], tools: list[dict]) -> list[dict]:
    if kind == "fail":
        return [{"role": "assistant", "content": "I could not complete the task.",
                 "reasoning_content": "Stop without changing the repository."}]
    first = next((m for m in chosen if m.get("tool_calls")), None)
    if first is None:
        return [{"role": "assistant", "content": "I could not complete the task."}]
    tool_call = deepcopy(first["tool_calls"][0])
    name = tool_call["function"]["name"]
    args = tool_call["function"]["arguments"]
    if kind == "tool_error":
        broken = {key: value for key, value in args.items() if key != next(iter(args), "")}
        tool_call["function"]["arguments"] = broken
        return [
            {"role": "assistant", "content": "", "tool_calls": [tool_call],
             "reasoning_content": "Try the tool without checking the schema."},
            {"role": "tool", "tool_call_id": tool_call["id"], "name": name,
             "content": compact({"error": "INVALID_ARGUMENTS", "missing": sorted(set(args) - set(broken))})},
            {"role": "assistant", "content": "I stopped."},
        ]
    if kind == "loop":
        looped = deepcopy(tool_call)
        looped["id"] = "loop-1"
        return [
            {"role": "assistant", "content": "", "tool_calls": [looped],
             "reasoning_content": "Repeat the same call."},
            {"role": "tool", "tool_call_id": "loop-1", "name": name,
             "content": compact({"error": "NO_PROGRESS"})},
            {"role": "assistant", "content": "", "tool_calls": [deepcopy(looped)],
             "reasoning_content": "Repeat the same call again."},
            {"role": "tool", "tool_call_id": "loop-1", "name": name,
             "content": compact({"error": "NO_PROGRESS"})},
            {"role": "assistant", "content": "", "tool_calls": [deepcopy(looped)],
             "reasoning_content": "Repeat the same call a third time."},
            {"role": "tool", "tool_call_id": "loop-1", "name": name,
             "content": compact({"error": "NO_PROGRESS"})},
        ]
    # cutoff: keep the prefix, drop the final answer, and end on a tool call
    keep = max(1, len(chosen) // 2)
    prefix = deepcopy(chosen[:keep])
    while prefix and prefix[-1].get("role") != "tool":
        prefix.pop()
    if not prefix:
        prefix = [deepcopy(first)]
    return prefix


def build(records: list[dict]) -> list[dict]:
    pairs = []
    for index, record in enumerate(records):
        messages = record["messages"]
        if len(messages) < 4 or messages[0].get("role") != "system":
            continue
        chosen = messages[2:]
        if not any(message.get("tool_calls") for message in chosen):
            continue
        kind = ("tool_error", "loop", "cutoff", "fail")[index % 4]
        pair = {
            "id": record["id"] + f"-pref-{kind}",
            "prompt": [deepcopy(messages[0]), deepcopy(messages[1])],
            "chosen": deepcopy(chosen),
            "rejected": _negative(kind, chosen, record.get("tools", [])),
            "tools": record.get("tools", []),
            "negative_kind": kind,
        }
        pairs.append(pair)
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    if args.stage.exists():
        raise ValueError(f"refusing to reuse {args.stage}")
    source = json.loads((Path(__file__).resolve().parent.parent / "data-v2" / "receipt.json").read_text())
    records = [json.loads(line) for line in
               (Path(__file__).resolve().parent.parent / "data-v2" / "train.jsonl").read_text().splitlines()
               if line]
    pairs = build(records)
    train = [pair for pair in pairs if int(hashlib.sha256(pair["id"].encode()).hexdigest()[:8], 16) % 10]
    dev = [pair for pair in pairs if pair not in train]
    args.stage.mkdir(parents=True)
    for name, rows in (("train.jsonl", train), ("dev.jsonl", dev)):
        with (args.stage / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    receipt = {
        "schema": 1,
        "train": len(train), "dev": len(dev), "total": len(pairs),
        "negative_kinds": {kind: sum(1 for pair in pairs if pair["negative_kind"] == kind)
                           for kind in ("tool_error", "loop", "cutoff", "fail")},
        "source_train_sha256": source["train_sha256"],
        "train_sha256": hashlib.sha256((args.stage / "train.jsonl").read_bytes()).hexdigest(),
        "dev_sha256": hashlib.sha256((args.stage / "dev.jsonl").read_bytes()).hexdigest(),
        "scope": "SMPO pairs from the v2 training split; chosen is verified/concise/zero-error; rejected is tool_error/loop/cutoff/fail",
    }
    (args.stage / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
