"""Build anti-loop final-turn preference pairs from the v2 training split.

SMPO accepts only an assistant continuation after the prompt, so the prompt carries the
verified tool trajectory and the pair competes the final assistant turn: a concise,
verified completion versus a failure/loop/cutoff/tool-error termination.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys


REJECTED = {
    "tool_error": "The tool returned an error, so I stopped.",
    "loop": "I will keep trying the same action until it works.",
    "cutoff": "I need more time to finish; I am still working.",
    "fail": "I could not complete the task.",
}


def build(records: list[dict]) -> list[dict]:
    pairs = []
    for index, record in enumerate(records):
        messages = record["messages"]
        if len(messages) < 4 or messages[0].get("role") != "system":
            continue
        final_index = None
        for position in range(len(messages) - 1, 1, -1):
            message = messages[position]
            if message.get("role") == "assistant" and isinstance(message.get("content"), str) \
                    and message["content"].strip() and not message.get("tool_calls"):
                final_index = position
                break
        if final_index is None:
            continue
        kind = ("tool_error", "loop", "cutoff", "fail")[index % 4]
        prompt = deepcopy(messages[:2])
        pair = {
            "id": record["id"] + f"-pref-{kind}",
            "prompt": prompt,
            "chosen": [deepcopy(messages[final_index])],
            "rejected": [{"role": "assistant", "content": REJECTED[kind],
                          "reasoning_content": "Stop without verifying the requested result."}],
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
    root = Path(__file__).resolve().parent.parent
    source = json.loads((root / "data-v2" / "receipt.json").read_text())
    records = [json.loads(line) for line in
               (root / "data-v2" / "train.jsonl").read_text().splitlines() if line]
    pairs = build(records)
    train = [pair for pair in pairs if int(hashlib.sha256(pair["id"].encode()).hexdigest()[:8], 16) % 10]
    dev = [pair for pair in pairs if pair not in train]
    args.stage.mkdir(parents=True)
    for name, rows in (("train.jsonl", train), ("dev.jsonl", dev)):
        with (args.stage / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    receipt = {
        "schema": 2,
        "train": len(train), "dev": len(dev), "total": len(pairs),
        "negative_kinds": {kind: sum(1 for pair in pairs if pair["negative_kind"] == kind)
                           for kind in ("tool_error", "loop", "cutoff", "fail")},
        "source_train_sha256": source["train_sha256"],
        "train_sha256": hashlib.sha256((args.stage / "train.jsonl").read_bytes()).hexdigest(),
        "dev_sha256": hashlib.sha256((args.stage / "dev.jsonl").read_bytes()).hexdigest(),
        "scope": "SMPO final-turn pairs; prompt carries the verified trajectory; chosen is the verified concise final turn; rejected is a failure/loop/cutoff/tool-error termination",
    }
    (args.stage / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
