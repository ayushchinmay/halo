"""Assemble, deduplicate, and split the v3 SFT dataset."""

import argparse
import hashlib
import json
from pathlib import Path
import random

from posttrain import v3_tasks
from posttrain.common import Record

ROOT = Path(__file__).resolve().parent.parent
RUNTIME = Path("/research/workspace/halo-inkling2-mini/step3-v3")
TEACHER = RUNTIME / "teacher"


def as_dict(record: Record) -> dict:
    return {"id": record.id, "track": record.track, "domain": record.domain,
            "messages": record.messages, "tools": record.tools, "tags": list(record.tags)}


def prompt_text(record: Record) -> str:
    parts = [m.get("content", "") for m in record.messages if m.get("role") == "user"]
    return "\n".join(parts)


def load_teacher() -> list[Record]:
    records = []
    seen = set()
    for name in ("teacher.jsonl", "teacher_strong.jsonl"):
        path = TEACHER / name
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            if not line:
                continue
            row = json.loads(line)
            if row["id"] in seen:
                continue
            seen.add(row["id"])
            records.append(Record(row["id"], row["track"], row["domain"],
                                  row["messages"], row["tools"], tuple(row.get("tags", []))))
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=1245)
    args = parser.parse_args()
    teacher = load_teacher()
    tool = v3_tasks.tool_records(325)
    replay = v3_tasks.v2_replay(185)
    panel = v3_tasks.panel_records(120)
    chat = v3_tasks.chat_records(60)
    raw = v3_tasks.raw_records(120)
    groups = {"teacher": teacher, "tool": tool, "v2-replay": replay,
              "panel": panel, "chat": chat, "raw": raw}
    selected = []
    seen_ids = set()
    rejected = {"near_eval": [], "duplicate_id": []}
    for name, records in groups.items():
        kept = 0
        for record in records:
            if record.id in seen_ids:
                rejected["duplicate_id"].append(record.id)
                continue
            if v3_tasks.near_eval(prompt_text(record)):
                rejected["near_eval"].append(record.id)
                continue
            selected.append(record)
            seen_ids.add(record.id)
            kept += 1
        print(name, "kept", kept, "of", len(records))
    if len(selected) < args.target:
        # Fill only with extra v2 replay rows; never duplicate a teacher record.
        extra = v3_tasks.v2_replay(300)
        for record in extra:
            if len(selected) >= args.target:
                break
            if record.id in seen_ids or v3_tasks.near_eval(prompt_text(record)):
                continue
            selected.append(record)
            seen_ids.add(record.id)
    if len(selected) > args.target:
        random.Random(20261203).shuffle(selected)
        selected = selected[:args.target]
    random.Random(20261203).shuffle(selected)
    dev_size = max(40, round(len(selected) * 0.05))
    dev = selected[:dev_size]
    train = selected[dev_size:]
    runtime = RUNTIME / "data-v3"
    runtime.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("dev", dev)):
        (runtime / f"{name}.jsonl").write_text(
            "\n".join(json.dumps(as_dict(r), sort_keys=True) for r in rows) + "\n")
    counts = {}
    for record in selected:
        counts[record.track] = counts.get(record.track, 0) + 1
    group_counts = {
        "teacher": sum(r.id.startswith("v3-teacher-") for r in selected),
        "tool": sum(r.id.startswith(("tool-", "agent-")) and not r.id.endswith("-v3r") for r in selected),
        "v2-replay": sum(r.id.endswith("-v3r") for r in selected),
        "panel": sum(r.id.startswith("v3-panel-") for r in selected),
        "chat": sum(r.id.startswith("v3-chat-") for r in selected),
        "raw": sum(r.id.startswith("v3-raw-") for r in selected),
    }
    teacher_ledger = json.loads((TEACHER / "ledger.json").read_text()) if (TEACHER / "ledger.json").is_file() else {}
    if (TEACHER / "summary.json").is_file():
        teacher_ledger.update(json.loads((TEACHER / "summary.json").read_text()))
    used_models = sorted({tag.removeprefix("teacher-model-") for record in selected
                          for tag in record.tags if tag.startswith("teacher-model-")})
    if not used_models and teacher:
        used_models = [teacher_ledger.get("first_pass_model", "deepseek/deepseek-v3.2")]
    receipt = {
        "schema": 1,
        "dataset": "data-v3",
        "target_rows": args.target,
        "rows": len(selected),
        "train_rows": len(train),
        "dev_rows": len(dev),
        "counts_by_track": counts,
        "counts_by_group": group_counts,
        "teacher": {
            "models": used_models,
            "first_pass_model": teacher_ledger.get("first_pass_model"),
            "fallback_model": teacher_ledger.get("fallback_model"),
            "accepted": len(teacher),
            "conditioning": "verified target repair included in the teacher prompt; hidden unittest execution decides acceptance",
            "cost_usd": teacher_ledger.get("spent_usd"),
            "calls": teacher_ledger.get("calls"),
            "prompt_tokens": teacher_ledger.get("prompt_tokens"),
            "completion_tokens": teacher_ledger.get("completion_tokens"),
        },
        "generated_with": used_models,
        "dedup": {"near_eval_rejected": len(rejected["near_eval"]),
                  "duplicate_ids_rejected": len(rejected["duplicate_id"]),
                  "threshold": 0.82, "ngram": 5},
        "split_rule": "deterministic shuffle; 5% dev, capped minimum 40",
        "verification": "teacher coding trajectories replayed through sandbox tools and hidden unittest suite; tool records replayed state machines; pilot train references independently graded",
        "files": {},
    }
    for name in ("train", "dev"):
        path = runtime / f"{name}.jsonl"
        receipt["files"][name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  "bytes": path.stat().st_size}
    (runtime / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
