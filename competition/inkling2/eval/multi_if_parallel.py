#!/usr/bin/env python3
"""Official Multi-IF (/50) with 3 turns per conversation, 5 conversations in parallel.

Per-conversation turn order is strictly sequential; only independent conversations overlap.
Scoring is the official `ifbench.instructions_registry` path from official_ifbench_eval.py.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from official_ifbench_eval import chat, eval_rows  # noqa: E402

DATA = Path(__file__).resolve().parent / "public_ood"


def run_row(row, endpoint, model, temperature, max_tokens):
    history, turns = [], []
    last_output = {}
    for turn in (1, 2, 3):
        prompt = row.get(f"turn_{turn}_prompt")
        try:
            prompt = json.loads(prompt)["content"] if isinstance(prompt, str) else prompt.get("content")
        except Exception:
            pass
        history.append({"role": "user", "content": str(prompt)})
        answer, output = chat(endpoint, model, history, temperature, max_tokens, 240)
        history.append({"role": "assistant", "content": answer})
        last_output = output
        turn_rows = [{
            "key": f"{row.get('key')}:t{turn}",
            "instruction_id_list": row[f"turn_{turn}_instruction_id_list"],
            "prompt": str(prompt),
            "kwargs": row[f"turn_{turn}_kwargs"],
        }]
        turns.append({**eval_rows(turn_rows, [answer]), **output})
    return {
        "key": row.get("key"),
        "turns": turns,
        **last_output,
        "conversation_strict": all(t["strict_prompt_pct"] == 100 for t in turns),
        "conversation_loose": all(t["loose_prompt_pct"] == 100 for t in turns),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    rows = [json.loads(x) for x in (DATA / "multi_if.jsonl").read_text().splitlines() if x][:args.limit]
    print(f"multi_if rows={len(rows)} workers={args.workers}", flush=True)
    reports, errors = [None] * len(rows), []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_row, row, args.endpoint, args.model, args.temperature, args.max_tokens): i
                for i, row in enumerate(rows)}
        for done, fut in enumerate(as_completed(futs), 1):
            i = futs[fut]
            try:
                reports[i] = fut.result()
            except Exception as exc:
                errors.append({"key": rows[i].get("key"), "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
                print("row ERR", rows[i].get("key"), type(exc).__name__, str(exc)[:120], flush=True)
            if done % 10 == 0:
                print(f"multi_if {done}/{len(rows)}", flush=True)

    ok = [r for r in reports if r]
    report = {
        "conversation_strict_pct": round(100 * sum(r["conversation_strict"] for r in ok) / len(ok), 2) if ok else None,
        "conversation_loose_pct": round(100 * sum(r["conversation_loose"] for r in ok) / len(ok), 2) if ok else None,
        "turn_strict_pct": [round(100 * sum(r["turns"][i]["strict_prompt_pct"] == 100 for r in ok) / len(ok), 2)
                            for i in range(3)] if ok else None,
        "turn_loose_pct": [round(100 * sum(r["turns"][i]["loose_prompt_pct"] == 100 for r in ok) / len(ok), 2)
                           for i in range(3)] if ok else None,
        "rows": ok,
        "errors": errors,
    }
    report.update({"suite": "multi_if", "model": args.model, "temperature": args.temperature,
                   "limit": args.limit, "max_tokens": args.max_tokens, "official": True,
                   "checker": "ifbench.instructions_registry", "parallel_conversations": args.workers,
                   "complete": len(ok) == len(rows)})
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "errors")}, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
