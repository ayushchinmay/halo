"""Second-pass teacher on hard deepseek rejects, using qwen/qwen3.8-max-prime."""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from posttrain import v3_teacher, v3_tasks

OUT = Path("/research/workspace/halo-inkling2-mini/step3-v3/teacher")
LOCK = threading.Lock()


def main(limit: int = 80, target: int = 60, workers: int = 6) -> int:
    rejected = json.loads((OUT / "rejected.json").read_text())
    rejected = [r for r in rejected if r.get("pass") == "deepseek-first"][:limit]
    cases = {case.id: case for case in v3_tasks.teacher_cases()}
    budget = v3_teacher.Budget()
    accepted, attempted = [], []

    def work(item):
        case = cases.get(item["id"])
        if case is None:
            return item, None, "case not found"
        try:
            record, reason = v3_teacher._attempt(case, budget, "", v3_teacher.STRONG_MODEL)
            return item, record, reason
        except Exception as exc:
            return item, None, f"{type(exc).__name__}: {exc}"[:500]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(work, item): item for item in rejected}
        for future in as_completed(futures):
            item, record, reason = future.result()
            with LOCK:
                attempted.append({"id": item["id"], "reason": reason})
                if record is not None and len(accepted) < target:
                    accepted.append(record)
                if len(accepted) >= target:
                    for pending in futures:
                        pending.cancel()
                if len(accepted) % 10 == 0 or len(accepted) == target:
                    (OUT / "teacher_strong.jsonl").write_text(
                        "\n".join(json.dumps({"id": r.id, "track": r.track, "domain": r.domain,
                                              "messages": r.messages, "tools": r.tools,
                                              "tags": list(r.tags)}, sort_keys=True) for r in accepted) + "\n")
    (OUT / "strong_rejected.json").write_text(json.dumps(attempted, indent=2) + "\n")
    (OUT / "strong_ledger.json").write_text(json.dumps({
        "model": v3_teacher.STRONG_MODEL, "attempted": len(attempted), "accepted": len(accepted),
        "spent_usd": round(budget.spent, 8), "calls": budget.calls,
        "prompt_tokens": budget.prompt_tokens, "completion_tokens": budget.completion_tokens,
        "requests": budget.requests,
    }, indent=2) + "\n")
    print(json.dumps({"attempted": len(attempted), "accepted": len(accepted),
                      "spent_usd": budget.spent, "calls": budget.calls}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
