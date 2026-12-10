#!/usr/bin/env python3
"""Zero-leakage audit: data-a1 + data-v2 vs MBPP+ /378 and Basic Security /100.

Exact match = normalized full-message equality; 13-gram = lowercase word
shingles (13 consecutive [a-z0-9_]+ tokens). Any colliding task is flagged
and must be excluded before scoring. Method identical to the canonical
v2b leakage audit (runs/v2b_leakage_audit.json).
"""
import json
import pickle
import re
import sys

ROOT = "/research/workspace/halo-inkling2-mini/phase4"
TRAIN = "/research/whitecircle/Project1/halo-private/competition/inkling2"


def norm(text):
    return " ".join((text or "").lower().split())


def grams(text):
    ts = re.findall(r"[a-z0-9_]+", (text or "").lower())
    return {" ".join(ts[i:i + 13]) for i in range(max(0, len(ts) - 12))}


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def train_texts():
    """All message texts from data-a1 + data-v2 (train + dev)."""
    texts = []
    for d in ("data-a1", "data-v2"):
        for split in ("train", "dev"):
            for row in load_jsonl("%s/%s/%s.jsonl" % (TRAIN, d, split)):
                for m in row.get("messages") or []:
                    if isinstance(m.get("content"), str):
                        texts.append(m["content"])
    return texts


def suite_texts():
    with open("%s/mbpp_plus_378.pkl" % ROOT, "rb") as f:
        problems = pickle.load(f)
    mbpp = {tid: [p["prompt"]] for tid, p in problems.items()}
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_basic_security", ROOT + "/eval_basic_security.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tasks = mod.build_all_tasks()
    sec = {}
    for t in tasks["injection"] + tasks["secure_coding"]:
        texts = [t["prompt"]]
        if t["kind"] == "secure_coding":
            texts.append(t["prompt"] + "\n\n" + t["vulnerable_code"])
        sec[t["task_id"]] = texts
    return {"MBPP+/378": mbpp, "BasicSecurity/100": sec}


def main():
    train = [norm(t) for t in train_texts() if norm(t)]
    print("train messages:", len(train))
    tr_exact = set(train)
    tr_grams = set().union(*(grams(t) for t in train))
    print("train 13-grams:", len(tr_grams))

    suites = suite_texts()
    out = {"method": "exact normalized message match + 13-gram word shingles",
           "train": {"data-a1": "66 train + 22 dev rows", "data-v2": "510 train + 134 dev rows"},
           "suites": {}}
    total_collisions = 0
    for suite, tasks in suites.items():
        exact_tasks = []
        gram_tasks = []
        for tid, texts in tasks.items():
            ex = gr = 0
            for t in texts:
                nt = norm(t)
                if nt and nt in tr_exact:
                    ex += 1
                hits = grams(t) & tr_grams
                if hits:
                    gr += len(hits)
            if ex:
                exact_tasks.append(tid)
            if gr:
                gram_tasks.append({"task": tid, "hits": gr})
        out["suites"][suite] = {
            "tasks": len(tasks), "exact_collisions": len(exact_tasks),
            "exact_tasks": exact_tasks,
            "gram_collisions": len(gram_tasks),
            "gram_tasks": gram_tasks[:10],
        }
        total_collisions += len(exact_tasks) + len(gram_tasks)
        print("%s: tasks=%d exact=%d gram=%d" % (suite, len(tasks), len(exact_tasks), len(gram_tasks)),
              flush=True)

    with open("%s/expanded_eval_leakage.json" % ROOT, "w") as f:
        f.write(json.dumps(out, indent=1) + "\n")
    if total_collisions == 0:
        print("LEAKAGE_ZERO 0/0 confirmed for MBPP+/378 and BasicSecurity/100")
        sys.exit(0)
    print("LEAKAGE_FOUND total colliding tasks=%d -- exclude before scoring" % total_collisions)
    sys.exit(1)


if __name__ == "__main__":
    main()
