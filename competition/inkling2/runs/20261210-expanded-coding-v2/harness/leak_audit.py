#!/usr/bin/env python3
"""Zero-leakage audit: data-a1 + data-v2 (train + dev) vs CRUXEval-O/I (800+800)
and BigCodeBench-Hard Instruct (148).

Method identical to the canonical v2b / expanded-eval audits:
  * exact match  = normalized (lowercase, whitespace-collapsed) full-message equality
  * 13-gram      = lowercase word shingles of 13 consecutive [a-z0-9_]+ tokens

A task is excluded from scoring if either test collides.
"""
import json
import re
import sys

TRAIN_DIR = "/research/whitecircle/Project1/halo-private/competition/inkling2"
BUNDLE = "/research/work/expanded-coding-v2/bundle"
OUT = "/research/work/expanded-coding-v2/leakage_audit.json"


def norm(text):
    return " ".join((text or "").lower().split())


def grams(text):
    ts = re.findall(r"[a-z0-9_]+", (text or "").lower())
    return {" ".join(ts[i:i + 13]) for i in range(max(0, len(ts) - 12))}


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def train_texts(include_dev=True):
    texts = []
    for d in ("data-a1", "data-v2"):
        splits = ("train", "dev") if include_dev else ("train",)
        for split in splits:
            for row in load_jsonl("%s/%s/%s.jsonl" % (TRAIN_DIR, d, split)):
                for m in row.get("messages") or []:
                    if isinstance(m.get("content"), str):
                        texts.append(m["content"])
                for t in row.get("tools") or []:
                    texts.append(json.dumps(t))
    return texts


def main():
    train = [norm(t) for t in train_texts() if norm(t)]
    tr_exact = set(train)
    tr_grams = set().union(*(grams(t) for t in train))
    print("train messages: %d, exact set: %d, 13-grams: %d" % (len(train), len(tr_exact), len(tr_grams)))

    out = {"method": "exact normalized message match + 13-gram word shingles",
           "train": {"files": ["data-a1/train+dev (88 rows)", "data-v2/train+dev (644 rows)"],
                     "messages": len(train), "grams": len(tr_grams)},
           "suites": {}}
    total = 0
    for suite in ("cruxeval_o", "cruxeval_i", "bcb_hard"):
        tasks = load_jsonl("%s/%s.jsonl" % (BUNDLE, suite))
        exact, gram = [], []
        for t in tasks:
            texts = [t["prompt"]]
            if suite == "bcb_hard":
                texts.append(t["code_prompt"] + "\n" + t["test"])
            ex = hits = 0
            for txt in texts:
                nt = norm(txt)
                if nt and nt in tr_exact:
                    ex += 1
                hits += len(grams(txt) & tr_grams)
            if ex:
                exact.append(t["task_id"])
            if hits:
                gram.append({"task": t["task_id"], "hits": hits})
        out["suites"][suite] = {"tasks": len(tasks), "exact_collisions": len(exact),
                                "exact_tasks": exact, "gram_collisions": len(gram),
                                "gram_tasks": gram[:20]}
        total += len(exact) + len(gram)
        print("%-12s tasks=%d exact=%d gram=%d" % (suite, len(tasks), len(exact), len(gram)), flush=True)

    with open(OUT, "w") as f:
        f.write(json.dumps(out, indent=1) + "\n")
    print("LEAKAGE_%s total colliding tasks=%d" % ("ZERO" if total == 0 else "FOUND", total))
    return 0 if total == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
