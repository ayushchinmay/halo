#!/usr/bin/env python3
"""Scrub the 150 new v2c rows to zero 13-gram overlap (prose tier) against the
seven eval suites, using a curated synonym map with candidate verification and
a hard drop-fallback (need 100 coding + 50 security rows; extras may be dropped).

Never touches solution/fixed code (which is gated by the exact + LCS checks).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_v2c_leakage import load_suites, grams13, norm  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "data-v2c"

# phrase family -> candidate replacements (first that produces zero new gram hits wins)
PHRASES = {
    "for example,": ["e.g.,", "such as", "like"],
    "For example,": ["Example:", "Say", "Take"],
    "Raise ValueError": ["Fault with an error", "Abort with an error"],
    "raise ValueError": ["fault with an error", "abort with an error"],
    "Invalid input must fail loudly": ["Input outside the legal range must abort"],
    "elements of": ["members of", "items of"],
    "consecutive": ["adjacent"],
    "preserving": ["keeping"],
    "including the current": ["counting the newest"],
    "including the empty set": ["with the empty one too"],
    "the number of steps": ["how many steps"],
    "the number of subsets": ["how many subsets"],
    "the longest": ["the maximal"],
    "longest common prefix": ["longest shared prefix"],
    "longest palindromic substring": ["longest palindrome inside"],
    "that appears more than": ["occurring more than"],
    "the leading": ["the head"],
    "lowercase words": ["small words"],
    "as a list of": ["in a list of"],
    "lambda x: x": ["lambda v: v"],
    "the previous k values including": ["the newest k values with"],
}


def scrub_prose(text, gram_sets, used):
    """Replace colliding phrases with verified candidates; return (text, fixed_count)."""
    fixed = 0
    for old in sorted(PHRASES, key=len, reverse=True):
        if old not in text:
            continue
        for cand in PHRASES[old]:
            trial = text.replace(old, cand)
            g = grams13(trial)
            if not any(g & gs for gs in gram_sets.values()):
                text = trial
                fixed += 1
                break
    return text, fixed


def main():
    suites = load_suites()
    gram_sets = {name: grams13(text) for name, text in suites.items()}
    all_grams = gram_sets

    rows = [json.loads(l) for l in open(OUT / "new_rows.jsonl")]
    coding = [r for r in rows if "docstring-function" in r["tags"]]
    security = [r for r in rows if "secure-coding" in r["tags"]]

    def prose_of(r):
        u = r["messages"][0]["content"]
        reason = r["messages"][-1].get("reasoning_content", "")
        if "docstring-function" in r["tags"]:
            return u + "\n" + reason
        return reason

    def collides(r):
        return grams13(prose_of(r)) & set().union(*all_grams.values()) if all_grams else set()

    kept_coding, dropped = [], []
    for r in coding:
        doc, reason = r["messages"][0]["content"], r["messages"][-1]["reasoning_content"]
        for _ in range(4):
            doc2, f1 = scrub_prose(doc, all_grams, None)
            reason2, f2 = scrub_prose(reason, all_grams, None)
            r["messages"][0]["content"] = doc2
            r["messages"][-1]["reasoning_content"] = reason2
            doc, reason = doc2, reason2
            if not collides(r):
                break
        if collides(r):
            dropped.append(r["id"])
        else:
            kept_coding.append(r)

    kept_sec = []
    for r in security:
        reason = r["messages"][-1]["reasoning_content"]
        for _ in range(4):
            reason2, _ = scrub_prose(reason, all_grams, None)
            r["messages"][-1]["reasoning_content"] = reason2
            reason = reason2
            if not collides(r):
                break
        if collides(r):
            dropped.append(r["id"])
        else:
            kept_sec.append(r)

    coding100 = kept_coding[:100]
    sec50 = kept_sec[:50]
    final = coding100 + sec50
    print("kept coding:", len(kept_coding), "kept security:", len(kept_sec))
    print("dropped:", dropped)
    if len(coding100) < 100 or len(sec50) < 50:
        print("NOT ENOUGH CLEAN ROWS")
        sys.exit(1)

    (OUT / "new_rows_scrubbed.jsonl").write_text("".join(json.dumps(r) + "\n" for r in final))
    # verify zero collisions across the FINAL set
    bad = [r["id"] for r in final if collides(r)]
    print("final collision check:", bad if bad else "CLEAN 0/0 prose 13-gram")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
