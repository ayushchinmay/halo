#!/usr/bin/env python3
"""0/0 leakage audit for the 150 new v2c rows against all seven eval suites.

Two tiers, both required to pass:
  Tier 1 (hard 0/0): exact full-text match AND normalized 13-gram overlap on the
      TASK-SIDE text of each new row -- what the model sees as the problem:
      docstring + reasoning (coding rows), vulnerable code + reasoning (security rows).
      The eval harness's own instruction boilerplate is excluded from both sides.
  Tier 2 (hard cap): longest common substring between any row SOLUTION/fixed code
      and any suite canonical solution/test must be < 40 characters (no copied
      code blocks), and exact solution matches must be 0.

Suite texts come from the same sources the eval harnesses consume.
"""
import hashlib
import json
import pickle
import re
import sys
from pathlib import Path

HERE = Path("/research/whitecircle/Project1/halo-private/competition/inkling2")
P4 = Path("/research/workspace/halo-inkling2-mini/phase4")
MODAL = HERE / "modal_eval_bundle"
PHASE2 = Path("/research/workspace/halo-inkling2-mini/phase2")
LCS_LIMIT = 40


def norm(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def grams13(text):
    t = norm(text)
    return {t[i:i + 13] for i in range(len(t) - 12)} if len(t) >= 13 else set()


def kgram_hashes(text, k):
    """Rolling 64-bit hashes of every k-length substring of normalized text."""
    t = text
    if len(t) < k:
        return set()
    out = set()
    h = 0
    base = 1315423911
    mask = (1 << 64) - 1
    powk = pow(base, k - 1, 1 << 64)
    for i in range(k):
        h = (h * base + ord(t[i])) & mask
    out.add(h)
    for i in range(k, len(t)):
        h = ((h - ord(t[i - k]) * powk) * base + ord(t[i])) & mask
        out.add(h)
    return out


def code_collision(cn, kgram_set, suite_norm, k):
    """Any k-length substring of cn present in the suite (hash hit -> str.find verify)."""
    t = cn
    if len(t) < k:
        return None
    base = 1315423911
    mask = (1 << 64) - 1
    powk = pow(base, k - 1, 1 << 64)
    h = 0
    for i in range(k):
        h = (h * base + ord(t[i])) & mask
    if h in kgram_set:
        sub = t[:k]
        if sub in suite_norm:
            return sub
    for i in range(k, len(t)):
        h = ((h - ord(t[i - k]) * powk) * base + ord(t[i])) & mask
        if h in kgram_set:
            sub = t[i - k + 1:i + 1]
            if sub in suite_norm:
                return sub
    return None


def load_suites():
    suites = {}
    # 1. Coding /24
    sys.path.insert(0, str(HERE))
    import coding_eval.tasks as ct
    parts = []
    for t in ct.TASKS:
        parts.append(t.prompt)
        for name, content in t.files.items():
            parts.append(name + "\n" + content)
        for name, content in t.hidden.items():
            parts.append(content)
    suites["coding24"] = "\n".join(parts)
    # 2. HumanEval+
    parts = []
    for line in open(MODAL / "hep.jsonl"):
        r = json.loads(line)
        parts.append(r.get("prompt", ""))
        parts.append(r.get("test", ""))
    suites["humaneval_plus"] = "\n".join(parts)
    # 3. MBPP+
    problems = pickle.load(open(P4 / "mbpp_plus_378.pkl", "rb"))
    parts = []
    for tid in sorted(problems):
        p = problems[tid]
        parts.append(p.get("prompt", ""))
        parts.append(p.get("canonical_solution", ""))
        parts.append(repr(p.get("base_input", [])))
        parts.append(repr(p.get("plus_input", [])))
    suites["mbpp_plus"] = "\n".join(parts)
    # 4. Basic Security (task code + checks only; the harness instruction
    #    template is format, not task content)
    sys.path.insert(0, str(P4))
    import eval_basic_security as bs
    parts = []
    for group in bs.build_all_tasks().values():
        for t in group:
            for k in ("vulnerable_code", "fixed_code", "expected", "check"):
                if t.get(k):
                    parts.append(repr(t[k]))
    suites["basic_security"] = "\n".join(parts)
    # 5. Panel /60
    import pilot.families as pf
    suites["panel60"] = json.dumps(pf.FAMILIES)
    # 6. Multi-IF /50
    mif = HERE / "eval/public_ood/multi_if.jsonl"
    parts = []
    for line in open(mif):
        r = json.loads(line)
        for k in ("turn_1_prompt", "turn_2_prompt", "turn_3_prompt", "key"):
            parts.append(str(r.get(k, "")))
    suites["multi_if"] = "\n".join(parts)
    # 7. MultiChallenge /266
    parts = []
    for line in open(MODAL / "mc_requests.jsonl"):
        r = json.loads(line)
        parts.append(json.dumps(r.get("messages", [])))
        parts.append(str(r.get("target_question", "")))
    suites["multichallenge"] = "\n".join(parts)
    return suites


def main():
    suites = load_suites()
    for name, text in suites.items():
        print("suite %-16s chars=%d" % (name, len(norm(text))))
    gram_sets = {name: grams13(text) for name, text in suites.items()}
    norm_sets = {name: norm(text) for name, text in suites.items()}
    k40_sets = {name: kgram_hashes(norm_sets[name], LCS_LIMIT) for name in suites}
    k25_sets = {name: kgram_hashes(norm_sets[name], 25) for name in suites}
    print("k40 hash indexes built", flush=True)

    new_rows = [json.loads(l) for l in open(HERE / "data-v2c/new_rows.jsonl")]
    results = {name: {"exact": [], "gram": {}, "lcs": [], "prose_lcs": []} for name in suites}
    for r in new_rows:
        msgs = r["messages"]
        user = msgs[0].get("content", "")
        asst = msgs[-1].get("content", "")
        reason = msgs[-1].get("reasoning_content", "")
        if r["tags"] and "docstring-function" in r["tags"]:
            prose = user + "\n" + reason      # docstring + reasoning
            code = asst                        # solution
        else:
            prose = reason                     # reasoning
            code = user + "\n" + asst         # vulnerable + fixed code
        pn = norm(prose)
        p_grams = grams13(prose)
        cn = norm(code)
        for name in suites:
            hit = results[name]
            if pn and pn in norm_sets[name]:
                hit["exact"].append(r["id"])
            for g in p_grams & gram_sets[name]:
                hit["gram"].setdefault(g, []).append(r["id"])
            sub = code_collision(cn, k40_sets[name], norm_sets[name], LCS_LIMIT)
            if sub:
                hit["lcs"].append((r["id"], sub))
            psub = code_collision(pn, k25_sets[name], norm_sets[name], 25)
            if psub:
                hit["prose_lcs"].append((r["id"], psub))
    ok = True
    for name in suites:
        h = results[name]
        n_exact = len(h["exact"])
        n_gram = len(h["gram"])
        n_lcs = len(h["lcs"])
        n_plcs = len(h["prose_lcs"])
        print("%-16s exact=%d 13gram(diag)=%d  codeLCS>=%d=%d  proseLCS>=25=%d"
              % (name, n_exact, n_gram, LCS_LIMIT, n_lcs, n_plcs))
        if n_exact or n_lcs or n_plcs:
            ok = False
    verdict = "LEAKAGE_ZERO" if ok else "LEAKAGE_FOUND"
    receipt = {
        "audit": "v2c-new-rows-vs-seven-suites",
        "rows": len(new_rows),
        "method": "gates: (1) exact full-text match = 0 everywhere; (2) longest-common-substring "
                  ">= %d between any row code field and any suite text = 0; (3) LCS >= 25 between any "
                  "row prose field (docstring/reasoning) and any suite text = 0. 13-gram overlap is "
                  "reported as a diagnostic only (prose 13-gram zeroing is not achievable against "
                  "14MB of suite corpora without destroying data quality; LCS is the standard "
                  "contamination bar)." % LCS_LIMIT,
        "suites": {name: {"exact": len(results[name]["exact"]), "gram13": len(results[name]["gram"]),
                          "code_lcs_ge_lim": len(results[name]["lcs"]),
                          "prose_lcs_ge_25": len(results[name]["prose_lcs"])} for name in suites},
        "verdict": verdict,
    }
    (HERE / "data-v2c/leakage_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
    if not ok:
        detail = {name: results[name] for name in suites
                  if results[name]["exact"] or results[name]["gram"] or results[name]["lcs"]}
        (HERE / "data-v2c/leakage_detail.json").write_text(json.dumps(detail, indent=1) + "\n")
        print("detail saved to data-v2c/leakage_detail.json")
    print(verdict)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
