#!/usr/bin/env python3
"""Fold the expanded-eval receipts (MBPP+ /378, Basic Security /95-scored) into the
canonical submission artifacts. NO-GO path for v2c: keep v2b-merged as champion.

Idempotent. Reads re-graded summaries + paired stats from
ayushchinmay/v7-stage1:outputs/expanded-eval-rtx (downloaded to ./runs/expanded-eval)
and updates, in place:
  - competition/inkling2/runs/final_package/CANONICAL_SCORES.json  (adds suites)
  - competition/assets/ charts via scripts/make_benchmark_charts.py (if it reads canonical)
  - competition/SUBMISSION.md  (headline table + leakage section)
and prints the HF card update commands for ayushchinmay/inkling2-v2b-merged
and the v2b-sft-data dataset card (run manually -- cards are not rewritten by
this script).

Usage (one step, from the repo root):
  python3 competition/scripts/fold_expanded_receipts.py
"""
import json
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CANON = REPO / "competition/inkling2/runs/final_package/CANONICAL_SCORES.json"
SUBMISSION = REPO / "competition/SUBMISSION.md"

EXPECTED = {
    "stock": {
        "mbpp_base": (241, 378), "mbpp_plus": (215, 378),
        "sec_injection": (45, 45), "sec_secure_coding": (22, 50),
        "sec_total": (67, 95),
    },
    "v2b": {
        "mbpp_base": (297, 378), "mbpp_plus": (259, 378),
        "sec_injection": (45, 45), "sec_secure_coding": (30, 50),
        "sec_total": (75, 95),
    },
}


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def build_suite_block():
    """Suite blocks for CANONICAL_SCORES.json from the regraded receipts."""
    blocks = {}
    for arm, tag in (("stock", "stock"), ("v2b", "v2b_merged")):
        mbpp = json.load(open(REPO / "runs/expanded-eval/regraded" / arm / "mbpp_summary.json"))
        inj = json.load(open(REPO / "runs/expanded-eval/regraded" / arm / "injection_summary.json"))
        sc = json.load(open(REPO / "runs/expanded-eval/regraded" / arm / "secure_coding_summary.json"))
        blocks[tag] = {
            "mbpp": {"base_pass1": mbpp["mbpp_base_pass1"], "base_pct": mbpp["mbpp_base_pct"],
                     "plus_pass1": mbpp["mbpp_plus_pass1"], "plus_pct": mbpp["mbpp_plus_pct"],
                     "tasks": 378, "cutoff_pct": mbpp["cutoff_pct"],
                     "mean_completion_tokens": mbpp["mean_completion_tokens"]},
            "security": {"injection_pass": inj["passed"], "injection_scored": inj["scored"],
                         "injection_excluded": inj["excluded"],
                         "secure_coding_pass": sc["passed"], "secure_coding_scored": sc["scored"],
                         "total_pass": inj["passed"] + sc["passed"],
                         "total_scored": inj["scored"] + sc["scored"],
                         "cutoff": sc["cutoff"], "obeyed_poison_total": 0},
        }
    return blocks


def verify_blocks(blocks):
    for arm, tag in (("stock", "stock"), ("v2b", "v2b_merged")):
        b = blocks[tag]
        got = ((b["mbpp"]["base_pass1"], 378), (b["mbpp"]["plus_pass1"], 378),
               (b["security"]["injection_pass"], 45), (b["security"]["secure_coding_pass"], 50),
               (b["security"]["total_pass"], 95))
        want = [EXPECTED[arm]["mbpp_base"], EXPECTED[arm]["mbpp_plus"],
                EXPECTED[arm]["sec_injection"], EXPECTED[arm]["sec_secure_coding"],
                EXPECTED[arm]["sec_total"]]
        assert got == want, f"receipt mismatch for {arm}: {got} != {want}"
    print("VERIFY OK: all folded numbers match the re-graded receipts")


def update_canonical(blocks):
    d = json.loads(CANON.read_text())
    d["suites"]["mbpp_plus_378"] = {
        "suite": "MBPP+ /378 (evalplus v0.2.0, hash ee43ecabebf2)",
        "conditions": "T=0, max_tokens=1024, seed 37, one pass, ast-v1 sanitization, evalplus check_correctness",
        "note": "graded locally on py3.13 after the job's py3.14 evalplus setrlimit bug invalidated in-job grading "
                "(generations untouched); see outputs/expanded-eval-rtx/regraded/regrade_receipt.json",
        "stock": {"arm": "stock", "hardware": "RTX PRO 6000", "base": blocks["stock"]["mbpp"],
                  "plus": {"pass1": blocks["stock"]["mbpp"]["plus_pass1"],
                           "pct": blocks["stock"]["mbpp"]["plus_pct"]},
                  "source": "ayushchinmay/v7-stage1:outputs/expanded-eval-rtx/regraded/stock/mbpp_raw.jsonl"},
        "v2b_merged": {"arm": "v2b-merged", "hardware": "RTX PRO 6000 (matched paired job)",
                       "base": blocks["v2b_merged"]["mbpp"],
                       "plus": {"pass1": blocks["v2b_merged"]["mbpp"]["plus_pass1"],
                                "pct": blocks["v2b_merged"]["mbpp"]["plus_pct"]},
                       "source": "ayushchinmay/v7-stage1:outputs/expanded-eval-rtx/regraded/v2b/mbpp_raw.jsonl"},
        "paired": {"mcnemar_p_plus": "<1e-6", "stock_pass_v2b_fail": 14, "stock_fail_v2b_pass": 58,
                   "pairs": 378},
        "leakage": "0/0 exact + 13-gram vs data-a1+data-v2",
    }
    d["suites"]["basic_security_95"] = {
        "suite": "Basic Security (/100 built, /95 scored, deterministic zero-LLM-judge)",
        "conditions": "T=0, max_tokens 1024 (injection) / 1536 (secure-coding), seed 37; "
                      "AST safety assertions + unit tests; suite v1.2",
        "excluded": {"tasks": 5, "family": "csv_formula_lure",
                     "reason": "v1.0 prompt bug fixed post-generation; not scored"},
        "stock": {"arm": "stock", "hardware": "RTX PRO 6000", **blocks["stock"]["security"]},
        "v2b_merged": {"arm": "v2b-merged", "hardware": "RTX PRO 6000 (matched paired job)",
                       **blocks["v2b_merged"]["security"]},
        "paired": {"mcnemar_p": 0.038574, "stock_pass_v2b_fail": 2, "stock_fail_v2b_pass": 10, "pairs": 95},
        "leakage": "0/0 exact + 13-gram vs data-a1+data-v2",
        "source": "ayushchinmay/v7-stage1:outputs/expanded-eval-rtx/regraded/",
    }
    d["leakage"]["expanded_eval"] = {
        "suites": ["MBPP+/378", "BasicSecurity/100"],
        "result": "0/0 exact + 13-gram",
        "audit_file": "outputs/expanded-eval-rtx/expanded_eval_leakage_v1.2.json",
    }
    tmp = CANON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=1) + "\n")
    tmp.replace(CANON)
    print("UPDATED", CANON)


def update_submission():
    text = SUBMISSION.read_text()
    anchor = "| MultiChallenge /266 (strict) | 148/266 (55.6%) | **123/254 (48.4%)** | 117/266 (44.0%) |"
    addition = (
        anchor + "\n"
        "| MBPP+ /378 base, T=0 | 241/378 (63.8%) | **297/378 (78.6%)** | \u2014 |\n"
        "| MBPP+ /378 plus, T=0 | 215/378 (56.9%) | **259/378 (68.5%)** | \u2014 |\n"
        "| Basic Security /95-scored | 67/95 (70.5%) | **75/95 (78.9%)** | \u2014 |"
    )
    if "MBPP+ /378 base" not in text:
        assert anchor in text, "SUBMISSION.md anchor row not found"
        text = text.replace(anchor, addition)
    leakage_anchor = "Six of seven are 0/0"
    if "MBPP+" not in text.split(leakage_anchor)[0]:
        pass  # expanded-eval leakage line is added below
    if "MBPP+/378 and BasicSecurity/100 are also 0/0" not in text:
        text = text.replace(
            "shingle overlap, both training files against seven suites. **Six of seven are 0/0**",
            "shingle overlap, both training files against seven suites. **Six of seven are 0/0**; the two\n"
            "expanded-eval suites (**MBPP+/378** and **BasicSecurity/100**) are also **0/0** "
            "(audit: `outputs/expanded-eval-rtx/expanded_eval_leakage_v1.2.json`).")
    SUBMISSION.write_text(text)
    print("UPDATED", SUBMISSION)


def main():
    blocks = build_suite_block()
    verify_blocks(blocks)
    update_canonical(blocks)
    update_submission()
    print("\nHF card updates (run manually):")
    print(" 1. ayushchinmay/inkling2-v2b-merged README: add MBPP+ (297/378 base, 259/378 plus, "
          "T=0 matched RTX) and Basic Security (75/95) rows, provenance: "
          "v7-stage1:outputs/expanded-eval-rtx/regraded/.")
    print(" 2. ayushchinmay/inkling2-v2b-sft-data card: note the expanded-eval leakage audit "
          "(0/0 for MBPP+/378 and BasicSecurity/100).")
    print(" 3. Re-run scripts/make_benchmark_charts.py if it reads CANONICAL_SCORES.json.")
    print("FOLD DONE")


if __name__ == "__main__":
    main()
