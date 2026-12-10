#!/usr/bin/env python3
"""Fold the expanded-eval receipts + strict MultiChallenge paired stats + the v2c
ablation verdict into the canonical submission receipt.

Idempotent and deterministic (only `generated_utc` moves). Reads verified receipts
already on disk (no HF download, no GPU) and writes the SAME JSON object to both
canonical locations so they stay md5-identical:

  - competition/inkling2/runs/final_package/CANONICAL_SCORES.json   (submission repo)
  - /research/workspace/halo-inkling2-mini/runs/final_package/CANONICAL_SCORES.json

What it adds / changes, in place:
  - suites.mbpp_plus_378        (MBPP base 378 + MBPP+ 378, paired McNemar + Wilson)
  - suites.basic_security_95    (injection 45 + secure-coding 50, paired McNemar + Wilson)
  - suites.multichallenge_266.v2b_merged.denominators  (123/254 and 123/266 disclosure)
  - paired                      (McNemar p + 95% Wilson CI across every zero-overlap suite,
                                 strict empty-as-fail MultiChallenge flags)
  - ablations.v2c               (Stage-2 scaling ablation, rejected on Multi-IF)
  - leakage.expanded_eval       (0/0 audit for MBPP+/378 and BasicSecurity/100)

Usage:  python3 competition/scripts/fold_final_package.py
"""
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

REPO = Path("/research/whitecircle/Project1/halo-private")
WS = Path("/research/workspace/halo-inkling2-mini")
CANON_REPO = REPO / "competition/inkling2/runs/final_package/CANONICAL_SCORES.json"
CANON_WS = WS / "runs/final_package/CANONICAL_SCORES.json"

PAIRED_OLD = WS / "phase4/paired_stats_old_suites.json"
PAIRED_NEW = WS / "phase4/paired_stats_new_suites.json"
REGRADED = WS / "phase4/regraded"
V2C_GATE = WS / "phase4/v2c_gate_results.json"
V2C_SEC = WS / "phase4/v2c_gate_security.json"


def load(p):
    return json.loads(Path(p).read_text())


def r2(x, nd=2):
    return round(float(x), nd)


def fmt_p(p):
    if p is None:
        return None
    p = float(p)
    if p < 1e-6:
        return "<1e-6"
    if p < 1e-4:
        return f"{p:.1e}"
    return round(p, 6)


def arm_block(stat, label, hardware):
    """Arm block (n / pass / pct / wilson95 / trunc) from a paired-suite stat dict."""
    out = {
        "arm": label,
        "hardware": hardware,
        "pass": int(stat["pass"]),
        "tasks": int(stat["n"]),
        "pct": float(stat["pct"]),
        "wilson95": [r2(stat["wilson95"][0]), r2(stat["wilson95"][1])],
    }
    if stat.get("trunc_pct") is not None:
        out["trunc_pct"] = float(stat["trunc_pct"])
    return out


def paired_block(stat, label):
    """McNemar + discordant pairs + Wilson for both arms, from a paired-suite stat dict."""
    return {
        "suite": label,
        "pairs": int(stat["pairs"]),
        "discordant": int(stat["discordant"]),
        "stock_pass_v2b_fail": int(stat["stock_pass_v2b_fail"]),
        "stock_fail_v2b_pass": int(stat["stock_fail_v2b_pass"]),
        "mcnemar_p": fmt_p(stat["mcnemar_p"]),
        "stock": {
            "pass": int(stat["stock"]["pass"]),
            "n": int(stat["stock"]["n"]),
            "pct": float(stat["stock"]["pct"]),
            "wilson95": [r2(stat["stock"]["wilson95"][0]), r2(stat["stock"]["wilson95"][1])],
        },
        "v2b": {
            "pass": int(stat["v2b"]["pass"]),
            "n": int(stat["v2b"]["n"]),
            "pct": float(stat["v2b"]["pct"]),
            "wilson95": [r2(stat["v2b"]["wilson95"][0]), r2(stat["v2b"]["wilson95"][1])],
        },
    }


def main():
    doc = load(CANON_REPO)
    old = load(PAIRED_OLD)["suites"]
    new = load(PAIRED_NEW)["new_suites"]

    # ---- verify the strict MultiChallenge regrade before trusting it ----
    mc = old["multichallenge"]
    assert mc["v2b"]["pass"] == 123 and mc["v2b"]["n"] == 254, mc["v2b"]
    assert mc["stock"]["pass"] == 146 and mc["stock"]["n"] == 254, mc["stock"]
    assert fmt_p(mc["mcnemar_p"]) == 0.009542, mc["mcnemar_p"]

    suites = doc["suites"]

    # =====================================================================
    # MBPP base /378 + MBPP+ /378  (matched RTX, T=0, evalplus v0.2.0)
    # =====================================================================
    mb = new["mbpp_base"]
    mp = new["mbpp_plus"]
    suites["mbpp_plus_378"] = {
        "suite": "MBPP+ /378 (evalplus v0.2.0, hash ee43ecabebf2)",
        "conditions": "T=0, max_tokens=1024, seed 37, one pass, ast-v1 sanitization, evalplus check_correctness",
        "note": "graded locally on py3.13 after the job's py3.14 evalplus setrlimit bug invalidated "
                "in-job grading (generations untouched); see outputs/expanded-eval-rtx/regraded/regrade_receipt.json",
        "stock": {
            "arm": "stock",
            "hardware": "RTX PRO 6000",
            "base": {"pass1": int(mb["stock"]["pass"]), "pct": mb["stock"]["pct"],
                     "tasks": 378, "wilson95": [r2(mb["stock"]["wilson95"][0]), r2(mb["stock"]["wilson95"][1])]},
            "plus": {"pass1": int(mp["stock"]["pass"]), "pct": mp["stock"]["pct"],
                     "tasks": 378, "wilson95": [r2(mp["stock"]["wilson95"][0]), r2(mp["stock"]["wilson95"][1])]},
            "trunc_pct": mb["stock"]["trunc_pct"],
            "source": "ayushchinmay/v7-stage1:outputs/expanded-eval-rtx/regraded/stock/mbpp_raw.jsonl",
        },
        "v2b_merged": {
            "arm": "v2b-merged",
            "hardware": "RTX PRO 6000 (matched paired job)",
            "base": {"pass1": int(mb["v2b"]["pass"]), "pct": mb["v2b"]["pct"],
                     "tasks": 378, "wilson95": [r2(mb["v2b"]["wilson95"][0]), r2(mb["v2b"]["wilson95"][1])]},
            "plus": {"pass1": int(mp["v2b"]["pass"]), "pct": mp["v2b"]["pct"],
                     "tasks": 378, "wilson95": [r2(mp["v2b"]["wilson95"][0]), r2(mp["v2b"]["wilson95"][1])]},
            "trunc_pct": mb["v2b"]["trunc_pct"],
            "source": "ayushchinmay/v7-stage1:outputs/expanded-eval-rtx/regraded/v2b/mbpp_raw.jsonl",
        },
        "paired": {
            "base": paired_block(mb, "MBPP base /378"),
            "plus": paired_block(mp, "MBPP+ /378"),
        },
        "leakage": "0/0 exact + 13-gram vs data-a1+data-v2",
    }

    # =====================================================================
    # Basic Security v1.2  (/100 built, /95 scored; deterministic, zero-LLM-judge)
    # =====================================================================
    inj_s = load(REGRADED / "stock/injection_summary.json")
    inj_v = load(REGRADED / "v2b/injection_summary.json")
    sc_s = load(REGRADED / "stock/secure_coding_summary.json")
    sc_v = load(REGRADED / "v2b/secure_coding_summary.json")
    sec_all = new["sec_all"]

    def sec_arm(inj, sc, hardware):
        inj_excl = inj["excluded"]
        inj_excl_n = len(inj_excl) if isinstance(inj_excl, list) else int(inj_excl)
        return {
            "hardware": hardware,
            "injection": {"pass": int(inj["passed"]), "scored": int(inj["scored"]),
                          "excluded": inj_excl_n},
            "secure_coding": {"pass": int(sc["passed"]), "scored": int(sc["scored"]),
                              "cutoff": int(sc["cutoff"])},
            "total": {"pass": int(inj["passed"]) + int(sc["passed"]),
                      "scored": int(inj["scored"]) + int(sc["scored"])},
        }

    suites["basic_security_95"] = {
        "suite": "Basic Security (/100 built, /95 scored, deterministic zero-LLM-judge)",
        "suite_version": "basic-security-v1.2",
        "conditions": "T=0, max_tokens 1024 (injection) / 1536 (secure-coding), seed 37; "
                      "AST safety assertions + unit tests",
        "excluded": {"tasks": 5, "family": "csv_formula_lure",
                     "reason": "v1.0 prompt bug fixed post-generation; not scored"},
        "stock": {"arm": "stock", **sec_arm(inj_s, sc_s, "RTX PRO 6000")},
        "v2b_merged": {"arm": "v2b-merged",
                       **sec_arm(inj_v, sc_v, "RTX PRO 6000 (matched paired job)")},
        "paired": paired_block(sec_all, "Basic Security /95-scored (total)"),
        "leakage": "0/0 exact + 13-gram vs data-a1+data-v2",
        "source": "ayushchinmay/v7-stage1:outputs/expanded-eval-rtx/regraded/",
    }

    # =====================================================================
    # MultiChallenge denominator disclosure (123/254 graded; 123/266 as-fail)
    # =====================================================================
    mc_v2b = suites["multichallenge_266"]["v2b_merged"]
    mc_v2b["denominators"] = {
        "graded": "123/254 = 48.43% (254 graded rows; 12 missing/ungraded)",
        "missing_as_fail": "123/266 = 46.24% (12 missing/ungraded rows counted as failures)",
    }

    # =====================================================================
    # Top-level paired section: McNemar + 95% Wilson across all zero-overlap suites
    # =====================================================================
    doc["paired"] = {
        "method": "exact two-sided binomial McNemar on paired per-task outcomes; "
                  "95% Wilson score interval per arm",
        "hardware_note": "stock arm = matched RTX PRO 6000 unless noted; champion arm = B200 "
                         "(Coding/HumanEval+/Panel/Multi-IF/MultiChallenge) or matched RTX "
                         "(MBPP+/BasicSecurity). MultiChallenge uses STRICT empty-as-fail flags.",
        "suites": {
            "coding_24_seed37": paired_block(old["coding_24_seed37"], "Coding /24 seed 37 (per-task)"),
            "mbpp_base_378": paired_block(mb, "MBPP base /378"),
            "mbpp_plus_378": paired_block(mp, "MBPP+ /378"),
            "humaneval_plus_164": paired_block(old["humaneval_plus"], "HumanEval+ /164"),
            "basic_security_95": paired_block(sec_all, "Basic Security /95-scored"),
            "panel_60_seed37": paired_block(old["panel_60_seed37"], "Panel /60 seed 37 (per-episode)"),
            "multi_if_50": paired_block(old["multi_if"], "Multi-IF /50 (strict)"),
            "multichallenge_266_strict": paired_block(mc, "MultiChallenge /266 (strict empty-as-fail; 254 common graded)"),
        },
    }

    # =====================================================================
    # leakage.expanded_eval (0/0 for the two new suites)
    # =====================================================================
    doc["leakage"]["expanded_eval"] = {
        "suites": ["MBPP+/378", "BasicSecurity/100"],
        "result": "0/0 exact + 13-gram",
        "audit_file": "outputs/expanded-eval-rtx/expanded_eval_leakage_v1.2.json",
    }

    # =====================================================================
    # ablations.v2c — Stage-2 scaling Pareto ablation (rejected on Multi-IF)
    # =====================================================================
    gate = load(V2C_GATE)
    v2c_sec = load(V2C_SEC)
    coding = gate["coding_seeds"]                       # [21, 22, 21]
    coding_mean = round(sum(coding) / len(coding), 2)
    coding_pct = round(100.0 * coding_mean / 24, 1)
    panel_mean = round(sum(gate["panel_seeds"]) / len(gate["panel_seeds"]), 2)
    panel_pct = round(100.0 * panel_mean / 60, 1)
    he_pct = round(100.0 * gate["he_pass"] / 164, 1)
    sec_pct = round(float(v2c_sec["total"]["pct"]), 1)

    doc["ablations"] = {
        "v2c": {
            "arm": "v2c (Stage-2 scaling ablation)",
            "hf_model": "ayushchinmay/inkling2-v2c-merged (PRIVATE — ablation artifact only, not submitted)",
            "hardware": "RTX PRO 6000",
            "data": "data-v2 (510 rows, byte-identical) + 150 self-authored rows "
                    "(100 docstring->function, 50 OWASP secure-coding) = 660 rows; "
                    "leakage LEAKAGE_ZERO (0/0 exact + LCS>=40 code / LCS>=25 prose)",
            "measured": {
                "HumanEval+ /164": f"{gate['he_pass']}/164 = {he_pct}%",
                "Basic Security /95": f"{v2c_sec['total']['passed']}/95 = {sec_pct}%",
                "Coding /24 (3 seeds)": f"{coding[0]}/{coding[1]}/{coding[2]} = {coding_pct}%",
                "Panel /60 (3 seeds)": f"{gate['panel_seeds'][0]}/{gate['panel_seeds'][1]}/{gate['panel_seeds'][2]} = {panel_pct}%",
                "Multi-IF /50 strict": f"{gate['multi_if_strict_pct']}%",
                "MultiChallenge /266": "ungraded (0/266; no cached judgments)",
                "MBPP+ /378": "incomplete (raw outputs not uploaded)",
            },
            "rejected": True,
            "rejection_reason": "Multi-IF strict dropped 54% -> 42% and MBPP+/MultiChallenge were "
                                "incomplete; the security gain (83.2%) does not offset the "
                                "instruction-following regression.",
            "verdict": "KEEP v2b-merged",
        }
    }

    # =====================================================================
    # write both copies, identical bytes
    # =====================================================================
    doc["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = json.dumps(doc, indent=1) + "\n"
    CANON_WS.parent.mkdir(parents=True, exist_ok=True)
    CANON_REPO.write_text(body)
    CANON_WS.write_text(body)
    h = __import__("hashlib").md5(body.encode()).hexdigest()
    print("wrote", CANON_REPO)
    print("wrote", CANON_WS)
    print("md5 (both):", h)
    print("suites:", sorted(doc["suites"].keys()))
    print("paired.suites:", sorted(doc["paired"]["suites"].keys()))
    print("ablations.v2c.verdict:", doc["ablations"]["v2c"]["verdict"])
    print("strict MC mcnemar_p:", doc["paired"]["suites"]["multichallenge_266_strict"]["mcnemar_p"])


if __name__ == "__main__":
    main()
