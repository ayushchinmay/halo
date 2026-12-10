# Expanded coding eval — CRUXEval-O /800 and CRUXEval-I /800 (2026-12-10)

One paired `rtx-pro-6000` job (`6b1ad4ec7e960a4a63333b1a`, 1,860 s, $1.42), identical flags on both
arms: temperature 0, `max_tokens` 1024, seed 37, 48 concurrent chat requests, official CRUXEval direct
prompts, one greedy generation per task. Stock = `thinkingmachines/Inkling-2-Mini`,
V = `ayushchinmay/inkling2-v2b-merged`. Both arms ran on the same RTX PRO 6000 (not the B200).

| Suite | Stock | v2b-merged | McNemar p | reasoning tok S→V | truncation S→V |
|---|---|---|---|---|---|
| CRUXEval-O /800 | 692 (86.5%) | 712 (89.0%) | 0.0135 | 444 → 395 | 13.1% → 10.1% |
| CRUXEval-I /800 | 491 (61.4%) | 542 (67.8%) | 2.4e-5 | 746 → 682 | 38.8% → 32.1% |
| BigCodeBench-Hard /148 | 0/139 | 0/139 | 1.0 | 1,020 → 1,012 | **100% / 100%** |

BigCodeBench-Hard Instruct is **excluded as uninformative**: all 148 generations on both arms stop at
the 1,024-token cap while still reasoning (no code emitted on 138/148 Stock, 134/148 v2b). 9 tasks were
environment-skipped (missing libs / `cgi` removed in Python 3.13) and 16 were gold-broken (canonical
solutions fail their own tests on this stack). It needs a larger token cap before it can be cited.

Leakage: **0 exact / 0 13-gram** for all 1,748 new task prompts against `data-a1` + `data-v2`
(train + dev, 10,866 messages) — `results/leakage_audit.json`.

## Files

| Path | Contents |
|---|---|
| `harness/gen_suites.py` | in-job generation (bundle → raw JSONL with completion/reasoning tokens + finish_reason) |
| `harness/run_expanded_coding_v2.sh` | the job script: download models to local disk, serve, generate, verify 0 MiB VRAM, upload |
| `harness/launch_job.py` | `hf` job launch (65-minute cap, `rtx-pro-6000`) |
| `harness/grade_local.py` | Python 3.13 CPU grading (forked rlimit sandbox; CRUXEval assertion execution, BCB unittest) |
| `harness/stats_expanded_coding.py` | Wilson CIs + exact McNemar + token/truncation table |
| `harness/leak_audit.py` | exact + 13-gram leakage audit |
| `results/stats_expanded_coding.json` | the canonical stats this package cites |
| `results/job_receipt.json` | job receipt (runtime, arm summaries, spend estimate) |
| `results/*_gen_summary.json` | per-arm generation summaries (tasks, errors, truncation, tokens) |
| `results/leakage_audit.json` | leakage audit receipt |

Raw generations (1,748 rows/arm) and the per-task graded JSONs are not committed here; they live in
the private repo:

- `ayushchinmay/v7-stage1:outputs/expanded-coding-v2/{stock,v2b}/{cruxeval_o,cruxeval_i,bcb_hard}_raw.jsonl`
- `ayushchinmay/v7-stage1:outputs/expanded-coding-v2/receipt.json`
- `ayushchinmay/v7-stage1:expanded-coding-v2/graded/{stock,v2b}_{cruxeval_o,cruxeval_i,bcb_hard}.json`
