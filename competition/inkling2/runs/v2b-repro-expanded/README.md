# v2b-repro expansion — the four suites that were blank for it (2026-12-10)

One single-model `rtx-pro-6000` job (`6b1ae0e07e960a4a63337ade`, 1,156 s, **$0.9167 billed**),
`ayushchinmay/inkling2-v2b-repro` (sha `acac9f6e…`), no retraining — the checkpoint is the persisted
`v2b-final-rtx` merge. Flags are the canonical ones: T=0, seed 37, `max_tokens` 1024 (secure-coding
1536, as in its own harness), 48 concurrent requests, one greedy generation per task. The checkpoint
was `snapshot_download`ed to local disk first; serving it from the FUSE model mount hangs at 0% shard
load. VRAM back to **0 MiB / 97,887 MiB** after teardown.

| Suite | Stock RTX | v2b-merged | **v2b-repro** | Stock → repro McNemar | truncation S → R |
|---|---|---|---|---|---|
| MBPP+ /378 | 215 (56.9%) | 259 (68.5%) | **265 (70.1%)** | 9 vs 59, p < 1e-6 | 27.3% → 18.2% |
| Basic Security v1.2 /95 | 67 (70.5%) | 75 (78.9%) | **80 (84.2%)** | 1 vs 14, p = 0.001 | 23.2% → 9.5% |
| CRUXEval-O /800 | 692 (86.5%) | 712 (89.0%) | **724 (90.5%)** | 17 vs 49, p = 1.0e-4 | 13.1% → 8.8% |
| CRUXEval-I /800 | 491 (61.4%) | 542 (67.8%) | **538 (67.2%)** | 34 vs 81, p = 1.4e-5 | 38.8% → 33.5% |

MBPP base /378 also moved 241 → 297 (champion) → **303 (80.2%)** for the repro. Basic Security's 95
denominator excludes the five `csv_formula_lure` injection tasks (`sec-inj-026…030`) for parity with
the Stock and champion columns; the repro passed 80/95 = 44/45 injection + 36/50 secure-coding.

**Reading:** the repro build sits slightly *above* the champion on MBPP+, Basic Security and
CRUXEval-O and slightly *below* on CRUXEval-I (67.2% vs 67.8%). It reproduces the recipe, not the
champion's exact metrics, and is never blended into that column.

## Grading

All four suites were graded on local Python 3.13 from the raw generations (the job image is 3.14,
where evalplus's `reliability_guard` raises on `setrlimit` and every MBPP task grades FAIL unexecuted):

| Suite | Grader | Note |
|---|---|---|
| MBPP+ /378 | ast-v1 sanitization + evalplus `check_correctness`, vendored problems + gt (hash `ee43ecabebf2`) | validated by re-grading the stock raw rows (40/40 flags reproduced) |
| Basic Security /95 | deterministic v1.2 graders (`eval_basic_security.grade`), 5 csv tasks excluded | no LLM judge |
| CRUXEval-O /800 | exact-assertion execution in a forked rlimit sandbox (official recipe) | gold check 800/800 |
| CRUXEval-I /800 | same | gold check 800/800 |

## Files

| Path | Contents |
|---|---|
| `harness/gen_mbpp_raw.py` | MBPP+ generation only (identical request shape to `eval_mbpp_plus.py`) |
| `competition/scripts/eval_basic_security.py` | the v1.2 security suite + deterministic graders (verbatim, not duplicated here) |
| `harness/run_v2b_repro_expanded.sh` | the job script (download → serve → 4 suites → 0 MiB VRAM check → upload) |
| `harness/launch_job.py` | `hf` launch, 40-minute cap |
| `harness/regrade_repro.py` | local py3.13 MBPP+ and security grading |
| `harness/stats_repro.py` | Wilson CIs + exact McNemar + token/truncation table |
| `results/job_receipt.json` | job receipt (runtime, per-suite summaries, spend estimate) |
| `results/stats_repro.json` | the canonical paired stats this package cites |
| `results/mbpp_summary.json`, `results/injection_summary.json`, `results/secure_coding_summary.json`, `results/total_summary.json` | local grading summaries |
| `results/mbpp_gen_summary.json` | generation summary (378/378, 69 length-capped) |

Raw generations and per-task graded JSONs are not committed here; they live in the private repo:

- `ayushchinmay/v7-stage1:outputs/v2b-repro-expanded/{mbpp,security,crux}/*_raw.jsonl`
- `ayushchinmay/v7-stage1:outputs/v2b-repro-expanded/receipt.json`

MBPP+ and security were regraded from the raw rows locally, so the authoritative per-task verdicts are
recomputed here (`harness/regrade_repro.py`) rather than stored twice.
