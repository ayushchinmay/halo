# Canonical benchmark table — White Circle Halo 1.3.0, ft-inkling (v2b)

Source of every number: `CANONICAL_SCORES.json` (per-cell `source`, `hardware`, and note). Arms are
kept strictly separate; no cell is a best-of across builds.

- **Stock** = `thinkingmachines/Inkling-2-Mini` @ `fcd43a42` (no adapter). Archived B200 reference
  **plus** a matched 3-seed re-run on the same RTX PRO 6000 used for the repro
  (HF job `6b19a73c27757469b9703641`, `outputs/stock-rtx-matched/`).
- **v2b-merged** = locked champion on **B200** (`ayushchinmay/inkling2-v2b-merged`).
- **v2b-repro** = 1-command recipe reproduction on **RTX PRO 6000** (`ayushchinmay/inkling2-v2b-repro`).
  It reproduces the recipe and the RNE merge norms, **not** the champion's metrics.

## Zero-overlap suites (0/0 leakage in `v2b_leakage_audit.json`)

| Suite | Stock (RTX PRO 6000, matched) | v2b-merged (B200 champion) | v2b-repro (RTX PRO 6000) |
|---|---|---|---|
| Coding /24, seeds 37/107/271 | 7 / 6 / 9 — **7.33 ± 1.53 of 24 (30.5%)** | **21/24 (87.5%)** — 21 / 21 / 21 | 22.33/24 (93.1%) — 21 / 23 / 23 |
| HumanEval+ /164, seed 37, T=0, max_tokens 1024 | 93/164 (**56.7%**), cutoff 39.0% | **118/164 (72.0%)** | 106/164 (64.6%) |
| Panel /60, seeds 37/107/271 | 59 / 60 / 60 — **59.67 ± 0.58 of 60 (99.4%)** | **58.33/60 (97.2%)** — 59 / 58 / 58 | 56.67/60 (94.4%) — 58 / 56 / 56 |
| Multi-IF /50, conversation loose / strict | **66 / 62** (RTX matched) [B200 archived 70 / 68] | **56 / 54** | 54 / 52 |
| MultiChallenge /266, strict empty-as-fail | 148/266 (**55.6%**), cutoff 8.27%, 1129.9 mean tokens | **123/254 graded (48.4%)**, cutoff 15.35%, 1056.5 mean tokens | 117/266 (44.0%), cutoff 20.68%, 1287.5 mean tokens |

Notes on the rows above:

- **Coding /24**: all three arms now have three seeds on an RTX PRO 6000 for Stock and repro.
  Stock's archived B200 seed-37 baseline was 9/24 (37.5%); the matched RTX run is 7 / 6 / 9, i.e.
  **7 points lower** than the archived figure. That is the matched floor used everywhere above.
- **HumanEval+** uses the `humaneval_plus_matched` harness (T=0, 1024 max tokens, `ast-v1`
  sanitization). Stock's archived B200 value was 100/164 (61.0%); the matched RTX re-run solves
  93/164 (56.7%) with a 39.0% cutoff. An older 512-token deep-harness run (Stock 80/164, champion
  59/164) exists and is **not** used anywhere in this table.
- **Panel /60**: Stock's archived B200 value was 60/60; matched RTX is 59 / 60 / 60.
- **Multi-IF** Stock is the matched RTX re-run (66/62), measured in Job 3 on the same GPU; the
  archived B200 value (70/68) is kept in brackets and is never mixed into the matched column.
- **MultiChallenge** is scored with the **strict empty-as-fail** rule
  (`missing/empty/error generation = fail`). The lenient judge that graded the baselines passed empty
  responses: Stock 158/266 (59.40% lenient), champion 140/254 (55.12% lenient). Strict is the number
  of record (`runs/V10_MC_GRADER_AUDIT.md` §3). The champion's 254/266 graded reflects 12 missing
  generations in its archived run.
- **Cutoff %** is the share of rows that hit the token cap; it is the main driver of the champion's
  regression on this suite and it is reported, not hidden.

## Segregated held-out template suite (NOT an independent distribution)

| Suite | Stock (RTX PRO 6000) | v2b-merged (B200 champion) | v2b-repro (RTX PRO 6000) |
|---|---|---|---|
| Repo /50, seeds 37/107/271 | 10/50 (**20.0%**) — seed 37 only, cutoff 42% | 35/50 (70.0%) — seed 37 only | 35.33/50 (70.7%) — 35 / 35 / 36 |

Stock's Repo seeds 107 and 271 were **dropped by the 60-minute budget guard** in the matched job:
Stock Repo episodes are long (1,908 mean completion tokens, 9.5 mean turns, 42% loop/cutoff), so seed
37 alone consumed the remaining window. The archived B200 seed-37 value was 11/50 (22.0%); the matched
RTX seed-37 value is 10/50 (20.0%). Stock and repro are therefore not equally seeded on this suite —
every other suite in this table is.

`Repo/50` is tagged **held-out task-template variants**: 256/510 data-v2 rows share invariant
task-instruction 13-grams with these evaluation variants (e.g. `v2-multi-billing-1` vs eval
`v2-multi-billing-0`; only the variant number differs), with **zero code overlap**
(`v2b_leakage_audit.json`, `runs/V10_MC_GRADER_AUDIT.md` §5). It measures template transfer, not
generalisation to a new task family.

## Quarantined

- **Tools /42** (`multi_harness_tool_dev`): Stock 3/42 (7.1%), champion 26/42 (61.9%) —
  **quarantined for prompt overlap with training data**. Recorded in
  `CANONICAL_SCORES.json:quarantined` for completeness, never cited as a headline result.

## Match receipt

One HF GPU job, `rtx-pro-6000`, image `vllm/vllm-openai:inkling-2-mini`, exactly one server instance:

| Item | Value |
|---|---|
| Job | `ayushchinmay/6b19a73c27757469b9703641` (`stock-matched-rtx`) |
| Runtime | 3,600 s (1 h 0 m), hard cap 65 min |
| Cost | **$2.7504** at $2.75/h |
| HF balance | $5.1971 → **$2.4471** |
| Other spend | $0 Modal, $0 OpenRouter, no second GPU job |
| Harness | `ayushchinmay/v7-stage1:stock-rtx-matched/stock_matched_eval.sh` |

## Unmatched local OOD diagnostics (RTX 5070 Ti, not judged)

Official local Airbench runs; recorded separately because the hardware and harness do not match the
judged suites above.

| Task | Official result | Wall | Note |
|---|---|---|---|
| Everyday files | **50% (6/12)** | 8m 06s | the 12/12 session-local `accepted` flags are a self-grade and are **not** cited |
| Hard coding test v2 | **33% (6/18)** | 1h 00m | loop guard fired on 8/18 long-horizon tasks; ledger confirms 12/18 `[UNABLE_TO_SOLVE]` |
