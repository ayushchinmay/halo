# Canonical benchmark table — White Circle Halo 1.3.0, ft-inkling (v2b)

Source of every number: `runs/final_package/CANONICAL_SCORES.json` (per-cell `source`, `hardware`,
and note). Arms are kept strictly separate; no cell is a best-of across builds.

- **Stock** = `thinkingmachines/Inkling-2-Mini` @ `fcd43a42` (no adapter).
- **v2b-merged** = locked champion on **B200** (`ayushchinmay/inkling2-v2b-merged`, private).
- **v2b-repro** = 1-command recipe reproduction on **RTX PRO 6000** (`ayushchinmay/inkling2-v2b-repro`, private).
  It reproduces the recipe and the RNE merge norms, **not** the champion's metrics.

## Zero-overlap suites (0/0 leakage in `runs/v2b_leakage_audit.json`)

| Suite | Stock | v2b-merged (B200 champion) | v2b-repro (RTX PRO 6000) |
|---|---|---|---|
| Coding /24, seeds 37/107/271 | 9/24 (37.5%) — seed 37 only | **21/24 (87.5%)** — 21 / 21 / 21 | 22.33/24 (93.1%) — 21 / 23 / 23 |
| HumanEval+ /164, seed 37, T=0, max_tokens 1024 | 100/164 (61.0%) | **118/164 (72.0%)** | 106/164 (64.6%) |
| Panel /60, seeds 37/107/271 | 60/60 (100%) — seed 37 only | **58.33/60 (97.2%)** — 59 / 58 / 58 | 56.67/60 (94.4%) — 58 / 56 / 56 |
| Multi-IF /50, conversation loose / strict | 70 / 68 (B200 archived) [RTX matched 66 / 62] | **56 / 54** | 54 / 52 |
| MultiChallenge /266, strict empty-as-fail | 148/266 (55.6%), cutoff 8.27%, 1129.9 mean tokens | **123/254 graded (48.4%)**, cutoff 15.35%, 1056.5 mean tokens | 117/266 (44.0%), cutoff 20.68%, 1287.5 mean tokens |

Notes on the rows above:

- **Coding /24** is the judged 24-task coding/tool-recovery suite; Stock and champion have one seed (37),
  champion additionally verified at 21/24 on seeds 107 and 271. The RTX repro has all three seeds.
- **HumanEval+** uses the `humaneval_plus_matched` harness (T=0, 1024 max tokens). An older 512-token
  deep-harness run (Stock 80/164, champion 59/164) exists and is **not** used anywhere in this table.
- **Multi-IF** Stock is the archived B200 50-item official slice; the RTX-matched Stock re-run scored
  66/62 and is shown in brackets, never mixed into the Stock column's B200 value.
- **MultiChallenge** is scored with the **strict empty-as-fail** rule (`missing/empty/error generation = fail`).
  The lenient judge that graded the baselines passed empty responses: Stock 158/266 (59.40% lenient),
  champion 140/254 (55.12% lenient). Strict is the number of record (`runs/V10_MC_GRADER_AUDIT.md` §3).
  The champion's 254/266 graded reflects 12 missing generations in its archived run.
- **Cutoff %** is the share of rows that hit the token cap; it is the main driver of the champion's
  regression on this suite and it is reported, not hidden.

## Segregated held-out template suite (NOT an independent distribution)

| Suite | Stock | v2b-merged (B200 champion) | v2b-repro (RTX PRO 6000) |
|---|---|---|---|
| Repo /50, seeds 37/107/271 | 11/50 (22.0%) — seed 37 only | 35/50 (70.0%) — seed 37 only | 35.33/50 (70.7%) — 35 / 35 / 36 |

Percentages are letter-graded artifact scores; letter grade `S` is the top band and is fixed in the rulebook.

`Repo/50` is tagged **held-out task-template variants**: 256/510 data-v2 rows share invariant
task-instruction 13-grams with these evaluation variants (e.g. `v2-multi-billing-1` vs eval
`v2-multi-billing-0`; only the variant number differs), with **zero code overlap**
(`v2b_leakage_audit.json`, `runs/V10_MC_GRADER_AUDIT.md` §5). It measures template transfer, not
generalisation to a new task family.

## Quarantined

- **Tools /42** (`multi_harness_tool_dev`): Stock 3/42 (7.1%), champion 26/42 (61.9%) —
  **quarantined for prompt overlap with training data**. Recorded in
  `CANONICAL_SCORES.json:quarantined` for completeness, never cited as a headline result.

## Unmatched local OOD diagnostics (RTX 5070 Ti, not judged)

Official local Airbench runs; recorded separately because the hardware and harness do not match the
judged suites above.

| Task | Official result | Wall | Note |
|---|---|---|---|
| Everyday files | **50% (6/12)** | 8m 06s | the 12/12 session-local `accepted` flags are a self-grade and are **not** cited |
| Hard coding test v2 | **33% (6/18)** | 1h 00m | loop guard fired on 8/18 long-horizon tasks; ledger confirms 12/18 `[UNABLE_TO_SOLVE]` |
