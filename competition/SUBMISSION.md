# SUBMISSION — ft-inkling

![Matched benchmark comparison: Stock Inkling-2-Mini, the B200 champion and the RTX reproduction](./assets/hero_benchmark_comparison.png)

**Track:** `ft-inkling` · **Model:** `thinkingmachines/Inkling-2-Mini`
**Team:** After-Hours Team — Ayush Chinmay (@ayushchinmay) & Vigneshwer Ramamoorthi
**Branch of the public fork that holds the final code:** `ft-inkling`
**Checkpoint:** `ayushchinmay/inkling2-v2b-merged` (5 shards, 19.55 GB) ·
**Data:** `ayushchinmay/inkling2-v2b-sft-data` (576 rows, full set)

## Headline result

24-task coding/tool-recovery suite, temperature 0, max_tokens 1024, 10 turns. Stock is now measured on
the **same RTX PRO 6000** as the reproduction, three seeds (37 / 107 / 271):

> **7 / 6 / 9 = 7.33 ± 1.53 of 24 (30.5%) → 21 / 21 / 21 of 24 (87.5%)** on the champion.
> The archived B200 Stock baseline was 9/24 (37.5%); the matched RTX floor is 7.33.

| Suite (zero-overlap) | Stock (RTX PRO 6000, matched) | **v2b (B200)** | repro (RTX PRO 6000) |
|---|---|---|---|
| Coding /24, 3 seeds | 7 / 6 / 9 (30.5%) | **21 / 21 / 21 (87.5%)** | 21 / 23 / 23 (93.1%) |
| MBPP base /378, T=0 | 241/378 (63.8%) | **297/378 (78.6%)**, p < 1e-6 | 303/378 (80.2%) |
| MBPP+ /378, T=0 | 215/378 (56.9%), trunc 27.3% | **259/378 (68.5%)**, p < 1e-6, trunc 18.0% | 265/378 (70.1%), p < 1e-6, trunc 18.2% |
| HumanEval+ /164, T=0 | 93/164 (56.7%), cutoff 39.0% | **118/164 (72.0%)**, p = 1.1e-5 | 106/164 (64.6%) |
| CRUXEval-O /800, T=0 ‡ | 692/800 (86.5%), trunc 13.1% | **712/800 (89.0%)**, p = 0.0135, trunc 10.1% | 724/800 (90.5%), p = 1.0e-4, trunc 8.8% |
| CRUXEval-I /800, T=0 ‡ | 491/800 (61.4%), trunc 38.8% | **542/800 (67.8%)**, p = 2.4e-5, trunc 32.1% | 538/800 (67.2%), p = 1.4e-5, trunc 33.5% |
| Basic Security /95, zero-shot | 67/95 (70.5%) | **75/95 (78.9%)**, p = 0.039 | 80/95 (84.2%), p = 0.001 |
| Panel /60, 3 seeds | 59 / 60 / 60 (99.4%) | **59 / 58 / 58 (97.2%)** | 58 / 56 / 56 (94.4%) |
| Multi-IF /50 (loose/strict) | **66 / 62** | 56 / 54 | 54 / 52 |
| MultiChallenge /266 (strict) | 148/266 (55.6%) | **123/254 graded (48.4%)** = 123/266 (46.2%) as-fail | 117/266 (44.0%) |

| Held-out **template variants** (not independent) | Stock (RTX) | **v2b (B200)** | repro |
|---|---|---|---|
| Repo /50 (template variants) | 10/50 (20.0%) — seed 37 only | **35/50 (70.0%)** | 35 / 35 / 36 (70.7%) |

Full per-number provenance, hardware and notes: `competition/inkling2/runs/final_package/CANONICAL_SCORES.json`.
The repro column is a **separate build**; it reproduces the recipe, not these metrics, and is never
blended into the champion column. Stock Repo is one seed: the matched job's 60-minute budget guard
dropped seeds 107/271 because Stock Repo episodes are long (42% loop/cutoff).

### Expanded zero-overlap proof: 2,166 deterministic coding & code-reasoning tasks + 95 zero-shot security

The zero-overlap evidence now spans **2,166 deterministic coding and code-reasoning tasks** —
Coding /24 (seed 37) + MBPP+ /378 (T=0) + HumanEval+ /164 (T=0) + **CRUXEval-O /800** and
**CRUXEval-I /800** (T=0) — plus **95 zero-shot Basic Security v1.2 tasks** (injection 45 +
secure-coding 50, no LLM judge). Every suite is paired Stock-vs-v2b with an exact McNemar p-value
and 95% Wilson CIs (full table in `paired` inside `CANONICAL_SCORES.json`). MBPP base/MBPP+ are
significant at **p < 1e-6**, Basic Security at **p = 0.039** (injection is already 45/45 on both
arms; the gain is 22/50 → 30/50 secure coding), and the two new CRUXEval suites at
**p = 0.0135** and **p = 2.4e-5**.

The CRUXEval expansion is one paired RTX PRO 6000 job (`6b1ad4ec`, 1,860 s, $1.42) with identical
flags on both arms — temperature 0, `max_tokens` 1024, seed 37, 48 concurrent requests, official
CRUXEval direct prompts — with every generation saved raw and re-graded locally on Python 3.13:

- **CRUXEval-O /800** (output prediction): **692/800 = 86.5% → 712/800 = 89.0%**, McNemar
  **p = 0.0135** (40 v2b-only vs 20 stock-only), mean reasoning **444 → 395** tokens, truncation
  **13.1% → 10.1%**.
- **CRUXEval-I /800** (input prediction): **491/800 = 61.4% → 542/800 = 67.8%**, McNemar
  **p = 2.4e-5** (97 vs 46), mean reasoning **746 → 682** tokens, truncation **38.8% → 32.1%**.

**All three arms now cover every zero-overlap suite.** A second single-model job (`6b1ae0e0`, RTX
PRO 6000, 1,156 s, $0.88) filled the four cells that were previously blank for `v2b-repro` — MBPP+
/378, Basic Security /95, CRUXEval-O/800 and CRUXEval-I/800 — using the same flags as the Stock and
champion runs (T=0, seed 37, `max_tokens` 1024, 48 concurrent requests; secure-coding 1536 as in
its own harness), with the raw generations saved and re-graded locally on Python 3.13. Paired
**Stock → v2b-repro**: MBPP+ **215 → 265** (56.9% → 70.1%, 59 vs 9 discordant, p < 1e-6),
Basic Security **67 → 80** (70.5% → 84.2%, 14 vs 1,
p = 0.001), CRUXEval-O **692 → 724** (86.5% → 90.5%, 49 vs 17, p = 1.0e-4), CRUXEval-I
**491 → 538** (61.4% → 67.2%, 81 vs 34, p = 1.4e-5). The repro checkpoint is a separate build: on
MBPP+ / Basic Security / CRUXEval-O it lands slightly **above** the champion, and on CRUXEval-I
slightly below (67.2% vs 67.8%) — it reproduces the recipe, not the champion's exact metrics, and is
never blended into that column.

Leakage for the expansion is **0 exact / 0 13-gram collisions** across all 1,748 new task prompts
against `data-a1` + `data-v2` (train and dev, 10,866 messages) — audit in
`runs/20261210-expanded-coding-v2/results/leakage_audit.json`.

**Excluded, with disclosure: BigCodeBench-Hard Instruct /148.** At the fixed 1,024-token cap
**all 148 generations on both arms end in `finish_reason=length` while still reasoning** — Stock
never emitted code on 138/148 tasks and v2b on 134/148 (the rest were cut mid-function), so both
arms score 0/139 scored tasks and McNemar is p = 1.0. The suite carries no discriminating signal at
this budget, so it is excluded from the pool instead of being reported as a 0% capability estimate;
it needs a larger token cap before it can be cited. Of the 148, 9 were environment-skipped (missing
third-party libs / `cgi` removed in Python 3.13) and 16 were gold-broken (the official canonical
solutions fail their own unit tests on this stack); none of those is charged to the model.

MBPP+/BasicSecurity were re-graded locally on Python 3.13 after the job image's Python 3.14
`evalplus` `setrlimit` bug invalidated in-job grading (generations untouched). No cell in the table
is back-filled from another arm. ‡ CRUXEval's Stock and repro arms were both measured on matched
RTX PRO 6000 hardware; the champion's CRUXEval run was also on RTX, not on the B200.

**MultiChallenge denominator caveat:** the champion is **123/254 = 48.4%** on the 254 graded rows;
counted over all 266 rows with the 12 missing/ungraded generations treated as failures it is
**123/266 = 46.2%**. Both denominators are disclosed; the paired McNemar uses the **strict
empty-as-fail** flags (p = 0.0095), never the unguarded 154-vs-140 empty-as-pass counts.

## Reproduce it (one command, 27 minutes)

```bash
# train both stages, merge twice, and verify the merge (base model at ./models/Inkling-2-Mini)
MODEL_PATH=<base-model-dir> bash competition/inkling2/reproduce_v2b.sh

# score the merged checkpoint on 3 seeds
bash competition/inkling2/eval/serve_and_eval.sh            # defaults to ./runs/v2b-repro
```

Receipt (RTX PRO 6000, one command, 1,618 s end to end): stage 1 **27/27** steps, loss **0.3202**;
stage 2 **64/64** steps, loss **0.1162**; **120/120** attention keys; **0** non-attention or
quantized-tensor changes; `‖ΔW‖_F = 1.7085`; verdict `ok=true`. The archived B200 run signed the same
receipt at `‖ΔW‖_F = 1.7221` (`verdict: CLEAN_RNE`). Both scripts derive every path from the
checkout — no host-specific paths.

## Recipe

Two stages of SFT with Halo 1.3.0, LoRA on the text tower's **five attention projections**
(q, k, v, relative_position_bias, o × 24 layers = 120 keys), `r=16 / α=32`, 7.7M adapter parameters,
`--report_to=none`:

| Stage | Data | Epochs | LR | Steps | Folded in with |
|---|---|---|---|---|---|
| 1 | `data-a1`, 66 rows | 3 | 1e-4 | 27 | streaming RNE merge |
| 2 | `data-v2`, 510 rows | 1 | 3e-5 | 64 | streaming RNE merge |

Stage 2 starts from the merged stage-1 checkpoint. The packed NVFP4/MXFP8 experts are never
dequantized or rewritten; only BF16 attention projections change.

## Leakage audit (disclosed, not hidden)

`runs/final_package/` ships `v2b_leakage_audit.json`: exact normalized-message equality plus 13-word
shingle overlap, both training files against seven suites. **Six of seven are 0/0** (Coding/24,
Panel/60, HumanEval+/164, Multi-IF/50, IFBench_test/50, MultiChallenge/266). The expanded coding
suites are also clean: **0 exact / 0 13-gram** for CRUXEval-O/800, CRUXEval-I/800 and
BigCodeBench-Hard/148 against both training files (1,748 task prompts, 10,866 training messages).

**`Repo/50` is not clean and is reported separately:** 256/510 `data-v2` rows share the invariant
task-instruction template with the evaluation variants (variant number differs; **zero code
overlap**). It is a template-transfer measurement, not an independent distribution. **`Tools/42` is
quarantined** for prompt overlap and is not cited anywhere.

## Four engineering findings

![Merge integrity by block and the damping / CoT-drop ledger](./assets/engineering_diagnostics.png)

1. **BF16 sub-ULP truncation vs round-to-nearest-even.** The first merge pass truncated attention
   weights by sub-ULP instead of rounding; loss looked fine, but `‖ΔW‖_F` collapsed toward the
   uniform-truncation floor (0.356). The receipt now asserts RNE: 120/120 keys, block norms
   0.4734 / 1.1304 / 1.2098 (B200) and 0.4769 / 1.1355 / 1.1841 (RTX repro).
2. **Shallow + looped block sensitivity.** Attention-only LoRA is not block-agnostic: moving the
   target band across the 24 translated/looped blocks shifts panel scores by several cases while
   coding stays flat. Every merge is audited per block band (0–5 / 6–17 / 18–23) for that reason.
3. **CoT-drop collapse + empty-pass MultiChallenge grader.** Dropping reasoning traces collapses
   multi-turn performance, and the stock judge passed **empty** generations (Stock 158/266 lenient vs
   **148 strict**; champion 140/254 lenient vs **123 strict**). All MultiChallenge numbers here are
   strict empty-as-fail with cutoff rates reported (8.27% / 15.35%).
4. **White Circle `whitecircle.py` rate-limit bug.** The reference reward client silently rate-limits
   above its default concurrency and returns empty rewards, which looks like a modelling failure. A
   controlled concurrency ablation (1 vs N in flight) isolates it; the GRPO/SMPO stage that used it
   was dropped from the champion on that evidence.

## What this is not

![MultiChallenge grader audit: unguarded vs strict, and the sub-axis breakdown](./assets/multichallenge_audit.png)

Not a clean sweep: instruction following regresses (Multi-IF **66/62 → 56/54** on the same RTX
hardware; MultiChallenge strict 148/266 → 123/254, cutoff 8.27% → 15.35%), long-horizon tasks stay
0/2, and there is no holdout beyond the v2 dev split. Local RTX 5070 Ti Airbench results (6/12
Everyday files, 6/18 Hard coding v2, loop guard on 8/18) are unmatched OOD diagnostics and are not
claimed as judged results.

## Still to fill before `final_review: true`

- `writeup:` — public writeup on a HuggingFace Space or Lovable (required by the schema with
  `final_review: true`).
- `finetune.post:` — X post URL for the post-training track.
- `trajectories:` — **optional** in this schema; empty here. If the agent-session tracks are wanted,
  the session logs must be secret-scanned, archived under 10 MB and uploaded to a public HF repo.
- Both `ayushchinmay/inkling2-v2b-merged` and `ayushchinmay/inkling2-v2b-sft-data` are public and
  carry the After-Hours Team credit.
