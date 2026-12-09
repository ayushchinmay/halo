# HF Jobs cycle — v2b remains champion

## Step 0 — HF Jobs confirmed

- One dry-run only: job `6b11e30c9a452457e18635b3`, `rtx-pro-6000`.
- GPU: NVIDIA RTX PRO 6000 Blackwell, 97,887 MiB.
- Halo image: `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`; transformers 5.24.1.
- Inkling-2-Mini loaded at 49.16 GB parameters; SFT completed and wrote a PEFT checkpoint.
- Private HF repo push confirmed (`ayushchinmay/halo-mini-hf-private-smoke`).
- Cost: 856 s × $2.75/h = **$0.65**.

## Step 1 — HumanEval+ fence diagnostic (negative)

| Protocol | Solve | Cutoff | Fenced |
|---|---:|---:|---:|
| Frozen 1,024-token boundary protocol | 59/164 (35.98%) | 46.95% | n/a |
| 2,048 cap, closing-fence + code-boundary stop | **21/164 (12.8%)** | **89.63%** | **0%** |

v2b emitted zero markdown fences, so the "stop after code fence" rule degenerates to a 2,048-token cap. The longer cap produces **more** cutoff and fewer solves. This protocol is rejected; the original boundary protocol stays.

Job `6b11f36a9a452457e186463f`; cost 1,342 s × $2.75/h = **$1.03**.

## Step 2 — Length-aware self-distillation

- 300 verifiable specs × 8 v2b rollouts = 2,400 samples; 299 specs had at least one correct sample.
- Training set: 299 shortest-correct rows + 128 v2b anchor rows = 427 rows (30.0% anchors).
- Fresh attention LoRA on merged v2b, LR 1e-5, 1 epoch, 54 steps, loss 1.208.
- CPU streaming merge succeeded.

| Suite | v2b | self-distill | Gate |
|---|---:|---:|---|
| Coding | 21/24 | 21/24 | pass |
| Panel | 59/60 | **57/60** | fail (<58) |
| HumanEval+ | 59/164 | 62/164 | pass |
| v2_multi_file_dev | 35/50 | **33/50** | fail (<34) |
| multi_harness tools | 26/42, 10.59% err | 26/42, 9.70% err | pass |
| IFEval | 16/20 | **13/20** | fail (<15) |

**Not promoted.**

The 0.5 linear-interpolation arm could not be scored: its 19.5 GB bucket write did not persist (only temp/partial files), so the served model was absent and the gate failed with `vllm did not become ready`. It is **untested**, not a model result.

## Step 3 — Offline GRPO

- 300 single-turn verifiable prompt groups, G=8; no tool-role messages.
- Reward: +1 correct, length penalty above median correct length, -1 repeated passages.
- 75 optimizer steps, LR 5e-6, loss 0.3555, 509 s.
- CPU merge failed twice on bucket writes; merged locally and uploaded to private `ayushchinmay/offline-grpo-v2b-merged`.

| Suite | v2b | GRPO | Gate |
|---|---:|---:|---|
| Coding | 21/24 | 22/24 | pass |
| Panel | 59/60 | **57/60** | fail (<58) |
| HumanEval+ | 59/164 | 59/164 | pass (tie) |
| v2_multi_file_dev | 35/50 | 35/50 | pass |
| multi_harness tools | 26/42, 10.59% err | 27/42, 10.19% err | pass |
| IFEval | 16/20 | **14/20** | fail (<15) |

**Not promoted.**

## Stop rule

Nothing beat v2b on the full frozen gate. Step 4 (3-seed promotion) was not run; v2b remains champion. No HF/X/public upload or `final_review` change.

## HF spend

| Job | GPU/CPU | Running | Cost |
|---|---|---|---:|
| Halo smoke | rtx-pro-6000 | 856 s | $0.65 |
| HE fence attempt 1 | rtx-pro-6000 | canceled | $0.00 |
| HE fence attempt 2 | rtx-pro-6000 | 1,342 s | $1.03 |
| Self-distill rollouts | rtx-pro-6000 | 1,831 s | $1.40 |
| Self-distill SFT | rtx-pro-6000 | 676 s | $0.52 |
| Self-distill gate 1 (config error) | rtx-pro-6000 | 946 s | $0.72 |
| Self-distill gate 2 | rtx-pro-6000 | 2,093 s | $1.60 |
| Interp gate (missing model) | rtx-pro-6000 | 902 s | $0.69 |
| GRPO train | rtx-pro-6000 | 509 s | $0.39 |
| GRPO gate | rtx-pro-6000 | 2,096 s | $1.60 |
| CPU merges/interpolation/uploads | cpu-performance | ~1,100 s | $0.71 |

**Total HF Jobs spend: $9.33 of $60.** The larger cost came from idle/serving time, not training; the next cycle should pin `--max-model-len` to the suite requirement and batch requests where possible.
