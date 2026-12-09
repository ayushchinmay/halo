# Modal reproduction — blocked at the spend limit

Date: 2026-12-08 UTC. Champion locked to **v2b**; no training experiments added.

## Blocker

Modal function execution is refused:

```
modal.exception.ResourceExhaustedError:
Workspace ac-YK7e5An2RbbDvBnCxhDhDr has exceeded its spend limit
```

This is a workspace-level spend cap, not a credit-balance or code error. `modal token info` and
`modal volume ls/get` still work; only function/GPU execution is blocked.

On 2026-12-08 the cap was reported raised, but **two consecutive** fresh attempts still failed
before app initialization (`--stage2-only`, then a cheap `--cache-only`); no additional GPU spend
was incurred. Modal's read-only billing report for 2026-12-01..now shows **$58.703** accrued
(2026-12-02 $13.9019, 2026-12-03 $44.8012; today's run may not be finalized). The bind is the
cap, not the remaining credit: the cap must be set **above current accrued spend plus headroom**
for workspace `ayushchinmay` (`ac-YK7e5An2RbbDvBnCxhDhDr`), e.g. $90, or removed.

## What completed

Step 1 (CPU) is complete:

- `core.autocrlf=true`; worktree diff is the 6 substantive eval/submission files plus the new
  repro artifacts (no CRLF noise). `ft-inkling` was created at `work` HEAD `6e2f41e6` and is an
  ancestor of/descends from `competition` `2ffbfc1`.
- `competition/inkling2/configs/sft_stage1.yaml`, `sft_stage2.yaml` (relative placeholders, no
  `/mnt/halo` paths).
- `competition/inkling2/reproduce_v2b.sh` (2 stages + 2 Halo streaming merges, optional
  `STAGE2_ONLY=1` resume) and `competition/inkling2/modal_reproduce_v2b.py` (B200, volume
  `inkling-cache`, 5-line dry run, `--cache-only`, `--stage2-only`).
- `competition/inkling2/verify_repro_merge.py` (120-key BF16 delta, block norms, non-attn probes).
- `competition/inkling2/eval/serve_and_eval.sh` (3 seeds 37/107/271, max-model-len 16384,
  tool-call/reasoning parsers, PID liveness, Multi-IF 8 workers) and `run_suite.py` now runs
  panel + coding + repo per seed.
- `competition/inkling2/modal_eval_matrix.py` (stock Multi-IF, v2b 3-seed, v2b public suites).
- Stock cached on `inkling-cache`: `/vol/models/Inkling-2-Mini`, 48 files, 20,191,650,149 bytes.

Step 2 reproduction:

| Stage | State | Exact numbers |
|---|---|---|
| Stage 1 SFT | **complete** | 27/27 steps, `train_runtime=221.2 s`, `train_loss=0.3181`, checkpoint-20 + checkpoint-27 |
| Stage 1 RNE merge | **complete** | `/vol/v2b-repro/stage1-merged` saved at 17:54:01 |
| Stage 2 SFT | **interrupted at 40/64** | last loss 0.08761 at step 40, LR 1.326e-05, epoch 0.6275; only `checkpoint-32`; no checkpoint-64 |
| Stage 2 RNE merge | **not run** | no `/vol/v2b-repro/v2b-repro`, no `merge_integrity.json` |

The final `v2b-repro` checkpoint does **not** exist, so the 120-key block norms cannot be measured
and the B200 eval matrix was not started. Stage-1 runtime 221 s + merge ~97 s + Stage-2 299 s
≈ 617 B200-seconds ≈ **$1.28** incremental before the limit stop.

## Next commands (after the limit is raised)

Stage 2 only, reusing the verified `stage1-merged` (no Stage-1 retrain):

```bash
export MODAL_CONFIG_PATH=/research/workspace/halo-inkling2-mini/runs/modal-auth/modal.toml
cd /research/whitecircle/Project1/halo-private
python competition/inkling2/modal_reproduce_v2b.py --stage2-only
```

This removes the incomplete `stage2-adapter`, reruns the exact 64-step Stage 2 from
`stage1-merged`, performs the final Halo streaming RNE merge, and writes
`/vol/v2b-repro/{repro_receipt.json,merge_integrity.json}`. Expected ~8–10 min, ~$1.2.

Then the B200 matrix, one phase at a time:

```bash
python competition/inkling2/modal_eval_matrix.py --phase stock_multi_if
python competition/inkling2/modal_eval_matrix.py --phase v2b_3seed
python competition/inkling2/modal_eval_matrix.py --phase v2b_public
```

Do not use the prior HF v2b numbers as B200 reproduction evidence. They are different hardware and
the B200 table is intentionally blank until `/vol/v2b-repro` exists.
