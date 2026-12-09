# v4 gate result — CANARY FAILED, NOT PROMOTED

## Training

- RFT: 225 fresh-generator v2b trajectories, 250 tasks × 4 rollouts, 955 s B200.
- Stock self-distill: 150 rows, 879/1,200 passing, 470 s B200.
- Mix: 633 rows, zero third-party rows, zero 8-gram eval overlaps, all 633 rows nonzero labels/final spans/terminal EOS.
- SFT: 80 steps, 682 s, train loss 0.3792, checkpoint-80.
- CPU merge: 70 s, 19.56 GB, 5 shards, config preserved.

## Canary (frozen 10 repo + 10 multi-harness)

| Suite | Result | v2b baseline | Gate |
|---|---:|---:|---|
| repo solve | 8/10 (80%) | 70% | passes solve |
| repo cutoff | 0/10 (0%) | 0% | passes cutoff |
| repo finish | 10/10 (100%) | 100% | passes finish |
| tools solve | 4/10 (40%) | 61.90% | **fails** |
| tools cutoff | 3/10 (30%) | 19.05% | **fails >20%** |
| tools finish | 7/10 (70%) | 80.95% | **fails below v2b** |

The tool failures were `tool-warehouse-3` (all three harnesses) looping to 8 turns with no final, plus the `tool-ticket-3` final-state mismatches. Tool-error rate was 25%.

## Decision

The required canary stop condition fired (`cutoff > 20%` and `finish < v2b`). The full 24/60/50/42/20/164 gate was **not run**. v4 is not promoted; v2b remains champion. No Phase 3 seeds/RFT/package work.

## Artifacts

- `phase1/runs/sft-v4-20261203T0835Z.json`
- `phase1/runs/merge-v4-cpu-20261203T0900Z.json`
- `phase1/runs/gate-v4-20261203T0905Z.json`
- `phase1/data-v4/train.jsonl`, `receipt.json`, `AUDIT_V4.json`
- `phase1/rft.jsonl`, `self_distill.jsonl`
- Checkpoint: `/mnt/halo/checkpoints/inkling2-v4-sft-r16-merged`
