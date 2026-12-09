# v4b result — full gate, not promoted

## Data fixes

- Removed all `step3-v3` reads from `phase1/make_local_data.py`; `V3` is gone.
- Removed `add_finish()` entirely; harness rows have no `finish` tool/call.
- Rebuilt `phase1/harness.jsonl` from `tooluse.cases()` + `agentic.cases()`, variants 0/1/2 only, balanced 42 Hermes + 42 Pi + 42 OpenCode = 126 rows.
- Preserved natural recovery: warehouse `NOT_FOUND`, calendar `CONFLICT`, payments `RETRYABLE`, and negative-approval `tool-ticket-1` escalation.
- v4b mix: 650 rows = 225 RFT + 50 scripted + 150 self-distill + 126 harness + 99 fresh v2; zero third-party rows; zero 8-gram eval drops.
- Audit: 650/650 nonzero labels/final span/terminal EOS; 126/126 harness rows end assistant JSON with no finish and no consecutive assistant turns; max length 4,073; zero >8192.

## Train / merge

- SFT: 82 steps, 574.3 s, loss 0.3675, checkpoint-82.
- CPU merge: 73.6 s, 19.56 GB, 5 shards.
- Checkpoint: `/mnt/halo/checkpoints/inkling2-v4b-sft-r16-merged`.

## Canary

| Suite | v4b | v2b matched first 10 | v2b full 42 |
|---|---:|---:|---:|
| repo solve | 8/10 (80%) | — | 70% |
| repo cutoff / finish | 0% / 100% | — | 0% / 100% |
| tools solve | 4/10 (40%) | 4/10 (40%) | 61.90% |
| tools cutoff / finish | 30% / 70% | 30% / 70% | 19.05% / 80.95% |

The matched comparison is a tie, so the canary was overridden and the full gate was run. The absolute 80.95% finish figure is a full-42-task baseline.

## Full frozen gate

| Suite | Stock | v2b | v4b | v4b gate |
|---|---:|---:|---:|---|
| coding_eval | 9/24 | 21/24 | **19/24** | fail (<20) |
| panel | 60/60 | 59/60 | 59/60 | pass (>=58) |
| HumanEval+ | 80/164 (48.78%) | 59/164 (35.98%) | **54/164 (32.93%)** | fail (<59) |
| v2_multi_file_dev | 11/50 (22.00%) | 35/50 (70.00%) | 34/50 (68.00%) | pass (>=34, 0% cutoff) |
| multi_harness_tool_dev | 3/42 (7.14%) | 26/42 (61.90%) | 26/42 (61.90%) | solve pass; **tool errors 11.52% > v2b 10.59%** |
| ifeval_style | 11/20 (55.00%) | 16/20 (80.00%) | 15/20 (75.00%) | pass (>=15) |

v4b fails three promotion conditions: coding 19/24, HumanEval+ 54/164, and tool errors worse than v2b.

## Decision

- **v2b remains champion.**
- v4b is not promoted and no retries/threshold changes were made.
- Full gate receipt: `runs/full-v4b-20261203T1440Z.json`.
- Three-seed v2b verification: `phase1/SEED_VERIFICATION.md`.
- No HF upload, X post, or `final_review` change.
