# v2 champion — 2026-12-03

## Fast gate

| Model | Coding suite | Panel | Tool errors | Completion tokens |
|---|---|---|---|---|
| Stock | 9/24 (37.5%) | 60/60 | 21 | 34,873 |
| SFT-v1 (66 records) | 20/24 (83.3%) | 56/60 | 8 | 14,287 |
| v2 SFT (510 records, 3 epochs) | 18/24 (75.0%) | 58/60 | 12 | 14,767 |
| v2 SMPO (final-turn pairs) | 16/24 (66.7%) | 58/60 | 9 | 10,299 |
| **v2b (v1 base + 1 epoch v2)** | **21/24 (87.5%)** | **59/60** | **1** | **7,824** |

v2b beats SFT-v1 by one task and stock by twelve, with a much lower tool-error count. It is the
champion. By category: fix 6/6, feature 6/6, multi-file 3/4, recovery 4/4, abstention 2/2, long 0/2.
The panel's only loss is one `budgeted-kit` case.

The 3-epoch v2 SFT overfit (final loss ~0.00086) and hit the 10-turn budget on tasks SFT-v1 solved;
the SMPO stage preferred the rejected final turns (`rewards/accuracies = 0`) and regressed further.
Both are recorded as negative results. v2b continues from the SFT-v1 merged base for one epoch at
LR 3e-5, which preserves the v1 policy while adding the harder multi-file and CLI data.

## Runs and cost

| Phase | App | Time | Estimate |
|---|---|---|---|
| v2 SFT, 192 steps | `ap-MWrxYNFFnac2TSz4fyORnc` | 1,054.7 s | $2.455 |
| v2 SFT merge | `ap-LnXVtB3JitMj9OVYjOqyib` | 40.2 s | $0.093 |
| v2 fast gate | `ap-x1T4XJJ4DbLhIsqpUvjLcf` | 389.2 s | $0.906 |
| v2 SMPO, 57 steps | `ap-Gnmua9zT7JuRHsyzJfGxdh` | 550.4 s | $1.281 |
| SMPO merge | `ap-CFjwAceRz1YZun0UO0hMtb` | 56.0 s | $0.130 |
| SMPO champion gate | `ap-Ih1g2k8xrIzLkdhJOGCG0C` | 589.5 s | $1.372 |
| v2b SFT, 64 steps | `ap-xribMoBLSM9v5MNruHxeSq` | 401.3 s | $0.934 |
| v2b merge | `ap-jdBCJgd145nDTGD5wyYA0U` | 34.0 s | $0.079 |
| **v2b gate** | `ap-yEZdNAWOdjlGPNsUZusaIE` | 478.6 s | $1.114 |
| **v2 total** | | | **≈ $8.36** |

Rate-card arithmetic, not provider-reported. The merged v2b checkpoint is 5 shards / 19,555,831,715
bytes, config SHA-256 `a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`.

## v2 data

644 verified trajectories, 510 train / 134 dev:

| Track | Train | Dev |
|---|---|---|
| Multi-file / algorithmic / CLI coding | 384 | 92 |
| Tool use, three harnesses | 72 | 24 |
| Agentic, three harnesses | 54 | 18 |

320 multi-file, 96 algorithmic, 60 CLI-recovery; 168 tool/agentic records across Hermes, Pi and
OpenCode. No teacher model or external API was used; every coding case fails hidden tests before the
repair and passes after, and every tool/agentic case verifies its final state.

## Decision

Promote v2b as the final champion. Run the deeper stock-vs-champion benchmark next: HumanEval+, the
held-out v2 multi-file dev suite, multi-harness tool calling, and the IFEval-style checks. Log every
metric to JSON before generating charts.

## Limits

- One continuation seed, one champion checkpoint; no final holdout beyond the v2 dev split.
- v2b wins by one coding task over SFT-v1; the panel difference is two cases. The 24-task suite is a
  screening gate, not a confidence interval.
- The long category remains 0/2.
- The SMPO stage did not learn a usable preference signal for tool trajectories; it is not part of
  the champion.
