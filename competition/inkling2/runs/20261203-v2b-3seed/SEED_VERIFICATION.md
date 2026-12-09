# v2b 3-seed verification

One B200 container, merged checkpoint `/mnt/halo/checkpoints/inkling2-v2b-merged`, frozen panel + 24-task coding suite.

| Seed | Coding | Panel | Coding tool errors | Completion tokens |
|---:|---:|---:|---:|---:|
| 37 | 21/24 | 59/60 | 1 | 7,751 |
| 107 | 21/24 | 58/60 | 1 | 7,522 |
| 271 | 21/24 | 58/60 | 1 | 7,484 |

- Coding success is stable at **0.875** across all three seeds.
- Panel range **58–59/60**; mean **58.33/60 = 0.972222**.
- Server ready 415.1 s; three seed runs 797.7 s total, about **127 s per seed**.
- One judge-shaped panel + coding rerun is therefore about **2.1 minutes**, well under 30 minutes.
- Receipt: `runs/seeds-v2b-20261203T1500Z.json`.
