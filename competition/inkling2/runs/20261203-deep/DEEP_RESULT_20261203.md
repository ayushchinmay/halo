# Deep benchmark — Stock vs v2b champion, 2026-12-03

Both arms use temperature 0, seed 37, one B200, the official `vllm/vllm-openai:inkling-2-mini`
image, and the same 1024-token completion cap. Raw summaries are in `compare.json`; per-row outputs
are `stock-*.json` and `champion-*.json`.

| Benchmark | Stock | v2b Champion | Change |
|---|---|---|---|
| HumanEval+ (164) | **48.78%** | **35.98%** | **−12.80 pp** |
| Held-out multi-file repo (50) | 22.00% | **70.00%** | **+48.00 pp** |
| Multi-harness tools (42) | 7.14% | **61.90%** | **+54.76 pp** |
| IFEval-style (20) | 55.00% | **80.00%** | **+25.00 pp** |

## Per-metric detail

| Benchmark | Arm | Solve % | Tool error % | Loop/cutoff % | Mean completion tokens |
|---|---|---|---|---|---|
| HumanEval+ | Stock | 48.78 | 0.00 | 34.76 | 414.9 |
| HumanEval+ | Champion | 35.98 | 0.00 | 46.95 | 511.5 |
| Repo 50 | Stock | 22.00 | 7.34 | 50.00 | 2,040.1 |
| Repo 50 | Champion | 70.00 | 1.66 | 0.00 | 459.6 |
| Tools 42 | Stock | 7.14 | 13.51 | 88.10 | 557.0 |
| Tools 42 | Champion | 61.90 | 10.59 | 19.05 | 210.8 |
| IFEval 20 | Stock | 55.00 | 0.00 | 60.00 | 112.2 |
| IFEval 20 | Champion | 80.00 | 0.00 | 30.00 | 100.2 |

## Multi-harness breakdown

| Harness | Stock | Champion |
|---|---|---|
| Hermes | 7.14% | 64.29% |
| Pi | 7.14% | 57.14% |
| OpenCode | 7.14% | 64.29% |

The champion generalizes across renamed tools and arguments; per-harness tool-error rates are
11.86%, 9.43% and 10.34%, and loop/cutoff rates 21.43%, 14.29% and 21.43%.

## The HumanEval+ regression is real

An earlier run without a second-definition stop scored the champion 14.63% and stock 37.80%;
adding `\n\ndef ` as a stop raised both to 35.98% and 48.78%. The regression survives the fix, so it
is not only truncation. The champion spends more tokens (511.5 vs 414.9) and cuts off more often
(46.95% vs 34.76%) on isolated function completion, while being dramatically better once a tool
loop or a repository is involved. This is the expected direction for chat/tool SFT, but it is a
genuine cost and must be disclosed, not averaged away.

## Apps and cost

| Run | App | Time | Estimate |
|---|---|---|---|
| Deep champion, full | `ap-JWm6APT1Lp8rs7BoEqiW9s` | 1,365.4 s | $3.18 |
| Deep stock, full | `ap-Yqa5V3alV9moWJVww2WYAa` | 1,630.2 s | $3.80 |
| HumanEval champion rerun | `ap-Nj0MP9uEwvhaBaek5RcDz4` | 810.2 s | $1.89 |
| HumanEval stock rerun | `ap-Redicv0SWqRpZey5CiADru` | 758.4 s | $1.77 |

## Decision

v2b is still the champion for the competition's coding/tool/agentic target: it wins the 24-task
gate, the 50-task multi-file suite, all three tool harnesses, and the instruction checks. HumanEval+
is the one deep benchmark where it loses, and the submission must say so. If a final recipe
iteration is available, a small replay of raw function-completion data is the obvious mitigation;
it should be tested against this same suite before promotion.
