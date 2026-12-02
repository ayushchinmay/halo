# Paired result — stock vs adapted, 2026-12-02

Same model revision, same serving image, same decoding (temperature 0, seed 37), same 60-case
development panel and same 24-task coding/tool-recovery suite. Stock: `ap-3yyqPbCtRwQOsngStmNVLV`.
Adapted: `ap-UJBhUflrdJmmNcp1ZYhgNZ`.

## Side by side

| Metric | Stock | Adapted | Change |
|---|---|---|---|
| Coding suite success | **9/24 (37.5%)** | **20/24 (83.3%)** | **+11 net** |
| Coding tool errors | 21 | 8 | −13 |
| Coding tool calls | 237 | 198 | −39 |
| Coding completion tokens | 34,873 | 14,287 | −59% |
| Coding episode time (sum) | 172.0 s | 74.4 s | −57% |
| Mean coding episode | 7.17 s | 3.10 s | −4.07 s |
| Panel success | **60/60** | **56/60** | **−4** |
| Panel episode time | 93.4 s | 87.2 s | −6.2 s |
| Panel completion tokens | 19,437 | 17,963 | −7.6% |

## Coding by category

| Category | Stock | Adapted | Paired wins | Paired losses |
|---|---|---|---|---|
| fix | 1/6 | 5/6 | 4 | 0 |
| feature | 1/6 | 6/6 | 5 | 0 |
| multi-file | 2/4 | 3/4 | 1 | 0 |
| recovery | 3/4 | 3/4 | 1 | 1 (`recover-syntax`) |
| abstention | 2/2 | 2/2 | 0 | 0 |
| long | 0/2 | 1/2 | 1 | 0 |
| **Total** | **9/24** | **20/24** | **12** | **1** |

The predeclared coding rule passes: +11 net tasks, no category losing more than one. The one
regression is `recover-syntax`, where stock repaired a missing colon and the adapted model did not.

## Panel regression

Four cases regressed, all in `budgeted-kit`: `budgeted-kit-002`, `-003`, `-005`, `-009`.
Adapted solved 8/12 of that family against stock's 12/12; the other four families stayed 12/12.
The predeclared *clear regression* threshold (≥5 net regressions, or ≥3 cases stock solved and the
arm fails in all attempts) is **not** met, but the four-case loss is real and is recorded, not
smoothed away.

The panel remains saturated at stock (60/60), so its only useful signal is this regression. The
coding suite is the capability signal; the panel is the regression guard.

## What ran, in order

| Phase | App | Wall clock | Cost estimate |
|---|---|---|---|
| SFT, 1×B200, 27 steps | `ap-ygwTrDmTENYVk5pjjknTuD` | 275.4 s | $0.641 |
| Streaming merge, 1×B200 | `ap-0jOSdJWKpFfgAmBRca1oQy` | 62.5 s | $0.154 |
| Adapted paired eval, 1×B200 | `ap-UJBhUflrdJmmNcp1ZYhgNZ` | 564.8 s | $1.315 |
| **Step 2+3 total** | | | **≈ $2.11** |
| Stock baseline | `ap-3yyqPbCtRwQOsngStmNVLV` | 673.6 s | $1.568 |

Rate-card arithmetic; the provider billing API still returns zero rows for this token, so these are
not platform-reported totals. Merge output: 5 shards, 19,555,831,290 bytes, config SHA-256
`a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`.

## Decision

The target capability — coding, tool use and multi-step agentic work — improved clearly and
efficiently. The trade is a small constraint-satisfaction regression on a panel that stock already
saturates. Proceed to Step 4 (local parity and packaging) with this trade documented. If budget
allows, the next training iteration should lower the learning rate or add a small replay of the
pilot *train* constraint families to recover `budgeted-kit` while keeping the coding gain.

## Limits

- One training seed, one adapted checkpoint, development splits only.
- Four panel regressions against a saturated panel; no final-holdout claim.
- Coding suite is 24 tasks; the 12 wins / 1 loss pairing is descriptive, not an uncertainty interval.
- The merged model is served full-weight by vLLM's official Mini image; no Halo adapter-sync path.
- Cost is a rate-card estimate, not a provider-reported figure.
