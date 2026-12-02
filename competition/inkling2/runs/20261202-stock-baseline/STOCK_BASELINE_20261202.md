# Stock baseline — 2026-12-02

`thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, one B200,
`vllm/vllm-openai:inkling-2-mini`, temperature 0, seed 37. This is the untouched model; no adapter
was loaded and no training ran.

## Run

| Property | Value |
|---|---|
| Modal app | `ap-3yyqPbCtRwQOsngStmNVLV` |
| Allocation | 1×B200, 8 CPU cores, 64 GiB |
| Function wall clock | 673.632 s |
| Server ready (image pull + model load) | 405.120 s |
| Serving | `vllm serve thinkingmachines/Inkling-2-Mini --revision fcd43a4… --tensor-parallel-size 1 --moe-backend triton --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser inkling --reasoning-parser inkling --gpu-memory-utilization 0.85` |
| Generation throughput | ~201 output tok/s at 244 prompt tok/s (server log, one request) |

## Panel — 60 dev cases

**60/60 successes.** Every family scored 12/12: `combined-remainders`, `budgeted-kit`,
`stable-priority-order`, `reservation-recovery`, `ambiguous-record`. 93.409 s of episode time,
23,077 prompt tokens and 19,437 completion tokens. Zero timeouts, zero failures, zero redundant
calls.

The panel is **saturated at stock**, so it cannot support an improvement claim under the
predeclared decision rule. Its 60/60 result is a regression guard, not a capability signal.

## Coding and tool-recovery suite — 24 held-out tasks

**9/24 successes (37.5%).** 237 tool calls, 21 tool errors, no timeouts, 423,312 prompt tokens and
34,873 completion tokens.

| Category | Success | Tasks |
|---|---|---|
| fix | 1 | 6 |
| feature | 1 | 6 |
| multi-file | 2 | 4 |
| recovery | 3 | 4 |
| abstention | 2 | 2 |
| long | 0 | 2 |

The stock model can read files and emit well-formed calls, but it repairs only one of six
single-function bugs and none of the two multi-file end-to-end tasks. Tool errors (21) include
ambiguous edits, missing directories, and wrong arguments. This is the useful development signal.

## Cost

Rate-card estimate for the measured 673.632 s at $0.00232788/s (B200 + 8 cores + 64 GiB):
**$1.568**. The provider billing API returned zero rows for this token, so the platform-reported
total is not available; the receipt keeps `actual_cost_usd: null`. Volume storage remains inside the
included 1 TiB. The authorized ceiling was $11.00 and the computed bound $10.4755.

## Serving-image finding (blocking, resolved)

`public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249` **cannot serve this model**. `Dockerfile.vllm`
pins the image to vLLM's `inkling-2-small` base, whose Transformers is 5.22.2; Mini's
`model_type: inkling2_loop` was added in Transformers 5.24.0. The server rejects the config with
"Transformers does not recognize this architecture". Both ECR tags resolve to the same config digest.

The baseline therefore uses vLLM's official day-0 image, `vllm/vllm-openai:inkling-2-mini`, which
contains the loop implementation. `--quantization inkling2` is omitted because that flag is a
Halo-image extension; vLLM auto-detects the checkpoint's `modelopt` NVFP4 quantization. The model
revision is still pinned explicitly because the cached snapshot has no `refs/main`.

Any later step that requires Halo's weight-sync or adapter-serving patches must account for this:
the official Mini image is not the Halo vLLM image. Step 3's merged checkpoint is served
full-weight, so it does not need those patches.

## What this does not show

- No adapted model, no paired comparison, no promotion decision.
- The 60-case panel is too easy; 60/60 does not mean the model is generally capable.
- The coding suite is a 24-task development screen, not a final holdout.
- Cost is a rate-card estimate, not a provider-reported figure.
