# Post-training SFT — 2026-12-02

Attention-LoRA SFT on `thinkingmachines/Inkling-2-Mini` @ `fcd43a4…`, one B200, rank 16 over
`q_proj/k_proj/v_proj/relative_position_bias/o_proj.linear` on the text tower. This is a training
run, not yet a capability result; the paired evaluation is Step 3.

## Run

| Property | Value |
|---|---|
| Modal app | `ap-ygwTrDmTENYVk5pjjknTuD` |
| Allocation | 1×B200, 8 cores, 64 GiB |
| Wall clock | 275.437 s (trainer runtime 215.3 s) |
| Steps / epochs | 27 / 3.0 |
| Final train loss | **0.3181** (mean over the run) |
| Last-step loss | 0.1578; steps 18–26 were 0.078–0.158 |
| Unmasked output tokens | 43,701 |
| Attended tokens | 243,852 |
| Throughput | 0.92 samples/s, 0.125 steps/s |
| Checkpoints | `checkpoint-20`, `checkpoint-27` |
| Final adapter | `checkpoint-27/adapter_model.safetensors` SHA-256 `af891496f996641a23008bd890ececa79bc908d3eeeee5b1faaff7467dcf3419` |
| Earlier adapter | `checkpoint-20/adapter_model.safetensors` SHA-256 `c7e8d99b74b1b19dd1756ef3ef635b3b4540c615f71d2536b67de7a449ff2052` |

The checkpoint also carries `adapter_config.json`, `scheduler.pt`, `trainer_state.json`,
`tokenizer.json`, `chat_template.jinja` and `processor_config.json`; `save_only_model: true` means no
optimizer shards.

## Data

| Item | Value |
|---|---|
| Train / dev | 66 / 22 trajectories |
| Tracks | coding 24/8, tool use 24/8, agentic 18/6 |
| Train file SHA-256 | `dcb188f692da80939cd1eb4092a82dac59def38d4ffbbfbb678f8d0b484d18cf` |
| Dev file SHA-256 | `daa1917030be4024a3fad493cbbe1f0fb882d68b44b8d7853ab3f44bab022c06` |
| Config SHA-256 | `21f90474aa7433fe4053a8d185cf269c151f7ee5f13194a5cd42dc3e18f1fb3d` |
| Generator | `posttrain/`, deterministic; oracle-verified; disjoint from all 24 eval and 60 pilot dev prompts |

## Cost

Rate-card estimate for 275.437 s at $0.00232788/s: **$0.641**. The provider billing API still returns
zero rows for this token, so no platform-reported figure is available. The authorized ceiling was
$6.00 and the computed bound $5.5869.

## What the log shows, and what it does not

- Loss falls from the first steps to 0.078–0.158 by epoch 2–3; `train_loss` 0.3181 includes warm-up.
- `mean_token_accuracy` logged 0.0 and `entropy` logged a constant 12.21 on every step. Those two
  metrics are not usable here; the loss and gradient norms (0.31–4.25) are the training evidence.
- Transformers warned that `modelopt` is not a quantization type it recognizes and "skipped the
  quantization"; Halo's loader is what dequantizes the release's experts for this single-GPU path.
  The warning is expected on this recipe, but it is recorded rather than waved away.
- No capability claim. The adapter has not been merged or served. Step 3 does both and reruns the
  exact 24-task suite and the 60-case panel.

## Paths on the volume

```
/mnt/halo/checkpoints/inkling2-posttrain-r16-a1/checkpoint-27/
/mnt/halo/checkpoints/inkling2-posttrain-r16-a1/checkpoint-20/
/mnt/halo/step2/sft-a1/sft.log
/mnt/halo/step2/data-a1/train.jsonl
```
