# Halo EP2 smoke — prepared launcher and integrity observer

**Status: preparation only.** No Modal allocation has been made, no optimizer update has run on Halo, and no stock/adapted capability result exists. Everything below has been exercised on CPU with synthetic fixtures or validated as a static declaration; none of it is a training or inference result.

In the private competition checkout run these commands from `competition/inkling2`; in the development workspace run them from the workspace root. Create the client environment once with `python -m venv runs/halo-modal-cli-env`, then install `modal==1.3.1` and `PyYAML` into it. The remote Halo container keeps its own Python and package stack, so client versions are irrelevant there.

## Cloud admission is currently disabled — by design

`engineering/modal_ep2_admission.py` builds a real lazy Modal function and prints a local plan. `--launch` now **always refuses before it reads the stage or constructs any Modal object**:

```
REFUSED before plan or Modal access: no authenticated billing verifier, grant evidence,
saved $0 net limit, or enforceable all-in gross cap
```

The earlier revision accepted an operator-written JSON attestation and launched from it. That is withdrawn: a file the same process can author is not evidence of the provider's saved Spend limit, and `$0` net spend cannot be enforced by this repository. Re-enabling a launch path requires a verifier that reads the account/workspace limits through an authenticated provider API, plus a provider-side cap that actually stops spend. Until then the honest state is "prepared, not launchable".

`build_app()` still declares the intended shape, validated offline against the installed SDK:

- One same-node `B200:2` function, 8 CPU cores and 64 GiB RAM as request/limit pairs.
- Function timeout 900 s, startup timeout 300 s, `retries=0`, one container, no warm pool, single-use container.
- Modal Volume v2 `halo-mini-ep2-smoke` mounted at `/mnt/halo`. It is opened with `create_if_missing=False`, so a typo fails instead of silently creating an empty store.
- `secrets=[]`: no provider credentials, no W&B, no Hub publication. If the official checkpoint turns out to need authentication, the run stops and an approved scoped secret is configured — a host token is never copied in.
- Only three pinned inputs cross the boundary: `smoke.yaml`, `serialization-only.jsonl` and `audit_halo_sft.py`. No host checkout and no other workspace file is mounted.
- `actual_cost_usd` stays null until provider accounting is read. A timeout bounds the container, not storage retained afterwards.

`plan()` no longer prints a dollar figure. The withdrawn number was my own three-times list-rate arithmetic, not a quote, and it omitted image, storage, network and taxes; repeating it invites false confidence. Cost must be established from the provider's current rate card for the exact allocation before any spend.

## Integrity observer — `audit_halo_sft.py`

The observer wraps the *shipped* trainer rather than reimplementing training: it monkeypatches `halo.entrypoints.script.run_trainer` for the process, appends one `TrainerCallback`, then executes `scripts/training/sft.py` unchanged via `runpy`. It therefore trains exactly what the recipe trains.

Two `torchrun --nproc_per_node=2` phases, each in a fresh process, driven by `modal_ep2_inside.sh`:

1. `--phase first` — loads the pinned base, performs optimizer step 1, saves `checkpoint-1`, then sets `should_training_stop` so the phase ends at step 1.
2. `--phase resume` — a new process rebuilt from the same base, `--resume_from_checkpoint=true`, restoring weights, per-rank optimizer shards, scheduler and RNG; performs step 2 and saves `checkpoint-2`.

Per rank, every phase verifies:

- The config file hash, the dataset hash and the full pinned field set (Mini `fcd43a4`, EP2, ETP 1, lazy loading, frozen quantized experts, bf16 lowp, rank 16, alpha 32, attention-only regex, two steps, seed 42, `save_only_model: false`, `allow_optimizer_warm_restart: false`).
- Halo source version `1.3.0`, the SFT entry script hash, and `weights_read_at(model) == fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` — the loaded weights, not just the YAML.
- Stock topology: 24 hidden layers, loop span 6–18, three passes.
- Exactly 240 trainable attention factors (24 layers × 5 projections × A/B), each rank 16, none outside attention, no duplicates, all finite.
- All 24 physical expert layers hold both projections, NVFP4 on 0–19 and MXFP8 on 20–23, with `global_scale` present only for NVFP4; every bank tensor is non-trainable and byte-hashed.
- Per step: nonzero finite gradients on adapters, an optimizer step that was not skipped, a finite logged loss, and a strictly positive adapter delta.
- At each save: the checkpoint holds `trainer_state.json`, `scheduler.pt`, `optimizer_meta.pt`, both `optimizer_shard_*.pt`, both `rng_state_*.pth`; the adapter file carries exactly 240 factors whose config matches the recipe and whose bytes equal the live tensors.
- On resume, the freshly reloaded adapter bytes equal `checkpoint-1`, and that checkpoint's own artifacts pass the same checks.
- At the end of the phase, the frozen banks hash identically to the start.

`verify_phase()` reduces both ranks' journals into one record after each process exits; a missing event, a duplicate, a mismatched step or a diverging repeated save fails the shell script under `set -e`.

### What the observer does not establish

- No capability, quality or Hermes tool score. The dataset is eight synthetic serialization rows; a passing run only shows the frozen-bank path trains, saves and resumes.
- No local deployment or GGUF parity (see `REAL_GGUF_CACHE_GATE.md`).
- No provider cost, throughput or memory figure.
- The adapter-byte equality check assumes a training checkpoint writes adapters at live precision, as the Halo checkpoint docs state. If the trainer writes them at a different dtype the comparison fails closed; treat that as a finding to investigate, not a tolerance to relax.

## Local commands (exercised, no compute)

```bash
/opt/halo-mini-gguf-a1/env/bin/python -B -m unittest -v engineering.test_audit_halo_sft   # 15 tests
runs/halo-modal-cli-env/bin/python  -B -m unittest -v engineering.test_modal_ep2_admission # 6 tests
runs/halo-modal-cli-env/bin/python  -B -m engineering.modal_ep2_admission                 # local plan only
bash -n engineering/modal_ep2_inside.sh
```

The measurement half lives in the private checkout: `competition/inkling2/pilot/run_panel.py` (15 CPU tests in `pilot/test_run_panel.py`) drives one arm over the 60 staged development requests, executes declared tools against the deterministic `Replay`, grades with `pilot.grade`, and writes rows for `pilot.paired_panel`. It has been exercised only against a synthetic loopback oracle, never a model. Once a stock or adapted endpoint exists on the approved host, the two arms are:

```bash
python -B -m pilot.run_panel --endpoint http://127.0.0.1:<port>/v1 --model <served-id> \
  --arm stock --seed 37 --episodes runs/panel/stock-37.jsonl --rows runs/panel/stock-37-rows.json
```

Reducing a panel additionally requires the other arm at the same seed for every one of the 60 cases; `pilot.paired_panel` refuses anything partial.

The observer tests use real `torch` tensors and a real `AdamW` to show that a resumed fixture matches an uninterrupted two-step run, that adapter and loss events are emitted per step, that frozen-bank mutations are caught, and that nonfinite gradients, skipped optimizer steps, zero deltas, missing lineage and wrong layer formats are refused. They do not exercise Halo, CUDA, NVLink or EP collectives.

Regenerate the pinned stage once, into a new directory:

```bash
python -B -m engineering.ep2_preflight --stage runs/halo-setup-20261203 \
  --runtime-stage /mnt/halo/smoke-ep2-a2 \
  --recipe engineering/inkling2-mini-frozen-ep2-smoke.yaml
```

## Owner-labelled blockers

| Item | Owner | Exact next action |
|---|---|---|
| Modal identity | Operator | Finish `modal token new --profile halo-credit-only`; supervisor confirms profile identity without printing tokens |
| Billing admission | Operator | Confirm eligible grant remaining balance, expiry, B200 coverage, and that the workspace **net** Spend limit is saved at $0 |
| Launch verifier | Supervisor | Build a read-only check against the authenticated provider API for the saved limit and gross cap; keep `--launch` refused until it exists and is tested |
| Enforceable gross cap | Operator | Provider-side cap that stops spend, since a client-side budget cannot |
| All-in cost bound | Supervisor | Current rate card for B200:2 + CPU/RAM + image + storage retention; no invented figure |
| Delegation routing | Host profile owner | Expose nonsecret `ai-research` delegation/fallback settings; stale card overrides are history, not current API configuration |
| Capability evaluation | Evaluation owner | Development panel and stock baseline remain unrun; nothing here substitutes for them |
| Local endpoint | Operator | No stock or adapted Mini endpoint is reachable; the panel runner cannot produce a row without one |

No further literature review or GGUF diagnosis is needed to resolve this milestone.
