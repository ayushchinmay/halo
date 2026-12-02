# EP2 frozen-bank SFT smoke — 2026-12-02

Two optimizer steps of rank-16 attention LoRA on `thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, expert-parallel across two B200s, frozen NVFP4 (layers 0–19) and MXFP8 (layers 20–23) banks. **This is training integrity plus save/reload/resume evidence. It is not a capability score** — there is no evaluation, no baseline comparison, and no claim that the model improved.

## What actually ran

| Phase | Process | Optimizer step | Loss | Max abs gradient | Adapter file |
|---|---|---|---|---|---|
| first | fresh `torchrun --nproc_per_node=2` | 1 | 9.6004 | 0.5078 | `b5e8d879…` |
| resume | **separate** `torchrun`, restores checkpoint-1 | 2 | 9.7262 | 0.3750 | `9cdc1ee6…` |

Both ranks agree on the adapter digest and report `frozen_unchanged: true` and `loaded_base_revision_verified: true`. Loss rose slightly between steps (9.60 → 9.73) on different batches; two steps say nothing about learning.

Resume is the part that matters: the second phase launched a new process, rebuilt the same base from the pinned revision, restored adapter + optimizer shards + RNG state + scheduler from `checkpoint-1`, skipped the consumed input, performed exactly step 2, and saved `checkpoint-2`. The adapter hashes at the end of phase 1 and the start of phase 2 are identical (`k_proj/B` = `e32fe052…`), so state was genuinely restored rather than silently re-initialised.

`checkpoint-1` carries `optimizer_meta.pt`, `optimizer_shard_00000.pt`, `optimizer_shard_00001.pt`, `rng_state_0.pth`, `rng_state_1.pth`, `scheduler.pt`, `trainer_state.json`, and 240 adapter factors — nothing else trainable.

## Runtime, measured not assumed

| Property | Value |
|---|---|
| Halo source | `1.3.0` (`/workspace/halo`) |
| torch / transformers / peft / trl | `2.11.0+cu130` / `5.24.1` / `0.22.0` / `1.14.2` |
| GPUs | 2 × B200, capability (10, 0), ~177 GiB free each |
| CUDA peer access | true (both directions) |
| Local HBM copy | 2959 GiB/s |
| Peer (cross-GPU) copy | 692 GiB/s |
| `nvidia-smi topo -m` | exit 255 — unsupported here; interconnect judged by measured bandwidth instead |
| Wall clock, both phases | 198 s |

692 GiB/s cross-device against 2959 GiB/s local is NVLink-class, not PCIe (~25–50 GiB/s), which is what EP2 requires.

## Why four attempts were needed (all failures were in our harness, none in Halo)

| # | Failure | Cause | Fix |
|---|---|---|---|
| 1 | image builder rejected | pinned client 1.3.1 supports builders ≤ `2025.06`; workspace default is newer | `MODAL_IMAGE_BUILDER_VERSION=2025.06` |
| 2 | `serialized=True` refused | client Python 3.13 vs image Python 3.12 | run the launcher from a 3.12 client (`uv venv --python 3.12`) |
| 3 | `numpy()` on a tensor subclass | Halo wraps LoRA params in **DTensor**; our hasher hashed them directly | `plain()` unwraps via `full_tensor()` before hashing |
| 4 | stage `mkdir` FileExistsError | the stage holds pinned inputs *and* outputs; freshness is per attempt | allow existing stage, re-hash inputs, per-attempt logs |

Attempts 1–4 cost an estimated $1.28 in total (see below); the first three aborted before model load.

## Cost

| Item | Estimate |
|---|---|
| prefetch (117 s CPU-only) | $0.010 |
| attempt 3 (91 s, failed after preflight) | $0.40 |
| attempt 4 (198 s, complete) | $0.87 |
| **estimate** | **≈ $1.28** |
| **platform-reported** | **$1.4495** (6 hourly rows, workspace `ayushchinmay`, since 2026-12-01) |

The per-item figures are rate-card arithmetic on measured wall clock. The platform's own billing report is the authority for the total and came in 13% above the estimate — image unpack and volume traffic are billed outside the two containers' wall clock. Against the authorised $8.02 ceiling this is 18% consumed.

## Reproduction

```bash
# CPU-only: snapshot the pinned checkpoint into the volume (~$0.01)
python -m engineering.modal_ep2_admission --prefetch \
  --authorized-ceiling-usd 0.08 --receipt <new-receipt>.json

# B200:2: two audited steps with a resume across processes (~$0.87)
python -m engineering.modal_ep2_admission --run-smoke --attempt <n> --gpu-seconds 1500 \
  --authorized-ceiling-usd 7.52 --receipt <new-receipt>.json
```

Requires `MODAL_CONFIG_PATH` pointing at a gitignored project-local config. The receipt's `training_integrity_verified` is computed by `integrity_claim()` from the per-rank records; it requires two ranks per phase, unchanged frozen banks, a verified base revision, `step 1` then `step 2`, one agreed adapter digest per phase, and **different** digests between phases.

## What this does not show

- No evaluation, no stock-vs-adapted comparison, no panel rows.
- No deployment check: the adapter has not been loaded into a served endpoint or through the Hermes tool loop.
- No learning claim from two steps at lr-scaled defaults.
- `checkpoint-2` is not published as a model artifact; it lives on the Modal volume `halo-mini-ep2-smoke`.
