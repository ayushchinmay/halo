# Halo EP2 launcher — preparation, not a training result

In the private competition checkout, run the commands below from `competition/inkling2`; in the development workspace, run them from the workspace root. On a fresh checkout first create `runs/halo-modal-cli-env` with `python -m venv runs/halo-modal-cli-env`, then install `modal==1.3.1` and `PyYAML==6.0.3` with that environment's pip. Use `runs/halo-modal-cli-env/bin/python` for rendering too if no separate render environment exists. Client dependency wheels must match the client's Python version; the older hash-pinned CPU render requirements are specific to CPython 3.13. The remote Halo container retains its own Python and package stack.

## Implemented setup

`engineering/modal_ep2_admission.py` declares a real Modal function using the pinned Halo 1.3.0 Blackwell image. Its default invocation validates input hashes and prints a local plan without cloud access. An explicit `--launch` requires a recent, operator-reviewed redacted admission JSON and a new local receipt. Local attestation validation is **not** authenticated verification of billing and cannot itself enforce provider limits.

- One same-node `B200:2` function; 8 CPU cores and 64 GiB RAM with request/limit pairs, 128 GiB requested ephemeral disk.
- Function timeout 900 seconds, startup timeout 300 seconds, internal trainer timeout 600 seconds. No retries; one container maximum; no warm pool; single-use container.
- Persistent Modal Volume v2 `halo-mini-ep2-smoke` mounted at `/mnt/halo`. The exact remote stage `/mnt/halo/smoke-ep2-a2` must not already exist. An existing attempt is never overwritten or automatically retried.
- Only the small pinned serialization inputs and trusted in-container script are passed. No host source checkout, credential files or provider secrets are mounted. `secrets=[]`; no W&B or Hub publication. If the official model requires authentication, stop and configure an approved scoped secret rather than copying a host token.
- Before model loading: inspect GPU identities, NVLink topology, both directions of CUDA peer access, Blackwell capability and at least 80 GiB free memory per rank. Record package versions and SFT source hash.
- Preserve `preflight.log`, `runtime.json`, `training.log`, checkpoint files and `execution.json` on the volume. Commit outputs in a `finally` block for ordinary exits/exceptions. A hard platform termination may prevent the final commit: recover the volume and provider logs explicitly; never assume output durability from an allocation alone.
- Record app ID locally before the remote call. `actual_cost_usd` stays null until provider accounting is observed. Exit zero is **not** training integrity acceptance.

The standard planner currently prints **$11.904 as a conservative compute-only planning envelope** (three times 900-second list-rate compute). This is not a provider quote or all-in bound. It excludes image/build, storage retention, network, taxes and future calls. The remote function is not a premium Sandbox; the 3x planning factor is conservative, not an assertion about its actual billed multiplier. Reconfirm pricing and include startup, idle time and ongoing storage in the reviewed all-in attempt bound. The provider must have a verified gross cap as well as the saved $0 net Spend limit. A launcher timeout does not cap continued volume storage fees. Do not launch if the account cannot enforce credit-only spending.

## Local commands (already exercised, no compute)

From the Halo workspace:

```bash
runs/halo-modal-cli-env/bin/python -B -m engineering.modal_ep2_admission
runs/halo-modal-cli-env/bin/python -B -m unittest -v engineering.test_modal_ep2_admission
bash -n engineering/modal_ep2_inside.sh
```

If preparing a fresh clone, generate the exact stage once (existing stages are refused):

```bash
python -B -m engineering.ep2_preflight --stage runs/halo-setup-20261202 --runtime-stage /mnt/halo/smoke-ep2-a2 --recipe engineering/inkling2-mini-frozen-ep2-smoke.yaml
```

Use an environment containing the pinned Modal CLI (`modal==1.3.1`) for the launcher and PyYAML for the renderer. Halo itself is the pinned container runtime, not the local Modal client environment.

## Authentication and admission

Supported CLI login is `modal token new --profile halo-credit-only`. For the ongoing project-local flow, set:

```bash
export MODAL_CONFIG_PATH="$PWD/runs/modal-auth/modal.toml"
export MODAL_PROFILE=halo-credit-only
runs/halo-modal-cli-env/bin/modal token info
```

Do not print or commit that TOML. Keep `runs/` ignored. Login completion is not launch permission.

The admission JSON is intentionally **not generated with fabricated billing values**. It requires these exact fields:

- Booleans, all explicitly true after actual review: `operator_approved`, `modal_identity_verified`, `b200_covered`, `saved_net_limit_verified`, `provider_gross_cap_verified`.
- Numeric USD values: `saved_net_spend_limit_usd` must be zero; `all_in_attempt_upper_bound_usd`, `provider_gross_cap_remaining_usd`, `eligible_grant_remaining_usd` must satisfy positive attempt bound <= gross cap remaining <= eligible grant. Attempt bound must cover at least the conservative compute estimate and all excluded charges.
- `checked_at_utc`: timezone-qualified ISO timestamp within the last hour; `grant_expires_at_utc`: after the timeout plus startup margin.
- `evidence_paths`: nonempty list of actual locally readable redacted evidence files. Mere file existence does not establish their truth. Supervisor verifies account/workspace identity, scope and every field before admitting.

Only after those conditions and explicit operator approval are verified:

```bash
runs/halo-modal-cli-env/bin/python -B -m engineering.modal_ep2_admission --launch --admission runs/approved-admission.json --receipt runs/halo-setup-20261202/execution.json
```

No such admission file exists or was approved in this setup. The live path has **not** been exercised; image startup, GPU allocation and Halo execution remain unverified.

## Remaining acceptance work

Two finite optimizer updates; nonzero attention-LoRA change; packed expert/scales byte equality; stock three-pass configuration and sensitive FP32 router behavior; same-base fresh adapter reload and resume; fixed-input stock/adapted predictions. The current launcher invokes shipped SFT but does not instrument all these acceptance criteria. Add the necessary integrity hooks before an acceptance run; a trainer-only feasibility attempt must be labelled accordingly. No useful reference-data pilot or paired score exists yet. The prior GGUF cache discrepancy remains a separate deployment risk and is not a setup prerequisite.

## Consolidated blockers and owners

| Item | Owner | Exact next action |
|---|---|---|
| Modal identity | Operator + supervisor | Finish CLI token flow; supervisor checks token/profile identity without exposing tokens |
| Billing admission | Operator | Confirm eligible grant remaining balance, expiry, B200 coverage and saved $0 net Spend limit; supply redacted evidence |
| All-in bound | Supervisor + operator | Verify enforceable provider gross cap and current all-in charge bound including storage; reject unknowns |
| Current delegation routing | Host profile owner + supervisor | Make ai-research nonsecret delegation/fallback/provider settings and credential-presence status visible; stale board overrides cannot establish latest API settings |
| Integrity instrumentation | Training engineer/supervisor | Attach audited hooks to shipped trainer to capture before/after packed/scales/adapters and fresh reload/resume evidence |
| Private milestone publication | Supervisor | Review explicit source allowlist, verify private work ref, test outgoing checkout, fast-forward and read back remote SHA |

No further bibliography or GGUF diagnosis is required to resolve the immediate setup milestone.
