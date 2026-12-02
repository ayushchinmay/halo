#!/usr/bin/env bash
# Inside admitted Halo 1.3.0 B200:2 allocation: base-versus-adapted predictions on fixed inputs.
set -euo pipefail
attempt="${HALO_ATTEMPT:-1}"
stage=/mnt/halo/smoke-ep2-a2
audit="$stage/compare-$attempt"
checkpoint="$stage/continuous/checkpoint-2"
cd /workspace
printf 'Halo EP2 base-vs-adapted comparison: stage=%s attempt=%s\n' "$stage" "$attempt"
test -f "$stage/smoke.yaml" && test -f "$stage/serialization-only.jsonl"
test -f "$stage/compare_halo.py" && test -f "$stage/audit_halo_sft.py"
test -d "$checkpoint" && test -f "$checkpoint/adapter_model.safetensors"
test ! -e "$audit"
test -n "${HALO_EXPECT_ADAPTER_SHA:-}" || { echo "missing HALO_EXPECT_ADAPTER_SHA"; exit 2; }
printf '%s  %s\n' \
 '3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd' "$stage/smoke.yaml" \
 '9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec' "$stage/serialization-only.jsonl" | sha256sum -c -
mkdir -m 700 "$audit"
command -v nvidia-smi >/dev/null && command -v torchrun >/dev/null
nvidia-smi --query-gpu=index,name,memory.free --format=csv
# The comparison restores checkpoint-2 and stops before any optimizer step; it must never train.
# The launcher derives this from --gpu-seconds; a hard-coded value here would outlive the function timeout.
: "${HALO_TORCHRUN_TIMEOUT:?launcher must set HALO_TORCHRUN_TIMEOUT}"
timeout --kill-after=10s "${HALO_TORCHRUN_TIMEOUT}s" torchrun --standalone --nproc_per_node=2 "$stage/compare_halo.py" --compare \
  --audit-dir "$audit" --checkpoint "$checkpoint" \
  --expect-adapter-sha256 "$HALO_EXPECT_ADAPTER_SHA" -- \
  "$stage/smoke.yaml" --resume_from_checkpoint=true \
  > "$stage/compare-run-$attempt.log" 2>&1
python "$stage/compare_halo.py" --verify --audit-dir "$audit" > "$stage/compare-verification-$attempt.json"
printf 'Comparison completed without an optimizer step; verification written.\n'
