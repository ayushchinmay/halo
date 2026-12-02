#!/usr/bin/env bash
# Inside admitted Halo 1.3.0 B200:2 allocation. Billing gates are external and must pass first.
set -euo pipefail
attempt="${HALO_ATTEMPT:-1}"
stage=/mnt/halo/smoke-ep2-a2
audit="$stage/audit-$attempt"
cd /workspace
printf 'Halo EP2 two-process integrity run: stage=%s attempt=%s\n' "$stage" "$attempt"
test -f "$stage/smoke.yaml" && test -f "$stage/serialization-only.jsonl" && test -f "$stage/audit_halo_sft.py"
test ! -e "$stage/continuous" && test ! -e "$audit"
printf '%s  %s\n' \
 '3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd' "$stage/smoke.yaml" \
 '9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec' "$stage/serialization-only.jsonl" | sha256sum -c -
mkdir -m 700 "$audit"
command -v nvidia-smi >/dev/null
command -v torchrun >/dev/null
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
# `nvidia-smi topo -m` is unsupported on some driver/container combinations; record it, never gate on it.
set +e
topology=$(nvidia-smi topo -m 2>&1); topo_rc=$?
set -e
printf 'nvidia-smi topo exit=%s\n%s\n' "$topo_rc" "$topology"
export HALO_TOPOLOGY_RC="$topo_rc"
python - <<'PY'
import json, os, time
import torch

assert torch.cuda.device_count() == 2, 'expected exactly two GPUs'
for i in range(2):
    props = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info(i)
    print('gpu', i, props.name, 'capability', (props.major, props.minor), 'free_bytes', free, 'total_bytes', total)
    assert props.major == 10 and free >= 80 * 1024**3, 'requires Blackwell and at least 80 GiB free per rank'

peer = torch.cuda.can_device_access_peer(0, 1) and torch.cuda.can_device_access_peer(1, 0)
assert peer, 'CUDA peer access unavailable'

# Measure the interconnect instead of trusting a text table: a peer copy over NVLink is far faster
# than PCIe. Recorded as evidence; the ratio is not turned into a pass/fail threshold here.
n = 256 * 1024 * 1024 // 4  # 256 MiB of float32
src = torch.empty(n, dtype=torch.float32, device='cuda:0')
dst_local = torch.empty(n, dtype=torch.float32, device='cuda:0')
dst_peer = torch.empty(n, dtype=torch.float32, device='cuda:1')
for _ in range(2):
    dst_local.copy_(src); dst_peer.copy_(src)
torch.cuda.synchronize()

def timed(dst, iters=5):
    start = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters

local_s = timed(dst_local)
peer_s = timed(dst_peer)
gib = 256 / 1024
print('local_copy_GiB_s', round(gib / local_s, 1), 'peer_copy_GiB_s', round(gib / peer_s, 1))

import halo
import hashlib
import importlib.metadata as metadata
from pathlib import Path
import tomllib
project = tomllib.loads(Path('pyproject.toml').read_text())['project']
assert project['name'] == 'halo' and project['version'] == '1.3.0', 'Halo source must be 1.3.0'
packages = {name: metadata.version(name)
            for name in ('torch', 'transformers', 'trl', 'peft', 'tokenizers', 'huggingface-hub')}
record = {'scope': 'runtime preflight only; not training integrity acceptance',
          'halo_source_version': project['version'], 'halo_import': str(Path(halo.__file__).resolve()),
          'packages': packages, 'cuda': torch.version.cuda,
          'peer_access': peer, 'topology_query': os.environ.get('HALO_TOPOLOGY_RC', 'unknown'),
          'local_copy_GiB_s': round(gib / local_s, 2), 'peer_copy_GiB_s': round(gib / peer_s, 2),
          'sft_source_sha256': hashlib.sha256(Path('scripts/training/sft.py').read_bytes()).hexdigest()}
out = Path(os.environ['HALO_AUDIT_DIR']) / 'runtime.json'
out.parent.mkdir(parents=True, exist_ok=True)
with out.open('x') as handle:
    json.dump(record, handle, indent=2)
print(json.dumps(record))
PY
# First process stops immediately after checkpoint-1 is fully written and audited.
set -o noclobber
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=2 \
  "$stage/audit_halo_sft.py" --phase first --audit-dir "$audit" -- "$stage/smoke.yaml" \
  > "$stage/first-training-$attempt.log" 2>&1
python "$stage/audit_halo_sft.py" --verify-phase first --audit-dir "$audit" > "$stage/first-verification-$attempt.json"
# A fresh torchrun process reconstructs the same base, restores checkpoint-1, optimizer, scheduler and RNG,
# skips consumed input, performs exactly optimizer step 2 and saves checkpoint-2.
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=2 \
  "$stage/audit_halo_sft.py" --phase resume --audit-dir "$audit" -- \
  "$stage/smoke.yaml" --resume_from_checkpoint=true \
  > "$stage/resume-training-$attempt.log" 2>&1
python "$stage/audit_halo_sft.py" --verify-phase resume --audit-dir "$audit" > "$stage/resume-verification-$attempt.json"
printf 'Both bounded phases returned zero and passed per-rank integrity observers. This is still a serialization-only training feasibility test, not a capability evaluation.\n'
