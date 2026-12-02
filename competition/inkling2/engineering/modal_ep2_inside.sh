#!/usr/bin/env bash
# Inside admitted Halo 1.3.0 B200:2 allocation. Billing gates are external and must pass first.
set -euo pipefail
stage=/mnt/halo/smoke-ep2-a2
audit="$stage/audit"
cd /workspace
printf 'Halo EP2 two-process integrity run: stage=%s\n' "$stage"
test -f "$stage/smoke.yaml" && test -f "$stage/serialization-only.jsonl" && test -f "$stage/audit_halo_sft.py"
test ! -e "$stage/continuous" && test ! -e "$audit"
printf '%s  %s\n' \
 '3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd' "$stage/smoke.yaml" \
 '9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec' "$stage/serialization-only.jsonl" | sha256sum -c -
mkdir -m 700 "$audit"
command -v nvidia-smi >/dev/null
command -v torchrun >/dev/null
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
# Both GPUs must share a direct NVLink fabric; stop before loading the model otherwise.
topology=$(nvidia-smi topo -m)
printf '%s\n' "$topology"
printf '%s\n' "$topology" | python -c 'import re,sys; s=sys.stdin.read(); m=re.search(r"^\s*GPU0\s+X\s+(NV\d+)\b", s, re.M); assert m, "GPU0-GPU1 NVLink topology missing"'
python - <<'PY'
import torch
assert torch.cuda.device_count() == 2, 'expected exactly two GPUs'
for i in range(2):
    p = torch.cuda.get_device_properties(i)
    free, total = torch.cuda.mem_get_info(i)
    print('gpu', i, p.name, 'capability', (p.major, p.minor), 'free_bytes', free, 'total_bytes', total)
    assert p.major == 10 and free >= 80 * 1024**3, 'requires Blackwell and at least 80 GiB free per rank'
assert torch.cuda.can_device_access_peer(0, 1) and torch.cuda.can_device_access_peer(1, 0), 'CUDA peer access unavailable'
import halo
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import tomllib
project = tomllib.loads(Path('pyproject.toml').read_text())['project']
assert project['name'] == 'halo' and project['version'] == '1.3.0', 'Halo source must be 1.3.0'
packages = {}
for name in ('torch', 'transformers', 'trl', 'peft', 'tokenizers', 'huggingface-hub'):
    packages[name] = metadata.version(name)
runtime = {'scope': 'runtime preflight only; not training integrity acceptance',
           'halo_source_version': project['version'], 'halo_import': str(Path(halo.__file__).resolve()),
           'packages': packages, 'cuda': torch.version.cuda,
           'sft_source_sha256': hashlib.sha256(Path('scripts/training/sft.py').read_bytes()).hexdigest()}
with Path('/mnt/halo/smoke-ep2-a2/runtime.json').open('x') as handle:
    json.dump(runtime, handle, indent=2)
print(json.dumps(runtime))
PY
# First process stops immediately after checkpoint-1 is fully written and audited.
set -o noclobber
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=2 \
  "$stage/audit_halo_sft.py" --phase first --audit-dir "$audit" -- "$stage/smoke.yaml" \
  > "$stage/first-training.log" 2>&1
python "$stage/audit_halo_sft.py" --verify-phase first --audit-dir "$audit" > "$stage/first-verification.json"
# A fresh torchrun process reconstructs the same base, restores checkpoint-1, optimizer, scheduler and RNG,
# skips consumed input, performs exactly optimizer step 2 and saves checkpoint-2.
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=2 \
  "$stage/audit_halo_sft.py" --phase resume --audit-dir "$audit" -- \
  "$stage/smoke.yaml" --resume_from_checkpoint=true \
  > "$stage/resume-training.log" 2>&1
python "$stage/audit_halo_sft.py" --verify-phase resume --audit-dir "$audit" > "$stage/resume-verification.json"
printf 'Both bounded phases returned zero and passed per-rank integrity observers. This is still a serialization-only training feasibility test, not a capability evaluation.\n'
