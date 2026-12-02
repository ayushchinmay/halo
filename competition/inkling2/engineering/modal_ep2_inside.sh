#!/usr/bin/env bash
# Inside an admitted Halo 1.3.0 container; caller must enforce overall 900 s sandbox lifetime.
set -euo pipefail
stage=/mnt/halo/smoke-ep2-a2
cd /workspace
printf 'Halo EP2 preflight: stage=%s\n' "$stage"
test -f "$stage/smoke.yaml" && test -f "$stage/serialization-only.jsonl"
test ! -e "$stage/continuous"
printf '%s  %s\n' \
 '3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd' "$stage/smoke.yaml" \
 '9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec' "$stage/serialization-only.jsonl" | sha256sum -c -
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
# A successful trainer exit alone does not establish adapter change, frozen-bank parity or resume.
# Preserve output/log on the dedicated mounted volume; never launch or retry from this script.
set -o noclobber
log="$stage/training.log"
printf 'Starting bounded two-step Halo smoke; full integrity verification remains required.\n'
timeout --kill-after=10s 600s torchrun --standalone --nproc_per_node=2 scripts/training/sft.py "$stage/smoke.yaml" > "$log" 2>&1
printf 'Trainer exited zero; audit %s and checkpoint evidence before calling this smoke successful.\n' "$log"
