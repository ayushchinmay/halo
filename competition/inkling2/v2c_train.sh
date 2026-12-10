#!/bin/bash
# v2c train: Stock -> data-a1 SFT -> RNE merge -> (data-v2 + 150 new) SFT -> RNE merge -> verify.
# Clean Stage-2 recipe identical to v2b-final-train except data-v2c (660 rows).
# Runs on HF rtx-pro-6000 with the halo:blackwell-1.3.0 image. v7-stage1 mounted at /work.
set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
mkdir -p /tmp/v2c
T0=$(date +%s)
log() { printf '[v2c %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

render() { # template out model data outdir
  python3 - "$1" "$2" "$3" "$4" "$5" <<'PY'
import sys
from pathlib import Path
tpl, out, model, data, outdir = sys.argv[1:]
text = Path(tpl).read_text().replace("__MODEL__", model).replace("__DATA__", data).replace("__OUT__", outdir)
Path(out).write_text(text)
print("RENDERED", out, flush=True)
PY
}
latest_adapter() { find "$1" -name adapter_model.safetensors -printf '%T@ %h\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-; }
UP() { python3 - "$1" <<'PY'
import os, sys
from huggingface_hub import HfApi
p = sys.argv[1]
if os.path.exists(p) and os.path.getsize(p):
    HfApi(token=os.environ["HF_TOKEN"].strip()).upload_file(
        path_or_fileobj=p, path_in_repo="outputs/v2c-train/" + os.path.basename(p),
        repo_id="ayushchinmay/v7-stage1", repo_type="model",
        commit_message="v2c-train " + os.path.basename(p))
    print("UPLOADED", p, flush=True)
else:
    print("SKIP_UPLOAD", p, flush=True)
PY
}

log "downloading Stock for verification"
python3 - <<'PY' > /tmp/v2c/dl.log 2>&1
from huggingface_hub import snapshot_download
import os
p = snapshot_download(repo_id="thinkingmachines/Inkling-2-Mini",
                      revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
                      local_dir="/tmp/stock")
print("STOCK_READY", p, flush=True)
PY
tail -2 /tmp/v2c/dl.log

log "stage 1 SFT: data-a1 (66 rows, 3 epochs, 27 steps)"
S1=/tmp/v2c/stage1-adapter
rm -rf "$S1" /tmp/v2c/stage1-merged
render /work/v2c-train/sft_stage1.yaml /tmp/v2c/stage1.yaml \
  "thinkingmachines/Inkling-2-Mini" /work/v2c-train/data-a1/train.jsonl "$S1"
S=$(date +%s)
set +e
halo launch sft /tmp/v2c/stage1.yaml -- --attn_implementation=sdpa --report_to=none > /tmp/v2c/stage1.log 2>&1
EXIT=$?
set -e
E=$(date +%s)
log "stage1 exit=$EXIT seconds=$((E-S))"
tail -20 /tmp/v2c/stage1.log
UP /tmp/v2c/stage1.log
[[ $EXIT -eq 0 ]] || { echo "STAGE1_FAILED"; exit 1; }
S1_ADAPTER=$(latest_adapter "$S1")
[[ -n "$S1_ADAPTER" ]] || { echo "STAGE1_ADAPTER_MISSING"; exit 1; }

log "stage 1 merge (official streaming RNE)"
halo run merge_peft_adapters --adapter_dir "$S1_ADAPTER" --output_dir /tmp/v2c/stage1-merged --streaming \
  > /tmp/v2c/stage1-merge.log 2>&1
tail -6 /tmp/v2c/stage1-merge.log
UP /tmp/v2c/stage1-merge.log
[[ -f /tmp/v2c/stage1-merged/config.json ]] || { echo "STAGE1_MERGE_FAILED"; exit 1; }

log "stage 2 SFT: stage1-merged + data-v2c (660 rows, 1 epoch, 83 steps)"
S2=/tmp/v2c/stage2-adapter
rm -rf "$S2" /tmp/v2c/v2c-merged
render /work/v2c-train/sft_stage2.yaml /tmp/v2c/stage2.yaml \
  /tmp/v2c/stage1-merged /work/v2c-train/data-v2c/train.jsonl "$S2"
S=$(date +%s)
set +e
halo launch sft /tmp/v2c/stage2.yaml -- --attn_implementation=sdpa --report_to=none > /tmp/v2c/stage2.log 2>&1
EXIT=$?
set -e
E=$(date +%s)
log "stage2 exit=$EXIT seconds=$((E-S))"
tail -20 /tmp/v2c/stage2.log
UP /tmp/v2c/stage2.log
[[ $EXIT -eq 0 ]] || { echo "STAGE2_FAILED"; exit 1; }
S2_ADAPTER=$(latest_adapter "$S2")
[[ -n "$S2_ADAPTER" ]] || { echo "STAGE2_ADAPTER_MISSING"; exit 1; }

log "stage 2 merge (official streaming RNE)"
halo run merge_peft_adapters --adapter_dir "$S2_ADAPTER" --output_dir /tmp/v2c/v2c-merged --streaming \
  > /tmp/v2c/stage2-merge.log 2>&1
tail -6 /tmp/v2c/stage2-merge.log
UP /tmp/v2c/stage2-merge.log
[[ -f /tmp/v2c/v2c-merged/config.json ]] || { echo "STAGE2_MERGE_FAILED"; exit 1; }

log "merge integrity vs Stock"
python3 /work/v2c-train/verify_repro_merge_v2c.py --stock /tmp/stock --merged /tmp/v2c/v2c-merged \
  --out /tmp/v2c/merge_integrity.json > /tmp/v2c/verify.log 2>&1
cat /tmp/v2c/verify.log
UP /tmp/v2c/verify.log
UP /tmp/v2c/merge_integrity.json
[[ -f /tmp/v2c/merge_integrity.json ]] || { echo "INTEGRITY_FAILED"; exit 1; }

python3 - <<'PY'
import json
from pathlib import Path
root = Path('/tmp/v2c')
def state(p):
    files = sorted(Path(p).rglob('trainer_state.json'))
    if not files:
        return {}
    d = json.loads(files[-1].read_text())
    hist = d.get('log_history', [])
    losses = [h for h in hist if isinstance(h.get('loss'), (int, float))]
    return {'global_step': d.get('global_step'), 'epoch': d.get('epoch'),
            'final_loss': losses[-1]['loss'] if losses else None,
            'mean_loss': round(sum(h['loss'] for h in losses) / len(losses), 6) if losses else None,
            'log_points': len(losses)}
receipt = {
    'model': 'v2c',
    'stock': 'thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9',
    'stage1': {'data': 'v2c-train/data-a1/train.jsonl (66 rows, byte-identical to data-a1)',
               **state(root / 'stage1-adapter')},
    'stage2': {'data': 'v2c-train/data-v2c/train.jsonl (660 rows = 510 data-v2 + 150 new)',
               **state(root / 'stage2-adapter')},
    'merged': '/tmp/v2c/v2c-merged',
    'integrity': json.loads((root / 'merge_integrity.json').read_text()),
}
(root / 'repro_receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
print('V2C_RECEIPT ' + json.dumps(receipt), flush=True)
PY
UP /tmp/v2c/repro_receipt.json

log "upload merged model -> ayushchinmay/inkling2-v2c-merged (private)"
python3 - <<'PY'
import os
from huggingface_hub import HfApi, create_repo
api = HfApi(token=os.environ['HF_TOKEN'].strip())
try:
    create_repo('ayushchinmay/inkling2-v2c-merged', repo_type='model', private=True, exist_ok=True)
except Exception as exc:
    print('create_repo note:', exc, flush=True)
api.upload_folder(folder_path='/tmp/v2c/v2c-merged', repo_id='ayushchinmay/inkling2-v2c-merged',
                  repo_type='model', commit_message='v2c merged model (clean stage1+stage2 recipe)')
print('UPLOADED_MODEL ayushchinmay/inkling2-v2c-merged', flush=True)
PY
UP /tmp/v2c/repro_receipt.json

log "done in $(( $(date +%s) - T0 ))s"
echo "V2C_TRAIN_DONE $(( $(date +%s) - T0 ))s"
