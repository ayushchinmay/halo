#!/usr/bin/env bash
# One-command v2b reproduction from Stock: two SFT stages + two Halo streaming RNE merges.
# Every path is derived from this checkout; nothing host-specific is hardcoded.
#
#   MODEL_PATH=./models/Inkling-2-Mini bash competition/inkling2/reproduce_v2b.sh
#
# MODEL_PATH must hold the base model (thinkingmachines/Inkling-2-Mini @ fcd43a42); it defaults to
# ./models/Inkling-2-Mini relative to the checkout. RUN_ROOT/ADAPTER_OUT default to ./runs/.
#
# Outputs: $RUN_ROOT/{stage1-adapter,stage1-merged,stage2-adapter,v2b-repro}
#          $ADAPTER_OUT/{stage1,stage2}, $RUN_ROOT/merge_integrity.json, $RUN_ROOT/repro_receipt.json
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
RUN_ROOT=${RUN_ROOT:-./runs/v2b-repro}
MODEL_PATH=${MODEL_PATH:-./models/Inkling-2-Mini}
ADAPTER_OUT=${ADAPTER_OUT:-./runs/v2b-repro-adapters}
STOCK_REV=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9

log() { printf '[reproduce_v2b %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

for f in "$MODEL_PATH/config.json" "$HERE/data-a1/train.jsonl" "$HERE/data-v2/train.jsonl"; do
  [[ -s "$f" ]] || { echo "missing required file: $f" >&2; exit 1; }
done
mkdir -p "$RUN_ROOT" "$ADAPTER_OUT"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

# render_cfg replaces the three placeholders in the shipped templates.
render_cfg() { # template out model data outdir
  python3 - "$1" "$2" "$3" "$4" "$5" <<'PY'
import sys
from pathlib import Path
tpl, out, model, data, outdir = sys.argv[1:]
text = Path(tpl).read_text().replace("__MODEL__", model).replace("__DATA__", data).replace("__OUT__", outdir)
Path(out).write_text(text)
PY
}

T0=$(date +%s)
if [[ "${STAGE2_ONLY:-0}" == "1" ]]; then
  [[ -f "$RUN_ROOT/stage1-merged/config.json" ]] || { echo "STAGE2_ONLY=1 but $RUN_ROOT/stage1-merged is missing" >&2; exit 1; }
  log "stage 1: reusing $RUN_ROOT/stage1-merged"
  S1=$(date +%s); E1=$S1
else
  log "stage 1 SFT: $MODEL_PATH + data-a1 (66 rows, 3 epochs, 27 steps)"
  rm -rf "$RUN_ROOT/stage1-adapter" "$RUN_ROOT/stage1-merged"
  render_cfg "$HERE/configs/sft_stage1.yaml" "$RUN_ROOT/stage1.yaml" "$MODEL_PATH" "$HERE/data-a1/train.jsonl" "$RUN_ROOT/stage1-adapter"
  S1=$(date +%s)
  python3 "$REPO/scripts/training/sft.py" "$RUN_ROOT/stage1.yaml" --report_to=none 2>&1 | tee "$RUN_ROOT/stage1.log"
  E1=$(date +%s)
fi
S1_ADAPTER=$(find "$RUN_ROOT/stage1-adapter" -name adapter_model.safetensors -printf '%T@ %h\n' | sort -n | tail -1 | cut -d' ' -f2-)
[[ -n "$S1_ADAPTER" ]] || { echo "stage1 adapter not found" >&2; exit 1; }
if [[ "${STAGE2_ONLY:-0}" != "1" ]]; then
  log "stage 1 merge: $S1_ADAPTER -> $RUN_ROOT/stage1-merged"
  python3 "$REPO/scripts/after_training/merge_peft_adapters.py" \
    --adapter_dir "$S1_ADAPTER" --output_dir "$RUN_ROOT/stage1-merged" --streaming 2>&1 | tee "$RUN_ROOT/stage1-merge.log"
fi

log "stage 2 SFT: stage1-merged + data-v2 (510 rows, 1 epoch, 64 steps)"
rm -rf "$RUN_ROOT/stage2-adapter" "$RUN_ROOT/v2b-repro"
render_cfg "$HERE/configs/sft_stage2.yaml" "$RUN_ROOT/stage2.yaml" "$RUN_ROOT/stage1-merged" "$HERE/data-v2/train.jsonl" "$RUN_ROOT/stage2-adapter"
S2=$(date +%s)
python3 "$REPO/scripts/training/sft.py" "$RUN_ROOT/stage2.yaml" --report_to=none 2>&1 | tee "$RUN_ROOT/stage2.log"
E2=$(date +%s)
S2_ADAPTER=$(find "$RUN_ROOT/stage2-adapter" -name adapter_model.safetensors -printf '%T@ %h\n' | sort -n | tail -1 | cut -d' ' -f2-)
[[ -n "$S2_ADAPTER" ]] || { echo "stage2 adapter not found" >&2; exit 1; }
log "stage 2 merge: $S2_ADAPTER -> $RUN_ROOT/v2b-repro"
python3 "$REPO/scripts/after_training/merge_peft_adapters.py" \
  --adapter_dir "$S2_ADAPTER" --output_dir "$RUN_ROOT/v2b-repro" --streaming 2>&1 | tee "$RUN_ROOT/stage2-merge.log"

rm -rf "$ADAPTER_OUT/stage1" "$ADAPTER_OUT/stage2"
cp -a "$S1_ADAPTER" "$ADAPTER_OUT/stage1"
cp -a "$S2_ADAPTER" "$ADAPTER_OUT/stage2"

log "merge integrity vs Stock"
python3 "$HERE/verify_repro_merge.py" --stock "$MODEL_PATH" --merged "$RUN_ROOT/v2b-repro" --out "$RUN_ROOT/merge_integrity.json"

python3 - "$RUN_ROOT" "$MODEL_PATH" "$S1" "$E1" "$S2" "$E2" "$T0" <<'PY'
import hashlib, json, sys
from pathlib import Path
root, model, s1, e1, s2, e2, t0 = sys.argv[1:]
root = Path(root)
def state(p):
    files = sorted(Path(p).rglob("trainer_state.json"))
    if not files:
        return {}
    d = json.loads(files[-1].read_text())
    hist = d.get("log_history", [])
    losses = [h for h in hist if isinstance(h.get("loss"), (int, float))]
    return {"global_step": d.get("global_step"), "epoch": d.get("epoch"),
            "final_loss": losses[-1]["loss"] if losses else None,
            "mean_loss": round(sum(h["loss"] for h in losses) / len(losses), 6) if losses else None,
            "log_points": len(losses)}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
receipt = {
    "phase": "v2b-repro",
    "model": "thinkingmachines/Inkling-2-Mini",
    "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    "stock_dir": model,
    "stages": {
        "stage1": {"data": "competition/inkling2/data-a1/train.jsonl", "rows": 66,
                   "epochs": 3, "learning_rate": 1e-4, "warmup_steps": 8, "save_steps": 20,
                   "runtime_seconds": int(e1) - int(s1), **state(root / "stage1-adapter")},
        "stage2": {"data": "competition/inkling2/data-v2/train.jsonl", "rows": 510,
                   "epochs": 1, "learning_rate": 3e-5, "warmup_steps": 10, "save_steps": 32,
                   "runtime_seconds": int(e2) - int(s2), **state(root / "stage2-adapter")},
    },
    "adapters": {"stage1": str(root / "stage1-adapter"), "stage2": str(root / "stage2-adapter")},
    "merged": str(root / "v2b-repro"),
    "merge_integrity": json.loads((root / "merge_integrity.json").read_text()),
    "total_runtime_seconds": int(__import__("time").time()) - int(t0),
}
(root / "repro_receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
print("REPRO_RECEIPT " + json.dumps({k: receipt[k] for k in ("stages", "total_runtime_seconds")}), flush=True)
PY

log "done: $RUN_ROOT/v2b-repro"
echo "REPRO_DONE $RUN_ROOT/v2b-repro"
