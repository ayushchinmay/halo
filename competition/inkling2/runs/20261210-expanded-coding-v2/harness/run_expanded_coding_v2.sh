#!/bin/bash
# ONE paired rtx-pro-6000 job: Stock vs v2b-merged on CRUXEval-O/800,
# CRUXEval-I/800 and BigCodeBench-Hard Instruct/148 (1,748 tasks per arm).
# External hard cap: 65 minutes. Internal generation wall: 3,600 s, leaving
# ~4 min for the final uploads and teardown. Grading happens later on CPU.
set -uo pipefail
T0=$(date +%s)
TOTAL_WALL=3300
SUB=outputs/expanded-coding-v2
HARNESS=/data/expanded-coding-v2
mkdir -p /tmp/out
export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0

ELAPSED() { echo $(( $(date +%s) - T0 )); }
LOG() { echo "[$(date -u +%H:%M:%S)] t=$(ELAPSED)s $*"; }

UP() {  # $1 local path, $2 remote path under SUB
  python3 - "$1" "$2" "$SUB" <<'PY'
import os, sys
from huggingface_hub import HfApi
p, name, sub = sys.argv[1], sys.argv[2], sys.argv[3]
if os.path.exists(p) and os.path.getsize(p):
    HfApi(token=os.environ["HF_TOKEN"].strip()).upload_file(
        path_or_fileobj=p, path_in_repo=f"{sub}/{name}",
        repo_id="ayushchinmay/v7-stage1", repo_type="model",
        commit_message=f"{sub} {name}")
    print("UPLOADED", name, flush=True)
else:
    print("SKIP_UPLOAD_MISSING", p, flush=True)
PY
}

serve() {  # $1 model dir, $2 served name
  LOG "serve $2 from $1"
  vllm serve "$1" --port 8000 --served-model-name "$2" --max-model-len 16384 \
    --tensor-parallel-size 1 --enable-prefix-caching --reasoning-parser inkling \
    --gpu-memory-utilization 0.85 --max-num-seqs 96 --trust-remote-code --disable-log-requests \
    > /tmp/vllm_$2.log 2>&1 &
  VLLM_PID=$!
  python3 - "$2" "$VLLM_PID" <<'PY'
import json, os, subprocess, sys, time, urllib.request
name, pid = sys.argv[1], int(sys.argv[2])
for i in range(120):
    if i and i % 6 == 0 and not os.path.exists(f"/proc/{pid}"):
        print(f"VLLM_DIED after {i*5}s", flush=True)
        print(subprocess.run(["tail", "-60", f"/tmp/vllm_{name}.log"], capture_output=True, text=True).stdout, flush=True)
        raise SystemExit(3)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5) as r:
            if name in [x["id"] for x in json.load(r)["data"]]:
                print(f"SERVER_READY after {i*5}s", flush=True)
                raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        pass
    time.sleep(5)
print("VLLM_TIMEOUT", flush=True)
print(subprocess.run(["tail", "-80", f"/tmp/vllm_{name}.log"], capture_output=True, text=True).stdout, flush=True)
raise SystemExit(4)
PY
  if [ $? -ne 0 ]; then tail -40 /tmp/vllm_$2.log; kill_server; return 1; fi
  return 0
}

kill_server() {
  LOG "kill vllm pid=$VLLM_PID"
  kill "$VLLM_PID" 2>/dev/null || true
  for i in $(seq 1 45); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
  kill -9 "$VLLM_PID" 2>/dev/null || true
  for i in $(seq 1 30); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [ "${USED:-99999}" -lt 1024 ] && break
    sleep 2
  done
  LOG "vram_after=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)"
}

run_arm() {  # $1 model dir, $2 served name, $3 tag, $4 budget secs
  local MODEL_DIR="$1" NAME="$2" TAG="$3" BUDGET="$4"
  LOG "arm $TAG budget=${BUDGET}s"
  if ! serve "$MODEL_DIR" "$NAME"; then
    UP /tmp/vllm_$NAME.log "$TAG/vllm_fail.log"
    return 1
  fi
  UP /tmp/vllm_$NAME.log "$TAG/vllm_serve.log"
  timeout $((BUDGET + 60)) python3 "$HARNESS/gen_suites.py" \
    --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
    --bundle "$HARNESS/bundle" --out "/tmp/out/$TAG" \
    --suites cruxeval_o,cruxeval_i,bcb_hard \
    --workers 48 --max-tokens 1024 --seed 37 --budget-secs "$BUDGET" \
    > "/tmp/out/${TAG}_gen.log" 2>&1
  LOG "gen exit=$? for $TAG"
  tail -5 "/tmp/out/${TAG}_gen.log" || true
  for f in /tmp/out/$TAG/*.jsonl /tmp/out/$TAG/*_done.json /tmp/out/$TAG/gen_summary.json; do
    [ -e "$f" ] && UP "$f" "$TAG/$(basename "$f")"
  done
  UP "/tmp/out/${TAG}_gen.log" "$TAG/gen.log"
  kill_server
  UP /tmp/vllm_$NAME.log "$TAG/vllm_serve_after.log" || true
  return 0
}

trap 'UP /tmp/out/gen_receipt.json receipt.json; UP /tmp/out/skips.txt skips.txt; UP /tmp/vllm_stock.log vllm_stock_tail.log' EXIT

echo "df:"; df -h /tmp | tail -1
free -g | head -2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
du -sh /model_stock_vol /model_v2b_vol 2>/dev/null || true

# Model checkpoints must be on local disk: vLLM's shard loader stalls at 0% on the
# HF FUSE mount (auto-prefetch disabled for FUSE), so download from the Hub first
# (measured 19.6 GB in 45 s) and keep the mount only as a last-resort fallback.
DL() {  # $1 repo_id, $2 dst
  timeout 700 python3 - "$1" "$2" <<'PY'
import os, sys, time
from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], token=os.environ["HF_TOKEN"].strip())
print("DOWNLOAD_OK %s %.0fs" % (sys.argv[1], time.time() - t0), flush=True)
PY
}
STOCK_DIR=/tmp/models/stock
V2B_DIR=/tmp/models/v2b
if DL thinkingmachines/Inkling-2-Mini "$STOCK_DIR" >> /tmp/dl.log 2>&1; then
  LOG "stock downloaded: $(du -sh "$STOCK_DIR" 2>/dev/null)"
else
  LOG "stock download failed -> mount fallback"; tail -3 /tmp/dl.log || true
  STOCK_DIR=/model_stock_vol
fi

# ---- Arm 1: Stock ----
STOCK_BUDGET=1400
if run_arm "$STOCK_DIR" inkling2-mini-stock stock "$STOCK_BUDGET"; then
  LOG "stock arm done"
else
  echo "ARM_FAIL_stock" >> /tmp/out/skips.txt
fi

# ---- Arm 2: v2b-merged ----
rm -rf /tmp/models/stock 2>/dev/null || true
if DL ayushchinmay/inkling2-v2b-merged "$V2B_DIR" >> /tmp/dl.log 2>&1; then
  LOG "v2b downloaded: $(du -sh "$V2B_DIR" 2>/dev/null)"
else
  LOG "v2b download failed -> mount fallback"; tail -3 /tmp/dl.log || true
  V2B_DIR=/model_v2b_vol
fi
REMAIN=$((TOTAL_WALL - $(ELAPSED) - 240))
LOG "remaining for v2b=${REMAIN}s"
if [ "$REMAIN" -gt 240 ]; then
  run_arm "$V2B_DIR" inkling2-v2b v2b "$REMAIN" || echo "ARM_FAIL_v2b" >> /tmp/out/skips.txt
else
  echo "SKIP_ARM_v2b remaining=${REMAIN}s" >> /tmp/out/skips.txt
fi

# ---- receipt ----
python3 - "$T0" <<'PY'
import json, os, sys, time
t0 = int(sys.argv[1]); elapsed = int(time.time()) - t0
def load(p):
    try: return json.load(open(p))
    except Exception: return None
rec = {
  "job": "expanded-coding-v2", "flavor": "rtx-pro-6000",
  "paired": ["thinkingmachines/Inkling-2-Mini (stock)", "ayushchinmay/inkling2-v2b-merged"],
  "suites": ["CRUXEval-O /800 (official direct output prompt)", "CRUXEval-I /800 (official direct input prompt)",
             "BigCodeBench-Hard Instruct /148 (bigcode/bigcodebench-hard v0.1.4, official instruction prefix)"],
  "protocol": {"temperature": 0.0, "max_tokens": 1024, "seed": 37, "workers": 48, "suffix_caching": True},
  "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
  "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  "elapsed_secs": elapsed, "rate_usd_per_hour": 2.75,
  "cost_usd_est": round(elapsed / 3600.0 * 2.75, 4),
  "leakage": "0 exact + 0 13-gram vs data-a1+data-v2 (1,748 tasks; see leak_audit.json)",
  "arms": {t: load(f"/tmp/out/{t}/gen_summary.json") for t in ("stock", "v2b")},
  "skips": open("/tmp/out/skips.txt").read().strip() if os.path.exists("/tmp/out/skips.txt") else "",
}
open("/tmp/out/gen_receipt.json", "w").write(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec, indent=1))
PY
UP /tmp/out/gen_receipt.json receipt.json
LOG "EXPANDED_CODING_V2_DONE elapsed=$(ELAPSED)s"
