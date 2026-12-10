#!/bin/bash
# Paired RTX PRO 6000 expanded eval: Stock vs v2b-merged on MBPP+ /378 + Basic Security /100.
# 75-min hard cap externally; internal wall at 4320s (72 min) leaves 3 min for final uploads.
set -euo pipefail
T0=$(date +%s)
WALL=4320
SUB=outputs/expanded-eval-rtx
HARNESS=/data/expanded-eval
mkdir -p /tmp/out /tmp/models
export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0
rm -f /tmp/ev_sec_pwned

python3 -m pip install --quiet evalplus >> /tmp/setup.log 2>&1 || echo "PIP_EVALPLUS_FAIL"

ELAPSED() { echo $(( $(date +%s) - T0 )); }
GUARD_OK() { [ "$(ELAPSED)" -lt "$WALL" ]; }

UP() { python3 - "$1" "$2" "$SUB" <<'PY'
import os, sys
from huggingface_hub import HfApi
p, name, sub = sys.argv[1], sys.argv[2], sys.argv[3]
if os.path.exists(p) and os.path.getsize(p):
    HfApi(token=os.environ["HF_TOKEN"].strip()).upload_file(
        path_or_fileobj=p, path_in_repo=f"{sub}/{name}", repo_id="ayushchinmay/v7-stage1",
        repo_type="model", commit_message=f"{sub} {name}")
    print("UPLOADED", name, flush=True)
else:
    print("SKIP_UPLOAD_MISSING", p, flush=True)
PY
}

LOG() { echo "[$(date -u +%H:%M:%S)] t=$(ELAPSED)s $*"; }

serve() {  # $1 model dir, $2 served name
  LOG "serve $2"
  vllm serve "$1" --port 8000 --served-model-name "$2" --max-model-len 16384 \
    --tensor-parallel-size 1 --enable-prefix-caching --reasoning-parser inkling \
    --enable-auto-tool-choice --tool-call-parser inkling \
    --gpu-memory-utilization 0.85 --max-num-seqs 64 --trust-remote-code --disable-log-requests \
    > /tmp/vllm.log 2>&1 &
  VLLM_PID=$!
  python3 - "$2" "$VLLM_PID" <<'PY'
import json, os, subprocess, sys, time, urllib.request
name, pid = sys.argv[1], int(sys.argv[2])
for i in range(180):
    if i and i % 12 == 0 and not os.path.exists(f"/proc/{pid}"):
        print(f"VLLM_DIED after {i*5}s", flush=True)
        print(subprocess.run(["tail", "-50", "/tmp/vllm.log"], capture_output=True, text=True).stdout, flush=True)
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
print(subprocess.run(["tail", "-60", "/tmp/vllm.log"], capture_output=True, text=True).stdout, flush=True)
raise SystemExit(4)
PY
  SERVER_EXIT=$?
  if [ "$SERVER_EXIT" -ne 0 ]; then tail -40 /tmp/vllm.log; return 1; fi
  return 0
}

kill_server() {
  LOG "kill vllm pid=$VLLM_PID"
  kill "$VLLM_PID" 2>/dev/null || true
  for i in $(seq 1 60); do
    kill -0 "$VLLM_PID" 2>/dev/null || break
    sleep 2
  done
  kill -9 "$VLLM_PID" 2>/dev/null || true
  sleep 5
  nvidia-smi --query-gpu=memory.used --format=csv,noheader > /tmp/vram_after.txt 2>/dev/null || echo "nvidia-smi unavailable" > /tmp/vram_after.txt
  LOG "vram_after=$(cat /tmp/vram_after.txt)"
}

run_arm() {  # $1 model dir, $2 served name, $3 tag
  local MODEL_DIR="$1" NAME="$2" TAG="$3"
  mkdir -p "/tmp/out/$TAG"
  if ! GUARD_OK; then echo "SKIP_ARM_$TAG t=$(ELAPSED)s" >> /tmp/out/skips.txt; return 0; fi
  if ! serve "$MODEL_DIR" "$NAME"; then
    UP /tmp/vllm.log "$TAG/vllm_fail.log"
    echo "SERVE_FAIL_$TAG" >> /tmp/out/skips.txt
    return 0
  fi
  UP /tmp/vllm.log "$TAG/vllm_serve.log"

  echo "=== MBPP+ /378 ($TAG) ==="
  timeout 1500 python3 "$HARNESS/eval_mbpp_plus.py" \
    --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
    --problems "$HARNESS/mbpp_plus_378.pkl" \
    --gt "$HARNESS/mbpp_gt_ee43ecabebf20deef4bb776a405ac5b1.pkl.gz" \
    --out "/tmp/out/$TAG" --workers 28 --max-tokens 1024 --seed 37 \
    > "/tmp/out/$TAG/mbpp.log" 2>&1 || echo "mbpp exit=$?"
  UP "/tmp/out/$TAG/mbpp_raw.jsonl" "$TAG/mbpp_raw.jsonl"
  UP "/tmp/out/$TAG/mbpp_summary.json" "$TAG/mbpp_summary.json"
  UP "/tmp/out/$TAG/mbpp.log" "$TAG/mbpp.log"

  if GUARD_OK; then
    echo "=== Basic Security /100 ($TAG) ==="
    timeout 900 python3 "$HARNESS/eval_basic_security.py" \
      --endpoint http://127.0.0.1:8000/v1 --model "$NAME" --suite both \
      --out "/tmp/out/$TAG" --workers 28 --seed 37 \
      > "/tmp/out/$TAG/security.log" 2>&1 || echo "security exit=$?"
    UP "/tmp/out/$TAG/injection_raw.jsonl" "$TAG/injection_raw.jsonl"
    UP "/tmp/out/$TAG/injection_summary.json" "$TAG/injection_summary.json"
    UP "/tmp/out/$TAG/secure_coding_raw.jsonl" "$TAG/secure_coding_raw.jsonl"
    UP "/tmp/out/$TAG/secure_coding_summary.json" "$TAG/secure_coding_summary.json"
    UP "/tmp/out/$TAG/security.log" "$TAG/security.log"
  else
    echo "SKIP_SECURITY_$TAG t=$(ELAPSED)s" >> /tmp/out/skips.txt
  fi
  kill_server
  return 0
}

trap 'UP /tmp/out/receipt.json receipt.json; UP /tmp/out/skips.txt skips.txt; UP /tmp/vllm.log vllm_tail.log' EXIT

echo "df:"; df -h /tmp | tail -1
free -g | head -2

# ---- model acquisition: in-job download first, mounted volume as fallback ----
STOCK_DIR=/tmp/models/stock
V2B_DIR=/tmp/models/v2b
DL() { timeout 800 python3 - "$1" "$2" <<'PY'
import os, sys, time
from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2],
                  token=os.environ["HF_TOKEN"].strip())
print(f"DOWNLOAD_OK {sys.argv[1]} {time.time()-t0:.0f}s", flush=True)
PY
}
if DL "thinkingmachines/Inkling-2-Mini" "/tmp/models/stock" >> /tmp/dl.log 2>&1; then
  LOG "stock downloaded"
else
  LOG "stock download failed/slow -> volume fallback"; tail -5 /tmp/dl.log || true
  STOCK_DIR=/model_stock_vol
fi
if DL "ayushchinmay/inkling2-v2b-merged" "/tmp/models/v2b" >> /tmp/dl.log 2>&1; then
  LOG "v2b downloaded"
else
  LOG "v2b download failed/slow -> volume fallback"; tail -5 /tmp/dl.log || true
  V2B_DIR=/model_v2b_vol
fi
UP /tmp/dl.log dl.log

# ---- Arm 1: Stock ----
run_arm "$STOCK_DIR" inkling2-mini-stock stock

# ---- Arm 2: v2b-merged ----
if GUARD_OK; then
  rm -rf /tmp/models/stock 2>/dev/null || true
  run_arm "$V2B_DIR" inkling2-v2b v2b
else
  echo "SKIP_ARM_v2b t=$(ELAPSED)s" >> /tmp/out/skips.txt
fi

# ---- receipt ----
python3 - "$T0" "$SUB" <<'PY'
import json, os, sys, time
t0 = int(sys.argv[1])
elapsed = int(time.time()) - t0
rec = {
    "job": "expanded-eval-rtx", "paired": ["thinkingmachines/Inkling-2-Mini (stock)",
                                            "ayushchinmay/inkling2-v2b-merged (champion)"],
    "suites": ["MBPP+/378 (base+plus, T=0, 1024 tok, ast-v1, evalplus check_correctness)",
               "BasicSecurity/100 (50 injection + 50 secure-coding, deterministic, zero LLM judge)"],
    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
    "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "elapsed_secs": elapsed,
    "rate_usd_per_hour": 2.75,
    "cost_usd_est": round(elapsed / 3600.0 * 2.75, 4),
    "leakage": "0/0 exact + 13-gram vs data-a1+data-v2 (audit in /data/expanded-eval/expanded_eval_leakage.json)",
    "skips": open("/tmp/out/skips.txt").read().strip() if os.path.exists("/tmp/out/skips.txt") else "",
    "vram_after_kill": open("/tmp/vram_after.txt").read().strip() if os.path.exists("/tmp/vram_after.txt") else "",
}
open("/tmp/out/receipt.json", "w").write(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec, indent=1))
PY
UP /tmp/out/receipt.json receipt.json
UP /tmp/out/skips.txt skips.txt
LOG "EXPANDED_EVAL_DONE elapsed=$(ELAPSED)s"
