#!/bin/bash
# ONE single-model rtx-pro-6000 job: v2b-repro on the four suites that were "not run"
# for it — MBPP+ /378, Basic Security v1.2 /100 (scored /95), CRUXEval-O /800, CRUXEval-I /800.
# External hard cap 40 min; internal generation wall 33 min, leaving ~4 min for uploads.
# Flags are the canonical ones: T=0, seed 37, max_tokens 1024 (secure-coding 1536, per its
# own harness), 48 concurrent requests, one greedy generation per task.
set -uo pipefail
T0=$(date +%s)
TOTAL_WALL=1980
SUB=outputs/v2b-repro-expanded
HARNESS=/data/v2b-repro-expanded
CRUX=/data/expanded-coding-v2
mkdir -p /tmp/out
export HF_HOME=/tmp/hf
export HF_HUB_DISABLE_XET=1
export PYTHONUNBUFFERED=1
export VLLM_ENFORCE_STRICT_TOOL_CALLING=0

ELAPSED() { echo $(( $(date +%s) - T0 )); }
LOG() { echo "[$(date -u +%H:%M:%S)] t=$(ELAPSED)s $*"; }

UP() {  # $1 local path, $2 remote name under SUB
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

serve() {  # $1 model dir, $2 served name
  LOG "serve $2 from $1"
  vllm serve "$1" --port 8000 --served-model-name "$2" --max-model-len 16384 \
    --tensor-parallel-size 1 --enable-prefix-caching --reasoning-parser inkling \
    --gpu-memory-utilization 0.85 --max-num-seqs 96 --trust-remote-code --disable-log-requests \
    > "/tmp/vllm_$2.log" 2>&1 &
  VLLM_PID=$!
  python3 - "$2" "$VLLM_PID" <<'PY'
import json, os, subprocess, sys, time, urllib.request
name, pid = sys.argv[1], int(sys.argv[2])
for i in range(150):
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
  if [ $? -ne 0 ]; then tail -40 "/tmp/vllm_$2.log"; kill_server; return 1; fi
  return 0
}

trap 'UP /tmp/out/receipt.json receipt.json; UP /tmp/out/skips.txt skips.txt' EXIT

echo "df:"; df -h /tmp | tail -1
free -g | head -2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# ---- model: download to local disk first (serving from the FUSE mount hangs) ----
MODEL_DIR=/tmp/models/repro
if timeout 700 python3 - <<'PY' >> /tmp/dl.log 2>&1
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
snapshot_download(repo_id="ayushchinmay/inkling2-v2b-repro", local_dir="/tmp/models/repro",
                  token=os.environ["HF_TOKEN"].strip())
print("DOWNLOAD_OK %.0fs" % (time.time() - t0), flush=True)
PY
then LOG "downloaded: $(du -sh "$MODEL_DIR" 2>/dev/null)"; else LOG "download FAILED"; tail -5 /tmp/dl.log; exit 3; fi
UP /tmp/dl.log dl.log

NAME=inkling2-v2b-repro
if ! serve "$MODEL_DIR" "$NAME"; then UP "/tmp/vllm_$NAME.log" vllm_fail.log; echo "SERVE_FAIL" > /tmp/out/skips.txt; exit 4; fi
UP "/tmp/vllm_$NAME.log" vllm_serve.log

# ---- 1. MBPP+ /378 (generation only; graded locally on py3.13) ----
LOG "MBPP+ /378"
timeout 480 python3 "$HARNESS/gen_mbpp_raw.py" --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --problems "$HARNESS/mbpp_plus_378.pkl" --out /tmp/out/mbpp --workers 48 --max-tokens 1024 --seed 37 \
  --budget-secs 420 > /tmp/out/mbpp_gen.log 2>&1 || echo "mbpp exit=$?"
tail -2 /tmp/out/mbpp_gen.log || true
UP /tmp/out/mbpp/mbpp_raw.jsonl mbpp/mbpp_raw.jsonl
UP /tmp/out/mbpp/mbpp_gen_summary.json mbpp/mbpp_gen_summary.json
UP /tmp/out/mbpp_gen.log mbpp/gen.log

# ---- 2. Basic Security v1.2 /100 (scored /95) ----
LOG "Basic Security v1.2"
timeout 420 python3 "$HARNESS/eval_basic_security.py" --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --suite both --out /tmp/out/sec --workers 48 --seed 37 > /tmp/out/sec.log 2>&1 || echo "sec exit=$?"
tail -2 /tmp/out/sec.log || true
for f in injection_raw.jsonl injection_summary.json secure_coding_raw.jsonl secure_coding_summary.json; do
  [ -e "/tmp/out/sec/$f" ] && UP "/tmp/out/sec/$f" "security/$f"
done
UP /tmp/out/sec.log security/gen.log

# ---- 3-4. CRUXEval-O /800 then CRUXEval-I /800, budget split from what is left ----
REMAIN=$((TOTAL_WALL - $(ELAPSED) - 60))
B_O=$((REMAIN / 2))
B_I=$((REMAIN - B_O))
LOG "cruxeval budgets: O=${B_O}s I=${B_I}s (remaining=${REMAIN}s)"
if [ "$B_O" -gt 180 ]; then
  timeout $((B_O + 60)) python3 "$CRUX/gen_suites.py" --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
    --bundle "$CRUX/bundle" --out /tmp/out/crux --suites cruxeval_o --workers 48 --max-tokens 1024 \
    --seed 37 --budget-secs "$B_O" > /tmp/out/crux_o.log 2>&1 || echo "crux_o exit=$?"
  UP /tmp/out/crux/cruxeval_o_raw.jsonl crux/cruxeval_o_raw.jsonl
  UP /tmp/out/crux/cruxeval_o_done.json crux/cruxeval_o_done.json
  UP /tmp/out/crux_o.log crux/o.log
else
  echo "SKIP_cruxeval_o remaining=${B_O}s" >> /tmp/out/skips.txt
fi
if [ "$B_I" -gt 180 ]; then
  timeout $((B_I + 60)) python3 "$CRUX/gen_suites.py" --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
    --bundle "$CRUX/bundle" --out /tmp/out/crux --suites cruxeval_i --workers 48 --max-tokens 1024 \
    --seed 37 --budget-secs "$B_I" > /tmp/out/crux_i.log 2>&1 || echo "crux_i exit=$?"
  UP /tmp/out/crux/cruxeval_i_raw.jsonl crux/cruxeval_i_raw.jsonl
  UP /tmp/out/crux/cruxeval_i_done.json crux/cruxeval_i_done.json
  UP /tmp/out/crux/gen_summary.json crux/gen_summary.json
  UP /tmp/out/crux_i.log crux/i.log
else
  echo "SKIP_cruxeval_i remaining=${B_I}s" >> /tmp/out/skips.txt
fi

kill_server
UP "/tmp/vllm_$NAME.log" vllm_serve_after.log

python3 - "$T0" <<'PY'
import json, os, sys, time
t0 = int(sys.argv[1]); elapsed = int(time.time()) - t0
def load(p):
    try: return json.load(open(p))
    except Exception: return None
rec = {
  "job": "v2b-repro-expanded", "flavor": "rtx-pro-6000", "image": "vllm/vllm-openai:inkling-2-mini",
  "model": "ayushchinmay/inkling2-v2b-repro",
  "suites": ["MBPP+ /378 (generation only; local py3.13 evalplus regrade)",
             "BasicSecurity v1.2 /100 (scored /95, 5 csv_formula_lure excluded)",
             "CRUXEval-O /800", "CRUXEval-I /800"],
  "protocol": {"temperature": 0.0, "seed": 37, "max_tokens": 1024, "secure_coding_max_tokens": 1536,
               "workers": 48, "prefix_caching": True, "max_num_seqs": 96},
  "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
  "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  "elapsed_secs": elapsed, "rate_usd_per_hour": 2.75,
  "cost_usd_est": round(elapsed / 3600.0 * 2.75, 4),
  "arms": {"mbpp": load("/tmp/out/mbpp/mbpp_gen_summary.json"),
           "injection": load("/tmp/out/sec/injection_summary.json"),
           "secure_coding": load("/tmp/out/sec/secure_coding_summary.json"),
           "cruxeval_o": load("/tmp/out/crux/cruxeval_o_done.json"),
           "cruxeval_i": load("/tmp/out/crux/cruxeval_i_done.json")},
  "skips": open("/tmp/out/skips.txt").read().strip() if os.path.exists("/tmp/out/skips.txt") else "",
}
open("/tmp/out/receipt.json", "w").write(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec, indent=1))
PY
UP /tmp/out/receipt.json receipt.json
LOG "V2B_REPRO_EXPANDED_DONE elapsed=$(ELAPSED)s"
