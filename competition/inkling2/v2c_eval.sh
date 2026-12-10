#!/bin/bash
# v2c seven-suite eval on HF rtx-pro-6000, vllm image. Model at /model (read-only
# ayushchinmay/inkling2-v2c-merged), v7-stage1 at /data (read-only).
# Gate order: MBPP+, BasicSecurity, HumanEval+, Multi-IF, MultiChallenge, Coding x3, Panel x3.
# MBPP grading is known-broken on the image's Python 3.14 (evalplus setrlimit bug);
# raw JSONL is saved and re-graded locally. Security grading is plain Python (fine in-job).
set -uo pipefail
export NLTK_DATA=/tmp/nltk_data
export PYTHONPATH=/data:/data/inkling2:/data/phase2:/data/phase3:/data/v8-smpo:/data/eval_pkg:/data/expanded-eval
NAME=v2c
SUB=outputs/v2c-eval
BUDGET=${BUDGET:-5100}
T0=$(date +%s)
elapsed() { echo $(( $(date +%s) - T0 )); }
remain() { echo $(( BUDGET - $(elapsed) )); }
mkdir -p /tmp/out

python3 -m pip install --quiet --no-deps absl-py nltk immutabledict langdetect emoji syllapy pyyaml >> /tmp/v2c_eval_setup.log 2>&1
python3 -m nltk.downloader -d /tmp/nltk_data punkt punkt_tab stopwords averaged_perceptron_tagger averaged_perceptron_tagger_eng >> /tmp/v2c_eval_setup.log 2>&1

echo "=== SERVE ${NAME} from /model ==="
df -h /tmp | tail -1
free -g | head -2
du -sh /model 2>/dev/null
vllm serve /model --port 8000 --served-model-name "$NAME" --max-model-len 16384 \
  --tensor-parallel-size 1 --enable-prefix-caching --reasoning-parser inkling \
  --enable-auto-tool-choice --tool-call-parser inkling \
  --gpu-memory-utilization 0.85 --max-num-seqs 64 --trust-remote-code --disable-log-requests \
  > /tmp/vllm.log 2>&1 &
VLLM_PID=$!
python3 - "$NAME" "$VLLM_PID" <<'PY'
import json, os, subprocess, sys, time, urllib.request
name, pid = sys.argv[1], int(sys.argv[2])
for i in range(300):
    if i and i % 12 == 0 and not os.path.exists(f"/proc/{pid}"):
        print(f"VLLM_DIED after {i*5}s", flush=True)
        print(subprocess.run(["tail", "-50", "/tmp/vllm.log"], capture_output=True, text=True).stdout, flush=True)
        raise SystemExit(3)
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5) as r:
            if name in [x["id"] for x in json.load(r)["data"]]:
                print(f"SERVER_READY after {i*5}s", flush=True)
                break
    except Exception:
        pass
    time.sleep(5)
else:
    print("VLLM_TIMEOUT", flush=True)
    raise SystemExit(4)
PY
SERVER_EXIT=$?
if [ "$SERVER_EXIT" -ne 0 ]; then tail -40 /tmp/vllm.log; kill $VLLM_PID 2>/dev/null || true; exit 1; fi
echo "SERVER_UP elapsed=$(elapsed)s"

UP() { python3 - "$1" "$SUB" <<'PY'
import os, sys
from huggingface_hub import HfApi
p, sub = sys.argv[1], sys.argv[2]
if os.path.exists(p) and os.path.getsize(p):
    HfApi(token=os.environ["HF_TOKEN"].strip()).upload_file(
        path_or_fileobj=p, path_in_repo=f"{sub}/{os.path.basename(p)}",
        repo_id="ayushchinmay/v7-stage1", repo_type="model",
        commit_message=f"{sub} {os.path.basename(p)}")
    print("UPLOADED", os.path.basename(p), flush=True)
else:
    print("SKIP_UPLOAD", p, flush=True)
PY
}

echo "=== MBPP+ /378, T=0, 1024 tok, workers 28 ($(elapsed)s) ==="
timeout 1600 python3 /data/expanded-eval/eval_mbpp_plus.py --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --problems /data/expanded-eval/mbpp_plus_378.pkl \
  --gt /data/expanded-eval/mbpp_gt_ee43ecabebf20deef4bb776a405ac5b1.pkl.gz \
  --out /tmp/out/mbpp --workers 28 --max-tokens 1024 --seed 37 > /tmp/out/mbpp.log 2>&1 || echo "mbpp exit=$?"
UP /tmp/out/mbpp/mbpp_raw.jsonl
UP /tmp/out/mbpp/mbpp_summary.json
UP /tmp/out/mbpp.log

echo "=== BasicSecurity /100 ($(elapsed)s) ==="
timeout 1200 python3 /data/expanded-eval/eval_basic_security.py --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --suite injection --out /tmp/out/sec-inj --workers 16 --max-tokens 1024 --seed 37 \
  > /tmp/out/sec-inj.log 2>&1 || echo "sec-inj exit=$?"
UP /tmp/out/sec-inj/injection_raw.jsonl
UP /tmp/out/sec-inj/injection_summary.json
UP /tmp/out/sec-inj.log
timeout 1500 python3 /data/expanded-eval/eval_basic_security.py --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --suite secure_coding --out /tmp/out/sec-sc --workers 16 --max-tokens 1536 --seed 37 \
  > /tmp/out/sec-sc.log 2>&1 || echo "sec-sc exit=$?"
UP /tmp/out/sec-sc/secure_coding_raw.jsonl
UP /tmp/out/sec-sc/secure_coding_summary.json
UP /tmp/out/sec-sc.log

echo "=== HumanEval+ /164 seed 37, T=0, 1024 tok ($(elapsed)s) ==="
timeout 1500 python3 /data/v8-smpo/baseline_humaneval.py --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --dataset /data/hep.jsonl --heap /tmp/heap.jsonl --out /tmp/out/humaneval.json \
  --mode chat --max-tokens 1024 --seed 37 --workers 8 --timeout 240 > /tmp/out/he.log 2>&1 || echo "humaneval exit=$?"
UP /tmp/out/humaneval.json
UP /tmp/out/he.log

echo "=== Multi-IF /50 seed 37 ($(elapsed)s) ==="
timeout 1600 python3 /data/phase2/multi_if_parallel.py --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --limit 50 --temperature 1.0 --max-tokens 4096 --workers 8 --output /tmp/out/multi_if.json \
  > /tmp/out/multi_if.log 2>&1 || echo "multi_if exit=$?"
UP /tmp/out/multi_if.json
UP /tmp/out/multi_if.log

echo "=== MultiChallenge /266 seed 37 ($(elapsed)s) ==="
timeout 2000 python3 /data/phase3/mc_generate.py --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --requests /data/v8-smpo-prep/mc_requests.jsonl --output /tmp/out/mc_v2c.jsonl --workers 8 \
  > /tmp/out/mc_gen.log 2>&1 || echo "mc gen exit=$?"
python3 - <<'PY'
import json
from collections import Counter
rows=[json.loads(l) for l in open("/tmp/out/mc_v2c.jsonl")]
errors=[r for r in rows if r.get("error")]
summary={"rows":len(rows),"errors":len(errors),"finish_reasons":dict(Counter(r.get("finish_reason") for r in rows)),
         "complete":len(rows)==266 and not errors,"error_samples":[r.get("error") for r in errors[:5]]}
open("/tmp/out/mc_v2c_gen_summary.json","w").write(json.dumps(summary,indent=1))
print("MC_GEN "+json.dumps(summary),flush=True)
PY
UP /tmp/out/mc_v2c.jsonl
UP /tmp/out/mc_v2c_gen_summary.json
UP /tmp/out/mc_gen.log

cd /data/inkling2
echo "=== CODING /24, seeds 37 107 271 ($(elapsed)s) ==="
for SEED in 37 107 271; do
  if [ "$(remain)" -lt 900 ]; then echo "CODING_SEED_${SEED}_SKIPPED remaining=$(remain)s"; continue; fi
  mkdir -p /tmp/out/seed-$SEED
  echo "--- coding seed $SEED (elapsed $(elapsed)s, remaining $(remain)s) ---"
  timeout 1400 python3 -B -m coding_eval.runner --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
    --work /tmp/coding-$SEED --output /tmp/out/seed-$SEED/coding.json --episodes /tmp/out/seed-$SEED/coding-episodes.jsonl \
    --seed "$SEED" --deadline 120 --timeout 1300 > /tmp/out/seed-$SEED/coding.log 2>&1 || echo "coding seed $SEED exit=$?"
  cp /tmp/out/seed-$SEED/coding.json /tmp/out/coding_seed${SEED}.json 2>/dev/null || true
  UP /tmp/out/coding_seed${SEED}.json
  UP /tmp/out/seed-$SEED/coding.log
done

echo "=== PANEL /60, seeds 37 107 271 ($(elapsed)s) ==="
for SEED in 37 107 271; do
  if [ "$(remain)" -lt 700 ]; then echo "PANEL_SEED_${SEED}_SKIPPED remaining=$(remain)s"; continue; fi
  mkdir -p /tmp/out/seed-$SEED
  echo "--- panel seed $SEED (elapsed $(elapsed)s, remaining $(remain)s) ---"
  timeout 1400 python3 -B -m pilot.run_panel --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
    --arm challenger --seed "$SEED" --episodes /tmp/out/seed-$SEED/panel-episodes.jsonl --rows /tmp/out/seed-$SEED/panel-rows.json \
    --deadline 90 --max-turns 6 --timeout 1300 > /tmp/out/seed-$SEED/panel.log 2>&1 || echo "panel seed $SEED exit=$?"
  python3 - "$SEED" <<'PY'
import json,sys
from collections import Counter
seed=sys.argv[1]
try: rows=[json.loads(l) for l in open(f"/tmp/out/seed-{seed}/panel-episodes.jsonl")]
except Exception as exc:
    print("PANEL_UNREADABLE",seed,type(exc).__name__,flush=True); raise SystemExit(0)
c=Counter(r["outcome"] for r in rows)
by_family={}
for r in rows:
    f=by_family.setdefault(r["family"],{"episodes":0,"success":0}); f["episodes"]+=1; f["success"]+=int(r["outcome"]=="success")
summary={"seed":int(seed),"episodes":len(rows),"success":c["success"],"timeout":c["timeout"],"failure":c["failure"],
         "success_pct":round(100.0*c["success"]/max(len(rows),1),2),"complete":len(rows)==60,"by_family":dict(sorted(by_family.items()))}
open(f"/tmp/out/panel_seed{seed}.json","w").write(json.dumps(summary,indent=1))
print("SUITE "+json.dumps({k:v for k,v in summary.items() if k!="by_family"}),flush=True)
PY
  UP /tmp/out/panel_seed${SEED}.json
  UP /tmp/out/seed-$SEED/panel.log
done

python3 - "$NAME" "$(elapsed)" <<'PY' > /tmp/out/v2c_receipt.json
import json, os, sys, glob
name, elapsed = sys.argv[1], int(sys.argv[2])
def load(p):
    try: return json.load(open(p))
    except Exception: return None
receipt = {
    "arm": "v2c", "hardware": "RTX PRO 6000",
    "hf_model": "ayushchinmay/inkling2-v2c-merged",
    "served_name": name, "elapsed_secs": elapsed,
    "seeds": [37, 107, 271],
    "note": "MBPP+/BasicSecurity re-graded locally (py3.13) from the raw JSONL: the job image's "
            "py3.14 breaks evalplus reliability_guard; MultiChallenge graded locally with grade_mc_v10 (strict).",
    "suites": {},
}
for kind in ("coding", "panel"):
    for seed in (37, 107, 271):
        d = load(f"/tmp/out/{kind}_seed{seed}.json")
        if d is not None:
            receipt["suites"][f"{kind}_seed{seed}"] = d
d = load("/tmp/out/humaneval.json")
if d is not None: receipt["suites"]["humaneval_seed37"] = d
print(json.dumps(receipt, indent=1, sort_keys=True))
PY
UP /tmp/out/v2c_receipt.json

kill $VLLM_PID 2>/dev/null || true
echo "V2C_EVAL_DONE elapsed=$(elapsed)s"
