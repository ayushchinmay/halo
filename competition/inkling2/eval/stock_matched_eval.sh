#!/bin/bash
# Matched Stock thinkingmachines/Inkling-2-Mini eval on RTX PRO 6000.
# Suite order is time-guarded so every zero-overlap suite finishes before Repo/50 (held-out
# template variants, deliberately last). Same harness as v2b-final-rtx Job 2.
# Image: vllm/vllm-openai:inkling-2-mini. Model at /model (read-only), v7-stage1 at /data (read-only).
set -uo pipefail
export NLTK_DATA=/tmp/nltk_data
export PYTHONPATH=/data/phase3:/data/phase2:/data/v7-stage1:/data/v7-stage1/inkling2:/data/eval_pkg
NAME=stockmatched
SUB=outputs/stock-rtx-matched
BUDGET=${BUDGET:-3600}
T0=$(date +%s)
elapsed() { echo $(( $(date +%s) - T0 )); }
remain() { echo $(( BUDGET - $(elapsed) )); }
mkdir -p /tmp/out

python3 -m pip install --quiet --no-deps absl-py nltk immutabledict langdetect emoji syllapy pyyaml >> /tmp/stock_eval_setup.log 2>&1
python3 -m nltk.downloader -d /tmp/nltk_data punkt punkt_tab stopwords averaged_perceptron_tagger averaged_perceptron_tagger_eng >> /tmp/stock_eval_setup.log 2>&1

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
    print(subprocess.run(["tail", "-60", "/tmp/vllm.log"], capture_output=True, text=True).stdout, flush=True)
    raise SystemExit(4)
PY
SERVER_EXIT=$?
if [ "$SERVER_EXIT" -ne 0 ]; then tail -40 /tmp/vllm.log; kill $VLLM_PID 2>/dev/null || true; exit 1; fi
echo "SERVER_UP elapsed=$(elapsed)s"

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
    print("SKIP_UPLOAD", p, flush=True)
PY
}
SUM() { python3 - "$1" <<'PY'
import json, sys
try: d=json.load(open(sys.argv[1]))
except Exception as exc:
    print("SUITE_UNREADABLE", sys.argv[1], type(exc).__name__, flush=True); raise SystemExit(0)
flat={}
if isinstance(d,dict):
    for k,v in d.items():
        if isinstance(v,(int,float,str)) and len(str(v))<120: flat[k]=round(v,4) if isinstance(v,float) else v
        elif isinstance(v,list): flat[k+"_n"]=len(v)
        elif isinstance(v,dict):
            for k2,v2 in v.items():
                if isinstance(v2,(int,float)) and len(flat)<40: flat[f"{k}.{k2}"]=round(v2,4) if isinstance(v2,float) else v2
print("SUITE "+json.dumps(flat)[:1800],flush=True)
PY
}

cd /data/v7-stage1/inkling2

echo "=== CODING /24, seeds 37 107 271 ($(elapsed)s) ==="
for SEED in 37 107 271; do
  mkdir -p /tmp/out/seed-$SEED
  echo "--- coding seed $SEED (elapsed $(elapsed)s, remaining $(remain)s) ---"
  timeout 1600 python3 -B -m coding_eval.runner --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
    --work /tmp/coding-$SEED --output /tmp/out/seed-$SEED/coding.json --episodes /tmp/out/seed-$SEED/coding-episodes.jsonl \
    --seed "$SEED" --deadline 120 --timeout 1500 > /tmp/out/seed-$SEED/coding.log 2>&1 || echo "coding seed $SEED exit=$?"
  cp /tmp/out/seed-$SEED/coding.json /tmp/out/coding_seed${SEED}.json 2>/dev/null || true
  SUM /tmp/out/coding_seed${SEED}.json
  UP /tmp/out/coding_seed${SEED}.json coding_seed${SEED}.json
  cp /tmp/out/seed-$SEED/coding.log /tmp/out/coding_seed${SEED}.log 2>/dev/null || true
  UP /tmp/out/coding_seed${SEED}.log coding_seed${SEED}.log
done

echo "=== PANEL /60, seeds 37 107 271 ($(elapsed)s) ==="
for SEED in 37 107 271; do
  mkdir -p /tmp/out/seed-$SEED
  echo "--- panel seed $SEED (elapsed $(elapsed)s, remaining $(remain)s) ---"
  timeout 2000 python3 -B -m pilot.run_panel --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
    --arm stock --seed "$SEED" --episodes /tmp/out/seed-$SEED/panel-episodes.jsonl --rows /tmp/out/seed-$SEED/panel-rows.json \
    --deadline 90 --max-turns 6 --timeout 1800 > /tmp/out/seed-$SEED/panel.log 2>&1 || echo "panel seed $SEED exit=$?"
  python3 - "$SEED" <<'PY'
import json,sys
from collections import Counter
seed=sys.argv[1]
try: rows=[json.loads(l) for l in open(f"/tmp/out/seed-{seed}/panel-episodes.jsonl")]
except Exception as exc:
    print("PANEL_UNREADABLE",seed,type(exc).__name__,exc,flush=True); raise SystemExit(0)
c=Counter(r["outcome"] for r in rows)
by_family={}
for r in rows:
    f=by_family.setdefault(r["family"],{"episodes":0,"success":0}); f["episodes"]+=1; f["success"]+=int(r["outcome"]=="success")
summary={"seed":int(seed),"episodes":len(rows),"success":c["success"],"timeout":c["timeout"],"failure":c["failure"],
         "success_pct":round(100.0*c["success"]/max(len(rows),1),2),"complete":len(rows)==60,"by_family":dict(sorted(by_family.items()))}
open(f"/tmp/out/panel_seed{seed}.json","w").write(json.dumps(summary,indent=1))
print("SUITE "+json.dumps({k:v for k,v in summary.items() if k!="by_family"}),flush=True)
PY
  UP /tmp/out/panel_seed${SEED}.json panel_seed${SEED}.json
  UP /tmp/out/seed-$SEED/panel-episodes.jsonl panel_seed${SEED}_episodes.jsonl
  UP /tmp/out/seed-$SEED/panel.log panel_seed${SEED}.log
done

echo "=== HumanEval+ /164 seed 37, T=0, 1024 tok, ast-v1 ($(elapsed)s) ==="
timeout 2000 python3 /data/v8-smpo/baseline_humaneval.py --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
  --dataset /data/hep.jsonl --heap /tmp/heap.jsonl --out /tmp/out/humaneval.json \
  --mode chat --max-tokens 1024 --seed 37 --workers 4 --timeout 240 > /tmp/out/he.log 2>&1 || echo "humaneval exit=$?"
SUM /tmp/out/humaneval.json
UP /tmp/out/humaneval.json humaneval.json
UP /tmp/out/he.log he.log

echo "=== REPO /50 (held-out template variants), seeds 37 107 271, LAST ($(elapsed)s) ==="
for SEED in 37 107 271; do
  if [ "$(remain)" -ge 600 ]; then
    echo "--- repo seed $SEED (elapsed $(elapsed)s, remaining $(remain)s) ---"
    timeout 1200 python3 -B eval/repo_suite.py --endpoint http://127.0.0.1:8000/v1 --model "$NAME" \
      --output /tmp/out/repo_seed${SEED}.json --limit 50 --seed "$SEED" --timeout 180 > /tmp/out/repo_seed${SEED}.log 2>&1 || echo "repo${SEED} exit=$?"
    SUM /tmp/out/repo_seed${SEED}.json
    UP /tmp/out/repo_seed${SEED}.json repo_seed${SEED}.json
    UP /tmp/out/repo_seed${SEED}.log repo_seed${SEED}.log
  else
    echo "REPO_SEED_${SEED}_SKIPPED remaining=$(remain)s"
  fi
done

python3 - "$NAME" "$(elapsed)" <<'PY' > /tmp/out/stock_receipt.json
import json, os, sys, glob
name, elapsed = sys.argv[1], int(sys.argv[2])
def load(p):
    try: return json.load(open(p))
    except Exception: return None
receipt = {
    "arm": "stock", "hardware": "RTX PRO 6000",
    "hf_model": "thinkingmachines/Inkling-2-Mini",
    "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
    "served_name": name, "elapsed_secs": elapsed,
    "seeds": [37, 107, 271],
    "suites": {},
}
for kind in ("coding", "panel", "repo"):
    for seed in (37, 107, 271):
        d = load(f"/tmp/out/{kind}_seed{seed}.json")
        if d is not None:
            receipt["suites"][f"{kind}_seed{seed}"] = d
d = load("/tmp/out/humaneval.json")
if d is not None: receipt["suites"]["humaneval_seed37"] = d
print(json.dumps(receipt, indent=1, sort_keys=True))
PY
UP /tmp/out/stock_receipt.json stock_receipt.json

kill $VLLM_PID 2>/dev/null || true
echo "STOCK_MATCHED_DONE elapsed=$(elapsed)s"
