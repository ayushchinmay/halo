#!/bin/bash
# ONE-STEP NO-GO fold: pull expanded-eval receipts from HF, then fold into
# CANONICAL_SCORES.json + SUBMISSION.md (+ chart/HF-card instructions).
# Does NOT overwrite ayushchinmay/inkling2-v2b-merged. Requires HF_TOKEN in env.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
export HF_HUB_DISABLE_XET=1
mkdir -p runs/expanded-eval
python3 - <<'PY'
import os, sys
sys.path.insert(0, "/research/workspace/hfcli")
from huggingface_hub import hf_hub_download
files = []
for arm in ("stock", "v2b"):
    for name in ("mbpp_summary.json", "injection_summary.json", "secure_coding_summary.json"):
        files.append(f"outputs/expanded-eval-rtx/regraded/{arm}/{name}")
for f in files:
    hf_hub_download(repo_id="ayushchinmay/v7-stage1", filename=f, repo_type="model",
                    token=os.environ["HF_TOKEN"].strip(), local_dir="runs/expanded-eval")
print("DOWNLOADED", len(files), "receipt files")
PY
python3 competition/scripts/fold_expanded_receipts.py
