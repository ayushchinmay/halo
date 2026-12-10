#!/usr/bin/env python3
"""Launch the ONE paired expanded-coding-v2 job (65-minute hard cap, ~$2.98 at $2.75/h)."""
import os
import sys

sys.path.insert(0, "/research/workspace/hfcli")
from huggingface_hub import HfApi, Volume

REPO = "ayushchinmay/v7-stage1"
IMAGE = "vllm/vllm-openai:inkling-2-mini"
STOCK = "thinkingmachines/Inkling-2-Mini"
V2B = "ayushchinmay/inkling2-v2b-merged"


def main():
    command = ["bash", "/data/expanded-coding-v2/run_expanded_coding_v2.sh"]
    env = {"HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1",
           "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
    volumes = [
        Volume(type="model", source=REPO, mount_path="/data", read_only=True),
        Volume(type="model", source=STOCK, mount_path="/model_stock_vol", read_only=True),
        Volume(type="model", source=V2B, mount_path="/model_v2b_vol", read_only=True),
    ]
    token = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=token)
    job = api.run_job(image=IMAGE, command=command, flavor="rtx-pro-6000",
                      timeout="65m", name="expanded-coding-v2c", env=env,
                      secrets={"HF_TOKEN": token}, volumes=volumes,
                      labels={"stage": "expanded-coding-v2"})
    print("JOB_ID", job.id)
    print("URL", job.url)


if __name__ == "__main__":
    main()
