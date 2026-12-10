#!/usr/bin/env python3
"""Launch the ONE v2b-repro expansion job: 4 suites, 40-minute cap (~$1.83 max)."""
import os
import sys

sys.path.insert(0, "/research/workspace/hfcli")
from huggingface_hub import HfApi, Volume

REPO = "ayushchinmay/v7-stage1"
IMAGE = "vllm/vllm-openai:inkling-2-mini"


def main():
    command = ["bash", "/data/v2b-repro-expanded/run_v2b_repro_expanded.sh"]
    env = {"HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_XET": "1", "PYTHONUNBUFFERED": "1",
           "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0"}
    # Only the harness volume is mounted: the checkpoint is snapshot_download'ed to local
    # disk because serving safetensors from a FUSE mount hangs at 0% shard load.
    volumes = [Volume(type="model", source=REPO, mount_path="/data", read_only=True)]
    token = os.environ["HF_TOKEN"].strip()
    api = HfApi(token=token)
    job = api.run_job(image=IMAGE, command=command, flavor="rtx-pro-6000",
                      timeout="40m", name="v2b-repro-expanded", env=env,
                      secrets={"HF_TOKEN": token}, volumes=volumes,
                      labels={"stage": "v2b-repro-expanded"})
    print("JOB_ID", job.id)
    print("URL", job.url)


if __name__ == "__main__":
    main()
