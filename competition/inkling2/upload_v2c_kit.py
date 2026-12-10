#!/usr/bin/env python3
"""Upload the v2c train + eval kits to ayushchinmay/v7-stage1."""
import os
import sys
from pathlib import Path

sys.path.insert(0, "/research/workspace/hfcli")
from huggingface_hub import HfApi

TOKEN = os.environ["HF_TOKEN"].strip()
API = HfApi(token=TOKEN)
REPO = "ayushchinmay/v7-stage1"
HERE = Path("/research/whitecircle/Project1/halo-private/competition/inkling2")

FILES = [
    # train kit
    ("v2c_train.sh", "v2c-train/v2c_train.sh"),
    ("verify_repro_merge_v2c.py", "v2c-train/verify_repro_merge_v2c.py"),
    ("build_data_v2c.py", "v2c-train/build_data_v2c.py"),
    ("audit_v2c_leakage.py", "v2c-train/audit_v2c_leakage.py"),
    ("configs/sft_stage1.yaml", "v2c-train/sft_stage1.yaml"),
    ("configs/sft_stage2.yaml", "v2c-train/sft_stage2.yaml"),
    ("data-a1/train.jsonl", "v2c-train/data-a1/train.jsonl"),
    ("data-a1/receipt.json", "v2c-train/data-a1/receipt.json"),
    ("data-v2c/train.jsonl", "v2c-train/data-v2c/train.jsonl"),
    ("data-v2c/new_rows.jsonl", "v2c-train/data-v2c/new_rows.jsonl"),
    ("data-v2c/receipt.json", "v2c-train/data-v2c/receipt.json"),
    ("data-v2c/leakage_receipt.json", "v2c-train/data-v2c/leakage_receipt.json"),
    ("data-v2/train.jsonl", "v2c-train/data-v2/train.jsonl"),
    ("data-v2/receipt.json", "v2c-train/data-v2/receipt.json"),
    # eval kit
    ("v2c_eval.sh", "v2c-eval/v2c_eval.sh"),
    # inkling2 harness modules for the coding/panel suites
    ("coding_eval/__init__.py", "inkling2/coding_eval/__init__.py"),
    # empty package markers written from a temp file
    ("coding_eval/runner.py", "inkling2/coding_eval/runner.py"),
    ("coding_eval/tasks.py", "inkling2/coding_eval/tasks.py"),
    ("coding_eval/tools.py", "inkling2/coding_eval/tools.py"),

    ("pilot/families.py", "inkling2/pilot/families.py"),
    ("pilot/grade.py", "inkling2/pilot/grade.py"),
    ("pilot/prepare.py", "inkling2/pilot/prepare.py"),
    ("pilot/probe_stock_endpoint.py", "inkling2/pilot/probe_stock_endpoint.py"),
    ("pilot/run_panel.py", "inkling2/pilot/run_panel.py"),
    ("audit_stock_release.py", "inkling2/audit_stock_release.py"),
]


def main():
    import tempfile
    with tempfile.NamedTemporaryFile("w", delete=False, suffix=".py") as f:
        f.write('"""empty package marker"""\n')
        tmp = f.name
    for remote in ("inkling2/coding_eval/__init__.py", "inkling2/pilot/__init__.py"):
        API.upload_file(path_or_fileobj=tmp, path_in_repo=remote, repo_id=REPO,
                        repo_type="model", commit_message="v2c kit " + remote)
        print("UPLOADED", remote)
    for local, remote in FILES:
        p = HERE / local
        assert p.exists(), "missing " + local
        API.upload_file(path_or_fileobj=str(p), path_in_repo=remote,
                        repo_id=REPO, repo_type="model",
                        commit_message="v2c kit " + remote)
        print("UPLOADED", remote)
    # engineering dir (pilot/prepare.py imports engineering.ep2_preflight)
    API.upload_folder(folder_path=str(HERE / "engineering"), path_in_repo="inkling2/engineering",
                      repo_id=REPO, repo_type="model", commit_message="v2c kit engineering")
    print("UPLOADED inkling2/engineering/")
    files = API.list_repo_files(REPO, repo_type="model")
    for prefix in ("v2c-train/", "v2c-eval/", "inkling2/"):
        print(prefix, sum(1 for f in files if f.startswith(prefix)), "files")


if __name__ == "__main__":
    main()
