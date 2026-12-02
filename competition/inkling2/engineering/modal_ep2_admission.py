"""Plan one pinned Modal EP2 smoke locally. Cloud admission is deliberately disabled."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import modal

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
STAGE = "/mnt/halo/smoke-ep2-a2"
EXPECTED = {"smoke.yaml": "3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd", "serialization-only.jsonl": "9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec"}
LIFETIME, TRAIN_TIMEOUT = 900, 600


def plan(stage):
    for name, expected in EXPECTED.items():
        if hashlib.sha256((stage / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input fingerprint mismatch: {name}")
    return {"scope": "estimated only; no GPU allocation or training", "image": IMAGE, "gpu": "B200:2", "cpu_cores": 8,
            "memory_mib": 65536, "timeout_seconds": LIFETIME, "trainer_timeout_seconds": TRAIN_TIMEOUT,
            "automatic_retries": 0, "input_sha256": EXPECTED, "runtime_stage": STAGE,
            "all_in_cost_usd": None,
            "billing_status": "unknown; no current account rates, eligible grant or enforceable gross cap verified",
            "training_complete": False}


def validate_admission(_value=None, _now=None):
    """Fail closed: arbitrary local JSON is not an authenticated billing-control receipt."""
    raise ValueError("No trusted Modal billing verifier is configured; cloud admission is disabled")


def build_app():
    """Declare lazy Modal objects only. app.run/remote below is the spending boundary."""
    image = modal.Image.from_registry(IMAGE).entrypoint([]).env({
        "PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo",
        "WANDB_MODE": "disabled", "HF_HUB_DISABLE_TELEMETRY": "1",
    })
    app = modal.App("halo-mini-ep2-two-step")
    volume = modal.Volume.from_name("halo-mini-ep2-smoke", create_if_missing=False, version=2)

    @app.function(image=image, gpu="B200:2", cpu=(8, 8), memory=(65536, 65536),
                  volumes={"/mnt/halo": volume},
                  secrets=[], timeout=LIFETIME, startup_timeout=300, retries=0,
                  max_containers=1, min_containers=0, buffer_containers=0,
                  scaledown_window=2, single_use_containers=True,
                  serialized=True, include_source=False)
    def run_smoke(inputs, script, metadata):
        import datetime
        import hashlib
        import json
        from pathlib import Path
        import subprocess
        import time

        started = time.monotonic()
        stage = Path("/mnt/halo/smoke-ep2-a2")
        stage.mkdir(parents=True, exist_ok=False)  # refuse reusing/overwriting any attempt
        receipt = dict(metadata, started_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       trainer_exit_code=None, training_integrity_verified=False,
                       actual_cost_usd=None, gpu_request="B200:2")
        try:
            for name, content in inputs.items():
                if name not in ("smoke.yaml", "serialization-only.jsonl", "audit_halo_sft.py"):
                    raise ValueError("Unexpected input path")
                (stage / name).write_bytes(content)
            script_path = stage / "inside.sh"
            script_path.write_bytes(script)
            receipt["inside_sha256"] = hashlib.sha256(script).hexdigest()
            receipt["input_sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in inputs.items()}
            for directory in ("hf", "hf/datasets", "tmp"):
                (Path("/mnt/halo") / directory).mkdir(parents=True, exist_ok=True)
            with (stage / "preflight.log").open("x") as log:
                result = subprocess.run(["bash", str(script_path)], stdout=log,
                                        stderr=subprocess.STDOUT, timeout=780, check=False)
            receipt["trainer_exit_code"] = result.returncode
        except Exception as exc:
            receipt["failure_type"] = type(exc).__name__
            raise
        finally:
            receipt["elapsed_seconds"] = time.monotonic() - started
            (stage / "execution.json").write_text(json.dumps(receipt, indent=2) + "\n")
            volume.commit()
        return receipt

    return app, run_smoke


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=Path, default=Path("runs/halo-setup-20261202"))
    p.add_argument("--launch", action="store_true", help="disabled until authenticated credit-only admission is available")
    a = p.parse_args()
    if a.launch:
        p.error("REFUSED before plan or Modal access: no authenticated billing verifier, grant evidence, saved $0 net limit, or enforceable all-in gross cap")
    try:
        summary = plan(a.stage)
    except (OSError, ValueError) as exc:
        p.error(f"Offline plan refused: {exc}")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
