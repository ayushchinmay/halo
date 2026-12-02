"""Plan or explicitly admit one Modal EP2 smoke; default path never contacts Modal."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import modal

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
STAGE = "/mnt/halo/smoke-ep2-a2"
EXPECTED = {"smoke.yaml": "3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd", "serialization-only.jsonl": "9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec"}
# GPU list prices and 3x sandbox planning factor; excludes storage, network and image/build.
GPU_SEC, CPU_SEC, MEM_SEC = 0.002081, 0.0000131, 0.00000222
LIFETIME, TRAIN_TIMEOUT = 900, 600


def plan(stage):
    for name, expected in EXPECTED.items():
        if hashlib.sha256((stage / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Input fingerprint mismatch: {name}")
    compute = LIFETIME * 3 * (2 * GPU_SEC + 8 * CPU_SEC + 64 * MEM_SEC)
    return {"scope": "estimated only; no GPU allocation or training", "image": IMAGE, "gpu": "B200:2", "cpu_cores": 8,
            "memory_mib": 65536, "timeout_seconds": LIFETIME, "trainer_timeout_seconds": TRAIN_TIMEOUT,
            "automatic_retries": 0, "input_sha256": EXPECTED, "runtime_stage": STAGE,
            "estimated_3x_compute_usd": round(compute, 4),
            "excluded_charges": "image/build, storage, network, taxes, startup outside billed sandbox and future calls; not an all-in quote",
            "training_complete": False}


def validate_admission(value, now=None):
    """Validate an operator-reviewed local attestation, not a billing API response.

    Never create this attestation from guesses or from a successful config parse.
    The provider's saved limits, not these local fields, must prevent overspend.
    """
    if not isinstance(value, dict):
        raise ValueError("Admission must be a JSON object")
    now = now or dt.datetime.now(dt.timezone.utc)
    for field in ("operator_approved", "modal_identity_verified", "b200_covered",
                  "saved_net_limit_verified", "provider_gross_cap_verified"):
        if value.get(field) is not True:
            raise ValueError(f"Admission missing verified {field}")
    def amount(field):
        number = value.get(field)
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            raise ValueError(f"Admission missing numeric {field}")
        import math
        if not math.isfinite(number) or number < 0:
            raise ValueError(f"Invalid {field}")
        return number
    if amount("saved_net_spend_limit_usd") != 0:
        raise ValueError("Saved net Spend limit must equal $0")
    total = amount("all_in_attempt_upper_bound_usd")
    cap = amount("provider_gross_cap_remaining_usd")
    grant = amount("eligible_grant_remaining_usd")
    if not 0 < total <= cap <= grant:
        raise ValueError("Require 0 < all-in attempt bound <= provider gross cap remaining <= eligible grant")
    # The conservative compute estimate alone is not an all-in upper bound.
    compute = LIFETIME * 3 * (2 * GPU_SEC + 8 * CPU_SEC + 64 * MEM_SEC)
    if total < compute:
        raise ValueError("All-in upper bound is below the conservative compute estimate")
    for field in ("checked_at_utc", "grant_expires_at_utc"):
        raw = value.get(field)
        if not isinstance(raw, str):
            raise ValueError(f"Missing {field}")
        stamp = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            raise ValueError(f"Timezone missing: {field}")
        if field == "checked_at_utc" and not dt.timedelta(0) <= now - stamp <= dt.timedelta(hours=1):
            raise ValueError("Billing verification must be no more than one hour old, not in future")
        if field == "grant_expires_at_utc" and stamp <= now + dt.timedelta(seconds=LIFETIME + 600):
            raise ValueError("Grant expires before the bounded attempt plus startup margin")
    if not isinstance(value.get("evidence_paths"), list) or not value["evidence_paths"]:
        raise ValueError("Missing reviewed redacted evidence paths")
    for entry in value["evidence_paths"]:
        if not isinstance(entry, str) or not Path(entry).is_file():
            raise ValueError("Reviewed evidence file is not available locally")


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
    volume = modal.Volume.from_name("halo-mini-ep2-smoke", create_if_missing=True, version=2)

    @app.function(image=image, gpu="B200:2", cpu=(8, 8), memory=(65536, 65536),
                  ephemeral_disk=131072, volumes={"/mnt/halo": volume},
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
                if name not in ("smoke.yaml", "serialization-only.jsonl"):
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
    p.add_argument("--launch", action="store_true")
    p.add_argument("--admission", type=Path, help="Operator-reviewed redacted billing attestation; never secrets")
    p.add_argument("--receipt", type=Path, help="New local execution receipt; mandatory with --launch")
    a = p.parse_args()
    summary = plan(a.stage)
    print(json.dumps(summary, indent=2, sort_keys=True))
    if a.launch:
        if a.admission is None or a.receipt is None:
            p.error("REFUSED: --admission and a new --receipt are required; no cloud resources created")
        try:
            validate_admission(json.loads(a.admission.read_text()))
        except (ValueError, OSError, TypeError) as exc:
            p.error(f"REFUSED before cloud access: {exc}")
        if a.receipt.exists() or not a.receipt.parent.is_dir():
            p.error("Execution receipt must be new in an existing dedicated local directory")
        script = Path(__file__).with_name("modal_ep2_inside.sh").read_bytes()
        inputs = {name: (a.stage / name).read_bytes() for name in EXPECTED}
        metadata = {"scope": "real EP2 trainer attempt; exit zero is not integrity acceptance",
                    "image": IMAGE, "base_revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
                    "admission_sha256": hashlib.sha256(a.admission.read_bytes()).hexdigest(),
                    "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "inside_sha256": hashlib.sha256(script).hexdigest(),
                    "actual_cost_usd": None}
        # Persist the identity even if the remote call fails; no automatic application retry.
        with a.receipt.open("x") as handle:
            json.dump(dict(metadata, status="starting", actual_cost_usd=None), handle)
        app, run_smoke = build_app()
        with modal.enable_output(), app.run():
            metadata["modal_app_id"] = app.app_id
            a.receipt.write_text(json.dumps(dict(metadata, status="app_started"), indent=2) + "\n")
            try:
                result = run_smoke.remote(inputs, script, metadata)
            except Exception as exc:
                a.receipt.write_text(json.dumps(dict(metadata, status="remote_failed",
                                                     failure_type=type(exc).__name__), indent=2) + "\n")
                raise
            a.receipt.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2))
            if result["trainer_exit_code"] != 0:
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
