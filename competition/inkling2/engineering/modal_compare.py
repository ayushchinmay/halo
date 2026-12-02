"""Spend-bounded launcher for the base-versus-adapted prediction comparison.

Reuses the admission module's image, volume, rate card and receipt rules. The comparison is a
forward-only job, but it still runs on B200:2 because the frozen-bank release requires EP >= 2.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import modal

from engineering.modal_ep2_admission import (
    IMAGE, MODEL, REVISION, RATE_CARD_SOURCE, RATE_CARD_DATE, RATES, STAGE, VOLUME,
    rate_card_cost, require_ceiling, update_receipt, write_receipt,
)

EXPECTED_ADAPTER_SHA256 = "9cdc1ee6e279881d58cb2fe99b082b0661f8ca578d90da821b1b8f22063b2bce"
# Measured after the prefetch committed the pinned checkpoint.
VOLUME_BYTES = 20191586893
STORAGE_RATE_GIB_MONTH = 0.09          # https://modal.com/pricing, read 2026-12-02
STORAGE_FREE_GIB = 1024                # "includes 1 TiB / mo free"
CHECKPOINT = f"{STAGE}/continuous/checkpoint-2"
PAYLOAD_FILES = ("compare_halo.py", "compare_inside.sh", "audit_halo_sft.py",
                 "smoke.yaml", "serialization-only.jsonl")
INPUT_SHA256 = {
    "smoke.yaml": "3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd",
    "serialization-only.jsonl": "9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec",
}


def storage_disclosure(total_bytes: int = VOLUME_BYTES) -> dict:
    """What the volume costs per month, and what is actually charged after the free tier."""
    gib = total_bytes / 2 ** 30
    gross = gib * STORAGE_RATE_GIB_MONTH
    return {"volume_gib": round(gib, 2), "rate_gib_month_usd": STORAGE_RATE_GIB_MONTH,
            "gross_month_usd": round(gross, 4), "free_tier_gib": STORAGE_FREE_GIB,
            "effective_month_usd": round(gross, 4) if gib > STORAGE_FREE_GIB else 0.0,
            "source": RATE_CARD_SOURCE, "read_on": RATE_CARD_DATE}


def cost_breakdown(*, gpu_seconds: float, startup_seconds: float) -> dict:
    """Bound for one attempt, with the startup window priced instead of assumed away.

    Startup (image pull plus container start) is charged here at the full allocation, which
    over-states it: the compute rates are the same ones the run uses. Over-stating a ceiling is the
    safe direction. Volume storage is reported separately because it accrues per month, not per run.
    """
    run = rate_card_cost(gpus=2, cpu_cores=8, gib=64, seconds=gpu_seconds)
    startup = rate_card_cost(gpus=2, cpu_cores=8, gib=64, seconds=startup_seconds)
    return {"run_usd": round(run, 4), "startup_ceiling_usd": round(startup, 4),
            "total_usd": round(run + startup, 4),
            "run_seconds": gpu_seconds, "startup_seconds": startup_seconds,
            "storage": storage_disclosure()}


def payload_bytes(code_dir: Path, data_dir: Path) -> dict[str, bytes]:
    """Code ships from engineering/, the pinned inputs from the stage directory."""
    payload = {}
    for name in PAYLOAD_FILES:
        source = data_dir if name in INPUT_SHA256 else code_dir
        data = (source / name).read_bytes()
        expected = INPUT_SHA256.get(name)
        if expected is not None and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Input fingerprint mismatch: {name}")
        payload[name] = data
    return payload


def deadlines(gpu_seconds: float) -> tuple[int, int]:
    """Function timeout and the inner subprocess deadline derived from one number.

    The 60 s gap lets the container finish reporting and commit the volume after the script is killed.
    """
    if gpu_seconds <= 120:
        raise ValueError("gpu_seconds must leave room for teardown (greater than 120)")
    return int(gpu_seconds), int(gpu_seconds) - 60


def build_app(gpu_seconds: float = 600, startup_seconds: float = 600):
    """Declares the allocation only; no container starts until a ceiling is authorized.

    `gpu_seconds` is the function timeout *and* the subprocess deadline, so the number that prices the
    bound is the number that actually stops the job. An earlier revision hard-coded 900/840 and priced
    whatever the caller passed, which made the bound decorative.
    """
    function_timeout, subprocess_deadline = deadlines(gpu_seconds)
    import modal as _modal

    app = _modal.App("halo-mini-ep2-compare")
    image = _modal.Image.from_registry(IMAGE, add_python=None)
    volume = _modal.Volume.from_name(VOLUME, version=2, create_if_missing=False)

    @app.function(image=image, cpu=8, memory=65536, gpu="B200:2", volumes={"/mnt/halo": volume},
                  timeout=function_timeout, startup_timeout=int(startup_seconds), retries=0,
                  max_containers=1,
                  single_use_containers=True, serialized=True, include_source=False)
    def run_compare(payload: dict, metadata: dict) -> dict:
        import datetime as dt
        import hashlib
        import json as _json
        import os
        import subprocess
        from pathlib import Path as _Path

        stage = _Path(STAGE)
        stage.mkdir(parents=True, exist_ok=True)
        for name in payload:
            (stage / name).write_bytes(payload[name])
        for name in payload:
            if hashlib.sha256((stage / name).read_bytes()).digest() != hashlib.sha256(payload[name]).digest():
                raise ValueError(f"Staged input differs from the payload: {name}")
        (stage / "compare_inside.sh").chmod(0o700)
        attempt = str(metadata.get("attempt", 1))
        receipt = dict(metadata)
        receipt.update({"function_timeout_seconds": function_timeout,
                        "subprocess_deadline_seconds": subprocess_deadline,
                        "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "trainer_exit_code": None, "comparison_verified": False,
                        "actual_cost_usd": None})
        environment = {**os.environ, "HALO_ATTEMPT": attempt,
                       "HALO_EXPECT_ADAPTER_SHA": metadata["expected_adapter_sha256"],
                       # Leave 30 s inside the subprocess deadline for the verify pass.
                       "HALO_TORCHRUN_TIMEOUT": str(max(subprocess_deadline - 30, 60))}
        preflight = stage / f"compare-preflight-{attempt}.log"
        with preflight.open("x") as log:
            result = subprocess.run(["bash", str(stage / "compare_inside.sh")], stdout=log,
                                    stderr=subprocess.STDOUT, timeout=subprocess_deadline,
                                    check=False, env=environment)
        volume.commit()  # without this the container's writes are lost when it is torn down
        receipt["trainer_exit_code"] = result.returncode
        # Carry the tails in the receipt so diagnosis never depends on volume persistence.
        logs = {}
        for name in (preflight.name, f"compare-run-{attempt}.log"):
            path = stage / name
            if path.is_file():
                text = path.read_text(errors="replace")
                # Prefer the first failure block over the launcher's trailing summary.
                marker = text.find("ValueError")
                if marker < 0:
                    marker = text.find("Error")
                logs[name] = text[max(0, marker - 2000):marker + 1200] if marker >= 0 else text[-3000:]
        receipt["log_tails"] = logs
        verification = stage / f"compare-verification-{attempt}.json"
        if verification.is_file():
            text = verification.read_text(errors="replace")
            try:
                receipt["verification"] = _json.loads(text)
                receipt["comparison_verified"] = bool(receipt["verification"].get("verified"))
            except ValueError:
                # Verification wrote something that is not JSON; keep it rather than crashing the receipt.
                receipt["verification_error"] = text[-2000:]
                receipt["comparison_verified"] = False
        return receipt

    return app, run_compare


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-compare", action="store_true", required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--gpu-seconds", type=float, default=600,
                        help="Function timeout AND subprocess deadline; prices the bound")
    parser.add_argument("--startup-seconds", type=float, default=600,
                        help="Image-pull/start window, priced separately in the bound")
    parser.add_argument("--authorized-ceiling-usd", type=float)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    breakdown = cost_breakdown(gpu_seconds=args.gpu_seconds, startup_seconds=args.startup_seconds)
    bound = breakdown["total_usd"]
    ceiling = require_ceiling(args.authorized_ceiling_usd, bound, "the comparison job")
    payload = payload_bytes(Path(__file__).parent,
                            Path(__file__).parent.parent / "runs" / "halo-setup-20261202")
    metadata = {"phase": "compare", "attempt": args.attempt,
                "authorized_ceiling_usd": ceiling, "computed_bound_usd": round(bound, 4),
                "cost_breakdown": breakdown,
                "image": IMAGE, "model": MODEL, "model_revision": REVISION,
                "checkpoint": CHECKPOINT, "expected_adapter_sha256": EXPECTED_ADAPTER_SHA256,
                "rate_card": {**RATES, "source": RATE_CARD_SOURCE, "read_on": RATE_CARD_DATE},
                "scope": "forward-only prediction comparison; no grader, no capability score"}
    write_receipt(args.receipt, {**metadata, "status": "authorized"})
    app, run_compare = build_app(gpu_seconds=args.gpu_seconds,
                                 startup_seconds=args.startup_seconds)
    with modal.enable_output(), app.run():
        update_receipt(args.receipt, {**metadata, "status": "app_started"})
        result = run_compare.remote(payload, metadata)
    result["actual_cost_usd"] = None
    result["cost_readback"] = "run --account after this receipt; the workspace API reports usage cost only"
    args.receipt.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result.get("comparison_verified") else 1


if __name__ == "__main__":
    sys.exit(main())
