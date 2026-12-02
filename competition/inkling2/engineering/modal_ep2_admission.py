"""Spend-bounded launcher for the Halo EP2 smoke. Nothing here launches without a stated ceiling.

Two different things were conflated in an earlier revision and are separated here:

* An *authorization* is a number the operator states ("spend at most this much"). It bounds what
  this program may do, so the program can enforce it.
* *Evidence of provider state* (saved Spend limit, credit balance) cannot be produced by a file
  this program writes. Modal's SDK exposes usage cost only, so that evidence is not claimed here.

Admission therefore rests on `--authorized-ceiling-usd`, compared against a ceiling computed from
the published rate card for the exact allocation, plus observed cost read back afterwards.
"""

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import modal

# The pinned client (1.3.1) accepts builders 2023.12 / 2024.04 / 2024.10 / 2025.06, while the
# workspace default is newer; without this the app fails at image load before any container starts.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
BUILDERS = ("2023.12", "2024.04", "2024.10", "2025.06")

IMAGE = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
STAGE = "/mnt/halo/smoke-ep2-a2"
VOLUME = "halo-mini-ep2-smoke"
MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
EXPECTED = {
    "smoke.yaml": "3ad495ca5e84a9c88ecd0a546657e200acc365743f03625457fd675bcae180dd",
    "serialization-only.jsonl": "9d8a0d9ef25d2330d59edd4a59e15eac193b0d2dfcea67836666b16a570a05ec",
}
# Published list rates, read from https://modal.com/pricing on 2026-12-02. Functions bill at list;
# only Sandboxes bill at 3x, and this launcher uses a Function.
RATES = {"b200_gpu_second": 0.002081, "cpu_core_second": 0.0000131, "gib_second": 0.00000222}
RATE_CARD_SOURCE = "https://modal.com/pricing"
RATE_CARD_DATE = "2026-12-02"


def rate_card_cost(*, gpus: int, cpu_cores: float, gib: float, seconds: float) -> float:
    """List-price ceiling for this allocation held for `seconds`; a bound, not a forecast."""
    if min(gpus, cpu_cores, gib) < 0 or seconds <= 0:
        raise ValueError("Rates need non-negative resources and a positive duration")
    return seconds * (gpus * RATES["b200_gpu_second"] + cpu_cores * RATES["cpu_core_second"]
                      + gib * RATES["gib_second"])


def require_ceiling(stated: float | None, computed: float, what: str) -> float:
    """The operator's number must exist, be finite, and cover the computed bound."""
    if stated is None:
        raise ValueError(f"Refused: no --authorized-ceiling-usd, so no spend is authorized for {what}")
    if isinstance(stated, bool) or not isinstance(stated, (int, float)) or not math.isfinite(stated):
        raise ValueError("Refused: --authorized-ceiling-usd must be a finite number")
    if stated < computed:
        raise ValueError(f"Refused: ceiling ${stated:.2f} does not cover the computed bound "
                         f"${computed:.2f} for {what}")
    return stated


def inputs(stage: Path) -> dict[str, bytes]:
    payload = {}
    for name, expected in EXPECTED.items():
        data = (stage / name).read_bytes()
        if expected is not None and hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Input fingerprint mismatch: {name}")
        payload[name] = data
    audit = Path(__file__).with_name("audit_halo_sft.py").read_bytes()
    payload["audit_halo_sft.py"] = audit
    payload["inside.sh"] = Path(__file__).with_name("modal_ep2_inside.sh").read_bytes()
    return payload


def plan(*, gpu_seconds: float, prefetch_seconds: float) -> dict:
    smoke = rate_card_cost(gpus=2, cpu_cores=8, gib=64, seconds=gpu_seconds)
    prefetch = rate_card_cost(gpus=0, cpu_cores=4, gib=16, seconds=prefetch_seconds)
    return {"scope": "plan only; nothing allocated", "image": IMAGE, "volume": VOLUME,
            "model": MODEL, "model_revision": REVISION,
            "gpu_phase": {"gpu": "B200:2", "cpu_cores": 8, "memory_mib": 65536,
                          "timeout_seconds": gpu_seconds, "retries": 0, "ceiling_usd": round(smoke, 4)},
            "prefetch_phase": {"gpu": None, "cpu_cores": 4, "memory_mib": 16384,
                               "timeout_seconds": prefetch_seconds, "retries": 0,
                               "ceiling_usd": round(prefetch, 4)},
            "combined_ceiling_usd": round(smoke + prefetch, 4),
            "rate_card": {**RATES, "source": RATE_CARD_SOURCE, "read_on": RATE_CARD_DATE},
            "excluded": "volume storage beyond the 1 TiB free tier, image pull egress, taxes, "
                        "and any future invocation",
            "training_complete": False}


def build_app(*, gpu_seconds: float, prefetch_seconds: float):
    """Lazy declarations only; `app.run()`/`.remote()` below is the spending boundary."""
    image = modal.Image.from_registry(IMAGE).entrypoint([]).env({
        "PYTHONPATH": "/workspace", "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/mnt/halo/hf", "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo",
        "WANDB_MODE": "disabled", "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
    })
    app = modal.App("halo-mini-ep2-two-step")
    volume = modal.Volume.from_name(VOLUME, create_if_missing=False, version=2)

    @app.function(image=image, cpu=4, memory=16384, volumes={"/mnt/halo": volume},
                  timeout=int(prefetch_seconds), startup_timeout=1800, retries=0, max_containers=1,
                  single_use_containers=True, serialized=True, include_source=False)
    def prefetch(metadata):
        """Network-bound only: snapshot the pinned checkpoint into the volume, then stop."""
        import datetime as dt
        import time
        from pathlib import Path as _Path

        started = time.monotonic()
        ( _Path("/mnt/halo") / "hf" ).mkdir(parents=True, exist_ok=True)
        from huggingface_hub import snapshot_download
        path = snapshot_download(MODEL, revision=REVISION, allow_patterns=[
            "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"])
        files = sorted(p.name for p in _Path(path).iterdir())
        total = sum(p.stat().st_size for p in _Path(path).rglob("*") if p.is_file())
        volume.commit()
        return {**metadata, "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "snapshot_path": str(path), "file_count": len(files),
                "bytes_on_volume": total, "elapsed_seconds": round(time.monotonic() - started, 3),
                "scope": "checkpoint download only; no training, no adapter, no score"}

    @app.function(image=image, gpu="B200:2", cpu=(8, 8), memory=(65536, 65536),
                  volumes={"/mnt/halo": volume}, timeout=int(gpu_seconds), startup_timeout=300,
                  retries=0, max_containers=1, min_containers=0, buffer_containers=0,
                  scaledown_window=2, single_use_containers=True, serialized=True, include_source=False)
    def run_smoke(payload, metadata):
        """Two audited optimizer steps on the shipped trainer, save + exact resume, then report."""
        import datetime as dt
        import hashlib
        import json as _json
        import os
        import subprocess
        import time
        from pathlib import Path as _Path

        started = time.monotonic()
        stage = _Path(STAGE)
        # The stage also carries the pinned inputs, so it may already exist; freshness is enforced
        # per attempt below, and every input is re-hashed against the bytes we just wrote.
        stage.mkdir(parents=True, exist_ok=True)
        receipt = {**metadata, "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                   "trainer_exit_code": None, "training_integrity_verified": False,
                   "actual_cost_usd": None}
        try:
            for name, content in payload.items():
                if name not in ("smoke.yaml", "serialization-only.jsonl", "audit_halo_sft.py", "inside.sh"):
                    raise ValueError("Unexpected input path")
                (stage / name).write_bytes(content)
            for name, content in payload.items():
                if hashlib.sha256((stage / name).read_bytes()).digest() != hashlib.sha256(content).digest():
                    raise ValueError(f"Staged input differs from the payload: {name}")
            (stage / "inside.sh").chmod(0o700)
            receipt["payload_sha256"] = {k: hashlib.sha256(v).hexdigest() for k, v in payload.items()}
            for directory in ("hf", "hf/datasets", "tmp"):
                (_Path("/mnt/halo") / directory).mkdir(parents=True, exist_ok=True)
            attempt = str(metadata.get("attempt", 1))
            for name in (f"preflight-{attempt}.log", f"first-training-{attempt}.log"):
                if (stage / name).exists():
                    raise ValueError(f"Attempt {attempt} already has logs; choose a new --attempt")
            environment = {**os.environ, "HALO_ATTEMPT": attempt,
                           "HALO_AUDIT_DIR": str(stage / f"audit-{attempt}")}
            with (stage / f"preflight-{attempt}.log").open("x") as log:
                result = subprocess.run(["bash", str(stage / "inside.sh")], stdout=log,
                                        stderr=subprocess.STDOUT, timeout=int(gpu_seconds) - 60,
                                        check=False, env=environment)
            receipt["trainer_exit_code"] = result.returncode
            for name in (f"first-verification-{attempt}.json", f"resume-verification-{attempt}.json",
                         f"audit-{attempt}/runtime.json"):
                if (stage / name).is_file():
                    key = name.rsplit("/", 1)[-1].replace(".json", "")
                    receipt[key] = _json.loads((stage / name).read_text())
            tag = metadata.get("attempt", 1)
            receipt["training_integrity_verified"] = integrity_claim(
                receipt.get(f"first-verification-{tag}"), receipt.get(f"resume-verification-{tag}"),
                result.returncode)
        finally:
            receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
            (stage / "execution.json").write_text(_json.dumps(receipt, indent=2) + "\n")
            volume.commit()
        return receipt

    return app, prefetch, run_smoke


def account_summary() -> dict:
    """Authenticated read-only identity and usage. Cost only: the SDK exposes no limit or credit."""
    import asyncio

    from modal import _billing

    async def report():
        rows = await _billing._workspace_billing_report(
            start=dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc), resolution="d")
        return rows

    rows = asyncio.run(report())
    total = sum((row["cost"] for row in rows), start=0)
    return {"usage_rows": len(rows), "observed_cost_usd": str(total),
            "note": "usage cost from the authenticated workspace API; no spend limit or credit balance is exposed"}


def integrity_claim(first, resume, returncode):
    """The smoke's acceptance claim, derived only from the per-rank observer records.

    Each phase must show every rank with unchanged frozen banks, a verified base revision, the
    expected optimizer step, one agreed adapter digest, and the two checkpoints must differ —
    i.e. the adapter actually moved between step 1 and step 2.
    """
    def phase_ok(record, step):
        rows = (record or {}).get("ranks") or []
        if len(rows) != 2:
            return False
        return all(row.get("frozen_unchanged") is True
                   and row.get("loaded_base_revision_verified") is True
                   and row.get("optimizer_step") == step for row in rows) \
            and len({row.get("adapter_file_sha256") for row in rows}) == 1

    if returncode != 0 or not phase_ok(first, 1) or not phase_ok(resume, 2):
        return False
    return first["ranks"][0]["adapter_file_sha256"] != resume["ranks"][0]["adapter_file_sha256"]


def write_receipt(path: Path, payload: dict) -> None:
    """Claim a new receipt: refuse to touch a path that already exists."""
    if path.exists():
        raise ValueError(f"Refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def update_receipt(path: Path, payload: dict) -> None:
    """Rewrite the receipt this run already claimed, so a crash still leaves the app ID behind."""
    if not path.is_file():
        raise ValueError(f"Receipt {path} was never claimed; refusing to invent one")
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=Path("runs/halo-setup-20261202"))
    parser.add_argument("--account", action="store_true", help="read-only identity and usage")
    parser.add_argument("--prefetch", action="store_true", help="download the pinned checkpoint to the volume")
    parser.add_argument("--run-smoke", action="store_true", help="two audited optimizer steps")
    parser.add_argument("--authorized-ceiling-usd", type=float, default=None)
    parser.add_argument("--receipt", type=Path, default=None)
    parser.add_argument("--gpu-seconds", type=float, default=1800)
    parser.add_argument("--prefetch-seconds", type=float, default=900)
    parser.add_argument("--attempt", type=int, default=1, help="Distinct per-run log/audit namespace")
    args = parser.parse_args()

    planned = plan(gpu_seconds=args.gpu_seconds, prefetch_seconds=args.prefetch_seconds)
    print(json.dumps(planned, indent=2, sort_keys=True))

    if args.account:
        print(json.dumps(account_summary(), indent=2, sort_keys=True))
        return 0
    if not (args.prefetch or args.run_smoke):
        return 0
    if args.receipt is None:
        parser.error("Refused: --receipt is required so the spend is recorded")

    payload = inputs(args.stage)
    phase = "prefetch" if args.prefetch else "smoke"
    bound = (planned["prefetch_phase"]["ceiling_usd"] if args.prefetch
             else planned["gpu_phase"]["ceiling_usd"])
    try:
        ceiling = require_ceiling(args.authorized_ceiling_usd, bound, f"the {phase} phase")
    except ValueError as exc:
        parser.error(str(exc))
    metadata = {"phase": phase, "attempt": args.attempt,
                "authorized_ceiling_usd": ceiling, "computed_bound_usd": bound,
                "rate_card": planned["rate_card"], "image": IMAGE, "model": MODEL,
                "model_revision": REVISION, "actual_cost_usd": None}
    app, prefetch_fn, smoke_fn = build_app(gpu_seconds=args.gpu_seconds,
                                          prefetch_seconds=args.prefetch_seconds)
    write_receipt(args.receipt, {**metadata, "status": "starting"})
    with modal.enable_output(), app.run():
        metadata["modal_app_id"] = app.app_id
        update_receipt(args.receipt, {**metadata, "status": "app_started"})
        try:
            result = (prefetch_fn.remote(metadata) if args.prefetch
                      else smoke_fn.remote(payload, metadata))
        except Exception as exc:
            update_receipt(args.receipt, {**metadata, "status": "failed",
                                          "failure_type": type(exc).__name__})
            raise
    # Cost is never inferred here: read it back with `--account` after the platform reports usage.
    result["actual_cost_usd"] = None
    result["cost_readback"] = "run --account after this receipt; the workspace API reports usage cost only"
    args.receipt.write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    if args.run_smoke and not result.get("training_integrity_verified"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
