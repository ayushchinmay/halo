"""Step 1 stock baseline: serve Inkling-2-Mini on one B200 and score both panels.

The allocation is a single function: vLLM loads the pinned checkpoint from the existing
`halo-mini-ep2-smoke` volume, the 60-case development panel runs, then the 24-task
executable coding suite runs against the same server. One receipt records the app id,
both exit codes, and the exact bound that authorized the spend.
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

os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

SERVING_IMAGE = "vllm/vllm-openai:inkling-2-mini"
VOLUME = "halo-mini-ep2-smoke"
MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
RUNTIME_ROOT = "/mnt/halo/step1-baseline"
PANEL_SECONDS = 2100
CODING_SECONDS = 1500
SERVER_READY_SECONDS = 900

RATES = {"b200_gpu_second": 0.002081, "cpu_core_second": 0.0000131, "gib_second": 0.00000222}
RATE_CARD_SOURCE = "https://modal.com/pricing"
RATE_CARD_DATE = "2026-12-02"

HERE = Path(__file__).resolve().parent
REPO_ING = HERE.parent

PILOT_FILES = ("families.py", "grade.py", "prepare.py",
               "probe_stock_endpoint.py", "run_panel.py")
SUPPORT_FILES = {
    "audit_stock_release.py": REPO_ING / "audit_stock_release.py",
    "engineering/__init__.py": None,
    "engineering/ep2_preflight.py": REPO_ING / "engineering/ep2_preflight.py",
}


def rate_card_cost(*, gpus: int, cpu_cores: float, gib: float, seconds: float) -> float:
    if min(gpus, cpu_cores, gib) < 0 or seconds <= 0:
        raise ValueError("rates need non-negative resources and a positive duration")
    return seconds * (gpus * RATES["b200_gpu_second"] + cpu_cores * RATES["cpu_core_second"]
                      + gib * RATES["gib_second"])


def bound(*, gpu_seconds: float) -> dict:
    total = rate_card_cost(gpus=1, cpu_cores=8, gib=64, seconds=gpu_seconds)
    return {"gpu": "B200:1", "cpu_cores": 8, "memory_mib": 65536,
            "function_timeout_seconds": gpu_seconds,
            "panel_seconds": PANEL_SECONDS, "coding_seconds": CODING_SECONDS,
            "server_ready_seconds": SERVER_READY_SECONDS,
            "ceiling_usd": round(total, 4),
            "rate_card": {**RATES, "source": RATE_CARD_SOURCE, "read_on": RATE_CARD_DATE},
            "excluded": "volume storage above the included 1 TiB, image egress, taxes"}


def require_ceiling(stated: float | None, computed: float) -> float:
    if stated is None:
        raise ValueError("Refused: no --authorized-ceiling-usd, so no spend is authorized")
    if isinstance(stated, bool) or not isinstance(stated, (int, float)) or not math.isfinite(stated):
        raise ValueError("Refused: --authorized-ceiling-usd must be a finite number")
    if stated < computed:
        raise ValueError(f"Refused: ceiling ${stated:.2f} does not cover the bound ${computed:.2f}")
    return stated


def payload() -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for name in PILOT_FILES:
        files[f"pilot/{name}"] = (REPO_ING / "pilot" / name).read_bytes()
    for name, source in SUPPORT_FILES.items():
        files[name] = b"" if source is None else source.read_bytes()
    for path in sorted((REPO_ING / "coding_eval").glob("*.py")):
        files[f"coding_eval/{path.name}"] = path.read_bytes()
    if not files:
        raise ValueError("payload is empty")
    return files


def build_app(*, gpu_seconds: float):
    app = modal.App("halo-mini-stock-baseline")
    # The vLLM image has python3 but no `python`, and it lacks Modal's runtime dependencies.
    # Modal normally mounts those at /__modal/deps, but this image's PYTHONPATH/pth handling
    # does not expose the mount. Install the pinned client wheels into an isolated target and
    # append it after site-packages, so vLLM's own (newer) typing_extensions still wins.
    image = (modal.Image.from_registry(SERVING_IMAGE)
             .run_commands(
                 "python3 -m pip install --no-cache-dir --target /opt/modal_deps modal==1.3.1",
                 "SITE=$(python3 -c 'import site; print(site.getsitepackages()[0])'); "
                 "printf '/opt/modal_deps\\n' > \"$SITE/modal_runtime_deps.pth\"",
                 "ln -sf /usr/bin/python3 /usr/local/bin/python",
             )
             .entrypoint([]).env({
        "HF_HOME": "/mnt/halo/hf",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "TMPDIR": "/mnt/halo/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        # Modal's runtime deps are in /opt/modal_deps via the appended .pth; the image's
        # vLLM patch path must stay first.
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }))
    volume = modal.Volume.from_name(VOLUME, version=2, create_if_missing=False)

    @app.function(image=image, gpu="B200", cpu=(8, 8), memory=(65536, 65536),
                  volumes={"/mnt/halo": volume}, timeout=int(gpu_seconds),
                  startup_timeout=1800, retries=0, max_containers=1, min_containers=0,
                  buffer_containers=0, single_use_containers=True, serialized=True,
                  include_source=False)
    def run_baseline(files: dict, metadata: dict) -> dict:
        import json as _json
        import os as _os
        import shutil
        import subprocess
        import sys as _sys
        import time
        import urllib.request
        from pathlib import Path as _Path

        started = time.monotonic()
        run_dir = _Path(RUNTIME_ROOT) / metadata["run_id"]
        run_dir.mkdir(parents=True, exist_ok=False)
        for name, content in files.items():
            path = run_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        for name, content in files.items():
            if hashlib.sha256((run_dir / name).read_bytes()).digest() != hashlib.sha256(content).digest():
                raise ValueError(f"staged file differs from payload: {name}")

        for directory in ("hf", "hf/datasets", "tmp"):
            (_Path("/mnt/halo") / directory).mkdir(parents=True, exist_ok=True)

        environment = {**_os.environ, "PYTHONPATH": ":".join(
            part for part in (str(run_dir), _os.environ.get("PYTHONPATH", "")) if part)}
        server_log = run_dir / "vllm-server.log"
        log_handle = server_log.open("x")
        server = subprocess.Popen(
            ["vllm", "serve", MODEL, "--revision", REVISION, "--port", "8000",
             "--tensor-parallel-size", "1",
             "--moe-backend", "triton",
             "--enable-prefix-caching", "--enable-auto-tool-choice",
             "--tool-call-parser", "inkling", "--reasoning-parser", "inkling",
             "--gpu-memory-utilization", "0.85"],
            cwd=run_dir, env=environment, stdout=log_handle, stderr=subprocess.STDOUT,
        )
        ready_started = time.monotonic()
        ready = False
        server_error = None
        try:
            while time.monotonic() - ready_started < SERVER_READY_SECONDS:
                if server.poll() is not None:
                    server_error = f"vllm exited with {server.returncode}"
                    break
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5) as response:
                        data = _json.loads(response.read(1_048_576).decode("utf-8"))
                    ids = [row.get("id") for row in data.get("data", []) if isinstance(row, dict)]
                    if ids.count(MODEL) == 1:
                        ready = True
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(5)
        finally:
            pass

        receipt = {**metadata, "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                   "server_ready_seconds": round(time.monotonic() - ready_started, 3),
                   "server_ready": ready, "server_error": server_error,
                   "panel_exit_code": None, "coding_exit_code": None,
                   "actual_cost_usd": None}
        if ready:
            panel_episodes = run_dir / "panel-episodes.jsonl"
            panel_rows = run_dir / "panel-rows.json"
            panel = subprocess.run(
                [_sys.executable, "-B", "-m", "pilot.run_panel",
                 "--endpoint", "http://127.0.0.1:8000/v1", "--model", MODEL, "--arm", "stock",
                 "--seed", "37", "--episodes", str(panel_episodes), "--rows", str(panel_rows),
                 "--deadline", "90", "--max-turns", "6", "--timeout", str(PANEL_SECONDS)],
                cwd=run_dir, env=environment, capture_output=True, text=True,
                timeout=PANEL_SECONDS + 60, check=False,
            )
            receipt["panel_exit_code"] = panel.returncode
            receipt["panel_stdout_tail"] = panel.stdout[-4000:]
            receipt["panel_stderr_tail"] = panel.stderr[-4000:]
            if panel.returncode == 0 and panel_rows.is_file():
                try:
                    receipt["panel_summary"] = _json.loads(panel.stdout)
                except ValueError:
                    receipt["panel_summary"] = {"error": "panel stdout was not a single JSON object"}

            coding_output = run_dir / "coding.json"
            coding_episodes = run_dir / "coding-episodes.jsonl"
            coding = subprocess.run(
                [_sys.executable, "-B", "-m", "coding_eval.runner",
                 "--endpoint", "http://127.0.0.1:8000/v1", "--model", MODEL,
                 "--work", str(run_dir / "coding-work"), "--output", str(coding_output),
                 "--episodes", str(coding_episodes), "--seed", "37",
                 "--deadline", "120", "--timeout", str(CODING_SECONDS)],
                cwd=run_dir, env=environment, capture_output=True, text=True,
                timeout=CODING_SECONDS + 60, check=False,
            )
            receipt["coding_exit_code"] = coding.returncode
            receipt["coding_stdout_tail"] = coding.stdout[-4000:]
            receipt["coding_stderr_tail"] = coding.stderr[-4000:]
            if coding.returncode == 0 and coding_output.is_file():
                receipt["coding_summary"] = _json.loads(coding_output.read_text())["summary"]

        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait(timeout=30)
        receipt["server_exit_code"] = server.returncode
        log_handle.close()
        try:
            receipt["server_log_tail"] = server_log.read_text(errors="replace")[-6000:]
        except OSError:
            receipt["server_log_tail"] = ""
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        (run_dir / "receipt.json").write_text(_json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        volume.commit()
        return receipt

    return app, run_baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--plan", action="store_true", help="print the bound and payload; no allocation")
    parser.add_argument("--authorized-ceiling-usd", type=float)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--gpu-seconds", type=float, default=4500)
    parser.add_argument("--run-id", default=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    args = parser.parse_args()

    planned = bound(gpu_seconds=args.gpu_seconds)
    if args.plan:
        files = payload()
        print(json.dumps({"plan": planned,
                          "files": {name: len(data) for name, data in sorted(files.items())},
                          "payload_sha256": {name: hashlib.sha256(data).hexdigest()
                                             for name, data in sorted(files.items())}},
                         indent=2, sort_keys=True))
        return 0
    if not args.run:
        parser.error("pass --run or --plan")
    if args.receipt is None:
        parser.error("--receipt is required so the spend is recorded")
    if args.receipt.exists():
        parser.error(f"refusing to overwrite receipt {args.receipt}")
    try:
        ceiling = require_ceiling(args.authorized_ceiling_usd, planned["ceiling_usd"])
    except ValueError as exc:
        parser.error(str(exc))

    files = payload()
    metadata = {"phase": "stock-baseline", "run_id": args.run_id,
                "authorized_ceiling_usd": ceiling, "cost_bound": planned,
                "image": SERVING_IMAGE,
                "image_note": ("ECR halo:vllm-0.1.dev25249 is built from vLLM's inkling-2-small "
                               "base (transformers 5.22.2) and rejects Mini's inkling2_loop config; "
                               "vLLM's official inkling-2-mini image is used instead. The modelopt "
                               "quantization is auto-detected, so --quantization inkling2 is omitted."),
                "model": MODEL, "model_revision": REVISION,
                "volume": VOLUME,
                "scope": "stock model, 60-case dev panel + 24-task coding suite; no training"}
    metadata["payload_sha256"] = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps({**metadata, "status": "authorized"}, indent=2) + "\n")

    app, run_baseline = build_app(gpu_seconds=args.gpu_seconds)
    with modal.enable_output(), app.run():
        metadata["modal_app_id"] = app.app_id
        args.receipt.write_text(json.dumps({**metadata, "status": "app_started"}, indent=2) + "\n")
        result = run_baseline.remote(files, metadata)
    result["modal_app_id"] = app.app_id
    result["actual_cost_usd"] = None
    result["cost_readback"] = "read the workspace usage report after the app; the SDK exposes usage cost only"
    args.receipt.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if (result.get("panel_exit_code") == 0 and result.get("coding_exit_code") == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
