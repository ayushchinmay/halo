"""One command that scores a served model on the panel and the coding suite."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="http://127.0.0.1:<port>/v1")
    parser.add_argument("--model", required=True, help="served model ID")
    parser.add_argument("--stage", type=Path, required=True, help="new output directory")
    parser.add_argument("--arm", default="challenger", choices=("stock", "challenger"))
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--panel-timeout", type=int, default=2100)
    parser.add_argument("--coding-timeout", type=int, default=1500)
    parser.add_argument("--repo-timeout", type=int, default=1200)
    args = parser.parse_args()

    if args.stage.exists():
        parser.error(f"refusing to reuse {args.stage}")
    args.stage.mkdir(parents=True)

    panel = subprocess.run(
        [sys.executable, "-B", "-m", "pilot.run_panel",
         "--endpoint", args.endpoint, "--model", args.model, "--arm", args.arm,
         "--seed", str(args.seed), "--episodes", str(args.stage / "panel-episodes.jsonl"),
         "--rows", str(args.stage / "panel-rows.json"), "--deadline", "90",
         "--max-turns", "6", "--timeout", str(args.panel_timeout)],
        capture_output=True, text=True, check=False, cwd=ROOT, env=ENV,
    )
    coding = subprocess.run(
        [sys.executable, "-B", "-m", "coding_eval.runner",
         "--endpoint", args.endpoint, "--model", args.model,
         "--work", str(args.stage / "coding-work"), "--output", str(args.stage / "coding.json"),
         "--episodes", str(args.stage / "coding-episodes.jsonl"),
         "--seed", str(args.seed), "--deadline", "120", "--timeout", str(args.coding_timeout)],
        capture_output=True, text=True, check=False, cwd=ROOT, env=ENV,
    )
    repo = subprocess.run(
        [sys.executable, "-B", "eval/repo_suite.py",
         "--endpoint", args.endpoint, "--model", args.model,
         "--output", str(args.stage / "repo.json"), "--limit", "50", "--timeout", "180"],
        capture_output=True, text=True, check=False, cwd=ROOT, env=ENV,
        timeout=args.repo_timeout,
    )
    summary = {
        "seed": args.seed,
        "panel_exit_code": panel.returncode,
        "coding_exit_code": coding.returncode,
        "repo_exit_code": repo.returncode,
        "panel": json.loads(panel.stdout) if panel.returncode == 0 else panel.stderr[-2000:],
        "coding": (json.loads((args.stage / "coding.json").read_text())["summary"]
                   if coding.returncode == 0 and (args.stage / "coding.json").is_file()
                   else coding.stderr[-2000:]),
        "repo": (json.loads((args.stage / "repo.json").read_text())
                 if repo.returncode == 0 and (args.stage / "repo.json").is_file()
                 else repo.stderr[-2000:]),
    }
    (args.stage / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if panel.returncode == 0 and coding.returncode == 0 and repo.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
