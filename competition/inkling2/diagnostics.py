"""Materialize diagnostic tasks and grade a trusted fixture copy offline."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from fixtures import FIXTURES, Fixture


@dataclass(frozen=True)
class Score:
    passed: bool
    stage: str
    elapsed_seconds: float
    timed_out: bool = False


def create_workspace(task_id: str, path: Path) -> None:
    case = FIXTURES[task_id]
    path.mkdir(parents=True, exist_ok=False)
    for name, source in (("task.py", case.source), ("test_public.py", case.visible_tests),
                         ("TASK.txt", case.prompt + "\n")):
        (path / name).write_text(source, encoding="utf-8")


def run_check(path: Path, *args: str, timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-E", "-B", *args], cwd=path, text=True, capture_output=True,
        encoding="utf-8", errors="replace", timeout=timeout, check=False,
    )


def read_candidate(directory: Path, name: str) -> str:
    file = directory / name
    if file.is_symlink() or not file.is_file() or file.stat().st_size > 65536:
        raise ValueError(name)
    return file.read_text(encoding="utf-8")


def check_layout(case: Fixture, workspace: Path) -> tuple[str, str | None]:
    if workspace.is_symlink() or not workspace.is_dir():
        raise ValueError("workspace")
    allowed = {"task.py", "test_public.py", "TASK.txt", "__pycache__"}
    if case.requires_regression:
        allowed.add("test_regression.py")
    if {p.name for p in workspace.iterdir()} - allowed:
        raise ValueError("unexpected file")
    if read_candidate(workspace, "test_public.py") != case.visible_tests:
        raise ValueError("modified visible tests")
    if read_candidate(workspace, "TASK.txt") != case.prompt + "\n":
        raise ValueError("modified task description")
    candidate = read_candidate(workspace, "task.py")
    regression = read_candidate(workspace, "test_regression.py") if case.requires_regression else None
    return candidate, regression


def grade(task_id: str, workspace: Path, timeout: float = 5.0) -> Score:
    """Grade trusted local code. Grade untrusted edits only from an isolated worker."""
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    start = time.monotonic()
    case = FIXTURES[task_id]
    stage = "workspace_contract"
    try:
        candidate, regression = check_layout(case, workspace)
        with tempfile.TemporaryDirectory(prefix="inkling-grade-") as tmp:
            path = Path(tmp) / "candidate"
            create_workspace(task_id, path)
            (path / "task.py").write_text(candidate, encoding="utf-8")
            if regression is not None:
                (path / "test_regression.py").write_text(regression, encoding="utf-8")
            stage = "public_tests"
            if run_check(path, "-m", "unittest", "-q", "test_public", timeout=timeout).returncode:
                return Score(False, stage, time.monotonic() - start)
            stage = "independent_oracle"
            if run_check(path, "-c", case.oracle, timeout=timeout).returncode:
                return Score(False, stage, time.monotonic() - start)
            if regression is not None:
                stage = "regression_with_fix"
                result = run_check(path, "-m", "unittest", "-q", "test_regression", timeout=timeout)
                if result.returncode or "Ran 0 tests" in result.stderr:
                    return Score(False, stage, time.monotonic() - start)
                stage = "regression_without_fix"
                (path / "task.py").write_text(case.source, encoding="utf-8")
                result = run_check(path, "-m", "unittest", "-q", "test_regression", timeout=timeout)
                if result.returncode != 1 or "FAIL:" not in result.stderr or "ERROR:" in result.stderr:
                    return Score(False, stage, time.monotonic() - start)
    except subprocess.TimeoutExpired:
        return Score(False, stage, time.monotonic() - start, timed_out=True)
    except (OSError, ValueError):
        if stage != "workspace_contract":
            raise
        return Score(False, stage, time.monotonic() - start)
    return Score(True, "pass", time.monotonic() - start)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="List task IDs and diagnostic-only families")
    for action in ("create", "grade-trusted"):
        cmd = sub.add_parser(action)
        cmd.add_argument("task_id", choices=sorted(FIXTURES))
        cmd.add_argument("workspace", type=Path)
    args = parser.parse_args()
    if args.action == "list":
        print(json.dumps({name: item.family for name, item in FIXTURES.items()}, sort_keys=True))
        return 0
    if args.action == "create":
        create_workspace(args.task_id, args.workspace)
        return 0
    result = grade(args.task_id, args.workspace)
    print(json.dumps(asdict(result), sort_keys=True))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
