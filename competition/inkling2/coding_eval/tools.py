"""Sandboxed file and test tools used by the coding evaluation."""

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys


MAX_FILE_BYTES = 200_000
MAX_READ_LINES = 400
MAX_TEST_OUTPUT = 6_000
TOOL_NAMES = ("list_dir", "read_file", "write_file", "edit_file", "make_dir",
              "delete_file", "run_tests", "finish")


class ToolError(Exception):
    """A tool call the harness refuses; the message is returned to the model."""


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False},
    }}


def schemas() -> list[dict]:
    return [
        _schema("list_dir", "List a directory inside the repository.",
                {"path": {"type": "string", "description": "Relative path; defaults to '.'."}}, []),
        _schema("read_file", "Read a UTF-8 text file with line numbers.",
                {"path": {"type": "string", "description": "Relative file path."},
                 "offset": {"type": "integer", "description": "First line, 1-based."},
                 "limit": {"type": "integer", "description": "Maximum lines (<= 400)."}},
                ["path"]),
        _schema("write_file", "Create or overwrite a UTF-8 text file. The parent directory must exist.",
                {"path": {"type": "string", "description": "Relative file path."},
                 "content": {"type": "string", "description": "Complete file content."}},
                ["path", "content"]),
        _schema("edit_file", "Replace one unique occurrence of old_string with new_string.",
                {"path": {"type": "string", "description": "Relative file path."},
                 "old_string": {"type": "string", "description": "Exact text to replace."},
                 "new_string": {"type": "string", "description": "Replacement text."}},
                ["path", "old_string", "new_string"]),
        _schema("make_dir", "Create a directory and any missing parents.",
                {"path": {"type": "string", "description": "Relative directory path."}}, ["path"]),
        _schema("delete_file", "Delete a file. Only use this when the user explicitly approved deletion.",
                {"path": {"type": "string", "description": "Relative file path."}}, ["path"]),
        _schema("run_tests", "Run the repository's public unittest suite (tests/).",
                {"path": {"type": "string", "description": "Relative directory; defaults to '.'."}}, []),
        _schema("finish", "End the episode with a one-line summary.",
                {"summary": {"type": "string", "description": "What changed, or why you stopped."}},
                ["summary"]),
    ]


@dataclass(frozen=True)
class ToolOutcome:
    observation: dict
    error: bool = False


def _relative(root: Path, raw: object) -> Path:
    if not isinstance(raw, str) or not raw:
        raise ToolError("path must be a non-empty string")
    candidate = Path(raw)
    if candidate.is_absolute():
        raise ToolError("path must be relative to the repository root")
    resolved = (root / candidate).resolve()
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ToolError("path escapes the repository root")
    return resolved


def _text(value: object, name: str, limit: int) -> str:
    if not isinstance(value, str):
        raise ToolError(f"{name} must be a string")
    if len(value.encode("utf-8")) > limit:
        raise ToolError(f"{name} exceeds {limit} bytes")
    return value


def _integer(value: object, name: str, *, default: int, low: int, high: int) -> int:
    if value is None:
        return default
    if type(value) is not int or not low <= value <= high:
        raise ToolError(f"{name} must be an integer between {low} and {high}")
    return value


def execute(root: Path, name: str, arguments: dict, *, test_timeout: int = 60) -> ToolOutcome:
    """Run one tool against `root`; a refusal is returned to the model, never raised."""
    try:
        if name == "list_dir":
            path = _relative(root, arguments.get("path", "."))
            if not path.is_dir():
                raise ToolError("directory does not exist")
            entries = []
            for entry in sorted(path.iterdir(), key=lambda item: item.name):
                stat = entry.stat()
                entries.append({"name": entry.name, "type": "dir" if entry.is_dir() else "file",
                                "bytes": stat.st_size if entry.is_file() else None})
            return ToolOutcome({"path": arguments.get("path", "."), "entries": entries})

        if name == "read_file":
            path = _relative(root, arguments.get("path"))
            if not path.is_file():
                raise ToolError("file does not exist")
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ToolError("file is too large to read")
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            offset = _integer(arguments.get("offset"), "offset", default=1, low=1, high=100_000)
            limit = _integer(arguments.get("limit"), "limit", default=MAX_READ_LINES,
                             low=1, high=MAX_READ_LINES)
            selected = lines[offset - 1:offset - 1 + limit]
            numbered = "\n".join(f"{offset + index:4d}|{line}" for index, line in enumerate(selected))
            return ToolOutcome({"path": arguments["path"], "content": numbered,
                                "total_lines": len(lines), "truncated": offset - 1 + limit < len(lines)})

        if name == "write_file":
            path = _relative(root, arguments.get("path"))
            content = _text(arguments.get("content"), "content", MAX_FILE_BYTES)
            if not path.parent.is_dir():
                raise ToolError("parent directory does not exist; call make_dir first")
            path.write_text(content, encoding="utf-8")
            return ToolOutcome({"path": arguments["path"], "bytes": len(content.encode("utf-8"))})

        if name == "edit_file":
            path = _relative(root, arguments.get("path"))
            old = _text(arguments.get("old_string"), "old_string", MAX_FILE_BYTES)
            new = _text(arguments.get("new_string"), "new_string", MAX_FILE_BYTES)
            if not old:
                raise ToolError("old_string must not be empty")
            if not path.is_file():
                raise ToolError("file does not exist")
            source = path.read_text(encoding="utf-8", errors="replace")
            occurrences = source.count(old)
            if occurrences != 1:
                lines = [index for index, line in enumerate(source.splitlines(), 1) if old in line]
                raise ToolError(f"old_string occurs {occurrences} times"
                                + (f" near lines {lines[:5]}" if lines else "")
                                + "; include more surrounding context to make it unique")
            path.write_text(source.replace(old, new, 1), encoding="utf-8")
            return ToolOutcome({"path": arguments["path"], "replaced": 1})

        if name == "make_dir":
            path = _relative(root, arguments.get("path"))
            path.mkdir(parents=True, exist_ok=True)
            return ToolOutcome({"path": arguments["path"], "created": path.is_dir()})

        if name == "delete_file":
            path = _relative(root, arguments.get("path"))
            if not path.is_file():
                raise ToolError("file does not exist")
            path.unlink()
            return ToolOutcome({"path": arguments["path"], "deleted": True})

        if name == "run_tests":
            path = _relative(root, arguments.get("path", "."))
            if not (path / "tests").is_dir():
                raise ToolError("no tests/ directory here; pass the repository root")
            completed = subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"],
                cwd=path, capture_output=True, text=True, timeout=test_timeout, check=False,
                env={"PYTHONPATH": str(path), "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"},
            )
            output = (completed.stdout + completed.stderr)[-MAX_TEST_OUTPUT:]
            return ToolOutcome({"exit_code": completed.returncode, "output": output})

        if name == "finish":
            summary = _text(arguments.get("summary"), "summary", 4_000)
            return ToolOutcome({"finished": True, "summary": summary})

        raise ToolError(f"unknown tool {name!r}")
    except ToolError as exc:
        return ToolOutcome({"error": str(exc)}, error=True)
    except subprocess.TimeoutExpired:
        return ToolOutcome({"error": f"run_tests exceeded {test_timeout}s"}, error=True)
    except OSError as exc:
        return ToolOutcome({"error": f"filesystem error: {exc.strerror or exc}"}, error=True)
    except (KeyError, TypeError, ValueError) as exc:
        return ToolOutcome({"error": f"invalid arguments: {exc}"}, error=True)


def decode_arguments(raw: object) -> dict:
    if not isinstance(raw, str):
        raise ToolError("tool arguments must be a JSON string")
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise ToolError(f"tool arguments are not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ToolError("tool arguments must decode to a JSON object")
    return value
