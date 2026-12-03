"""Build the v2 SFT split: verified coding trajectories plus three-harness tool records."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from coding_eval.runner import SYSTEM_PROMPT, grade_task
from coding_eval.tasks import TASKS as EVAL_TASKS
from coding_eval.tools import execute, schemas as coding_schemas
from pilot.families import make_cases

from posttrain import v2_coding, v2_harness
from posttrain.common import Record, assistant_tool_turn, call, compact, digest, normalize, tool_schema, tool_turn, write_jsonl


def _run_command(repo: Path, arguments: dict, timeout: int = 30) -> dict:
    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip():
        return {"error": "command must be a non-empty string"}
    if not command.startswith("bash run.sh"):
        return {"error": "only `bash run.sh` is allowed in this task"}
    completed = subprocess.run(["bash", "run.sh"], cwd=repo, capture_output=True, text=True,
                               timeout=timeout, check=False,
                               env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return {"exit_code": completed.returncode,
            "stdout": completed.stdout[-4000:], "stderr": completed.stderr[-4000:]}


def _run_hidden(repo: Path, hidden: dict[str, str]) -> tuple[int, str]:
    for name, text in hidden.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (repo / "hidden_tests" / "__init__.py").write_text("", encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "hidden_tests", "-t", ".", "-v"],
        cwd=repo, capture_output=True, text=True, timeout=90, check=False,
        env={**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    return completed.returncode, (completed.stdout + completed.stderr)[-4000:]


def _coding_record(case: v2_coding.RepoCase, root: Path) -> Record:
    repo = root / case.id
    repo.mkdir(parents=True)
    for name, text in case.files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    pre = root / f"{case.id}-pre"
    shutil.copytree(repo, pre)
    pre_code, pre_out = _run_hidden(pre, case.hidden)
    if pre_code == 0:
        raise ValueError(f"{case.id}: hidden tests already pass before the repair")

    tools = coding_schemas()
    if case.kind == "cli":
        tools = tools + [tool_schema("run_command", "Run the project check command.",
                                     {"command": {"type": "string"}}, ["command"])]
    messages = [{"role": "system", "content": SYSTEM_PROMPT + " Keep reasoning under 50 words."},
                {"role": "user", "content": case.prompt}]
    step = 0

    def tool(name: str, arguments: dict, reasoning: str) -> dict:
        nonlocal step
        step += 1
        if name == "run_command":
            observation = _run_command(repo, arguments)
        else:
            outcome = execute(repo, name, arguments)
            observation = outcome.observation
        text = json.dumps(observation, sort_keys=True).replace(str(repo), "<repo>").replace(str(root), "<root>")
        clean = json.loads(text)
        turn = assistant_tool_turn([call(f"t{step:02d}", name, arguments)], "")
        turn["reasoning_content"] = reasoning
        messages.append(turn)
        messages.append(tool_turn(f"t{step:02d}", clean, name))
        return clean

    if case.kind == "cli":
        tool("read_file", {"path": "run.sh"}, "Read the check command before running it.")
        tool("read_file", {"path": "main.py"}, "Read the entry point that the command executes.")
        tool("run_command", {"command": "bash run.sh"}, "Run the command to capture the failing stderr.")
        for name, content in case.solution.items():
            parent = Path(name).parent
            if parent != Path(".") and not (repo / parent).is_dir():
                tool("make_dir", {"path": str(parent)}, "Create the directory the repair writes into.")
            tool("write_file", {"path": name, "content": content},
                 "Repair the failure without weakening the check.")
        tool("run_command", {"command": "bash run.sh"}, "Rerun the command and confirm the expected output.")
    else:
        tool("list_dir", {"path": "."}, "Inspect the repository layout first.")
        inspected = 0
        for name in case.files:
            if name.startswith("tests/") or name == "run.sh" or name.endswith(".json") or name.endswith(".csv"):
                continue
            if inspected >= 2 and case.kind == "multi":
                break
            tool("read_file", {"path": name}, "Read the failing module and its caller before editing.")
            inspected += 1
        for name, content in case.solution.items():
            parent = Path(name).parent
            if parent != Path(".") and not (repo / parent).is_dir():
                tool("make_dir", {"path": str(parent)}, "Create the directory the repair writes into.")
            tool("write_file", {"path": name, "content": content},
                 "Patch the boundary condition and keep the public contract.")
        tool("run_tests", {}, "Run the public tests to verify the repair.")

    tool("finish", {"summary": f"repaired {case.id}"}, "Finish with a one-line summary.")
    messages.append({"role": "assistant", "content": f"Repaired {case.id}; the checks pass.",
                     "reasoning_content": "The public check passes and the requested change is complete."})

    post = root / f"{case.id}-post"
    shutil.copytree(repo, post)
    post_code, post_out = _run_hidden(post, case.hidden)
    if post_code != 0:
        raise ValueError(f"{case.id}: solution does not pass hidden tests\n{post_out}")

    kind_tag = {"multi": "multi-file", "algorithmic": "algorithmic", "cli": "cli-recovery"}[case.kind]
    return Record(case.id, "coding", case.domain, messages, tools,
                  tags=(f"variant-{case.variant}", kind_tag, "reasoning-concise"))


def _disjoint(records: list[Record]) -> None:
    eval_prompts = [normalize(task.prompt) for task in EVAL_TASKS]
    eval_prompts += [normalize(case.prompt) for case in make_cases("dev")]
    ours = {}
    for record in records:
        user = next((m["content"] for m in record.messages if m.get("role") == "user"), "")
        text = normalize(user)
        if record.track == "coding" and text in ours:
            raise ValueError(f"{record.id}: normalized coding prompt duplication")
        ours.setdefault(text, record.id)
    eval_set = [set(text.split()) for text in eval_prompts]
    for text, record_id in ours.items():
        words = set(text.split())
        for other in eval_set:
            if words and other and len(words & other) / len(words | other) > 0.85:
                raise ValueError(f"{record_id}: near-duplicate of an eval prompt (Jaccard > 0.85)")


def _validate(records: list[Record]) -> None:
    for record in records:
        calls = []
        last_signature = None
        word_count = 0
        for message in record.messages:
            reasoning = message.get("reasoning_content")
            if reasoning:
                word_count += len(reasoning.split())
            if message.get("tool_calls"):
                function = message["tool_calls"][0]["function"]
                signature = (function["name"], compact(function["arguments"]))
                if signature == last_signature:
                    raise ValueError(f"{record.id}: consecutive repeated tool call (loop)")
                last_signature = signature
                calls.append(signature)
            if message.get("role") == "tool":
                value = json.loads(message["content"])
                if isinstance(value, dict) and "error" in value:
                    raise ValueError(f"{record.id}: positive record contains a tool error: {value['error']}")
        if word_count > 50 * max(1, len(calls)):
            raise ValueError(f"{record.id}: reasoning is too long ({word_count} words)")


def render(stage: Path) -> dict:
    if stage.exists():
        raise ValueError(f"refusing to reuse {stage}")
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        coding_records = [_coding_record(case, root) for case in v2_coding.cases()]
    tool_records = v2_harness.positives()
    _validate(coding_records + tool_records)
    _disjoint(coding_records + tool_records)

    coding_train = [r for r in coding_records if not r.id.rsplit("-", 1)[-1].isdigit()
                    or int(r.id.rsplit("-", 1)[-1]) % 6 != 0]
    coding_dev = [r for r in coding_records if r not in coding_train]
    tool_train = [r for r in tool_records if "variant-3" not in r.tags]
    tool_dev = [r for r in tool_records if "variant-3" in r.tags]
    train = coding_train + tool_train
    dev = coding_dev + tool_dev

    stage.mkdir(parents=True)
    write_jsonl(stage / "train.jsonl", train)
    write_jsonl(stage / "dev.jsonl", dev)
    receipt = {
        "schema": 2,
        "train": len(train), "dev": len(dev), "total": len(train) + len(dev),
        "by_track": {track: {"train": sum(1 for r in train if r.track == track),
                             "dev": sum(1 for r in dev if r.track == track)}
                     for track in ("coding", "tooluse", "agentic")},
        "by_kind": {kind: sum(1 for r in coding_records if kind in r.tags)
                    for kind in ("multi-file", "algorithmic", "cli-recovery")},
        "harnesses": {harness: sum(1 for r in tool_records if f"harness-{harness}" in r.tags)
                      for harness in v2_harness.HARNESSES},
        "train_sha256": digest(train), "dev_sha256": digest(dev),
        "train_file_sha256": hashlib.sha256((stage / "train.jsonl").read_bytes()).hexdigest(),
        "dev_file_sha256": hashlib.sha256((stage / "dev.jsonl").read_bytes()).hexdigest(),
        "split_rule": "coding variants divisible by 6 are dev; tool/agentic variant 3 is dev; harnesses stay together",
        "disjointness": "normalized exact uniqueness and Jaccard <= 0.85 against all 24 coding eval and 60 pilot dev prompts",
        "verification": "every coding case fails hidden tests before the repair and passes after; tool/agentic state machines verify final state",
        "positives": "no tool-error observation, no repeated tool call, concise reasoning; generated without a teacher model",
        "scope": "v2 synthetic oracle trajectories; no teacher API, no final split",
    }
    (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    receipt = render(args.stage)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
