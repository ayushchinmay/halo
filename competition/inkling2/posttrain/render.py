"""Render and verify the coding, tool-use and agentic post-training splits."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

from coding_eval.runner import SYSTEM_PROMPT, grade_task
from coding_eval.tasks import TASKS as EVAL_TASKS
from coding_eval.tools import execute, schemas as coding_schemas
from pilot.families import make_cases

from posttrain import agentic, coding, tooluse
from posttrain.common import Record, assistant_tool_turn, call, compact, digest, normalize, tool_turn, write_jsonl


def _coding_record(case: coding.CodingCase, repo_root: Path) -> Record:
    repo = repo_root / case.id
    repo.mkdir(parents=True)
    for name, content in case.files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    initial = grade_task(case, repo, repo_root / f"{case.id}-pre")
    if initial["hidden_pass"]:
        raise ValueError(f"{case.id}: hidden tests already pass before the repair")

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": case.prompt}]
    step = 0

    def tool(name: str, arguments: dict) -> dict:
        nonlocal step
        step += 1
        observation = execute(repo, name, arguments)
        # The unittest output names the temporary repo and interpreter. Replace both so the
        # rendered dataset is byte-deterministic and carries no generation-machine paths.
        text = json.dumps(observation.observation, sort_keys=True).replace(str(repo), "<repo>")
        text = text.replace(str(repo_root), "<repo_root>").replace(sys.executable, "<python>")
        clean = json.loads(text)
        messages.append(assistant_tool_turn([call(f"t{step:02d}", name, arguments)]))
        messages.append(tool_turn(f"t{step:02d}", clean, name))
        return clean

    if case.variant % 4 == 0:
        tool("read_file", {"path": f"src/{case.id}.py"})  # deliberate miss, recovered below
    tool("read_file", {"path": next(iter(case.files))})
    for name, content in case.solution.items():
        parent = Path(name).parent
        if parent != Path(".") and not (repo / parent).is_dir():
            tool("make_dir", {"path": str(parent)})
        tool("write_file", {"path": name, "content": content})
    tool("run_tests", {})
    tool("finish", {"summary": f"fixed {case.id}"})

    graded = grade_task(case, repo, repo_root / f"{case.id}-grade")
    if not graded["hidden_pass"]:
        raise ValueError(f"{case.id}: solution does not pass hidden tests\n{graded['hidden_output']}")

    return Record(case.id, "coding", case.domain, messages, coding_schemas(),
                  tags=(f"variant-{case.variant}", "tool-recovery"))


def _disjoint(records: list[Record]) -> None:
    eval_prompts = [normalize(task.prompt) for task in EVAL_TASKS]
    eval_prompts += [normalize(case.prompt) for case in make_cases("dev")]
    ours = [(record.id, normalize(record.messages[1]["content"] if record.track == "coding"
                                   else record.messages[0]["content"])) for record in records]
    if len({text for _, text in ours}) != len(ours):
        raise ValueError("normalized training prompt duplication")
    eval_set = [set(text.split()) for text in eval_prompts]
    for record_id, text in ours:
        words = set(text.split())
        for other in eval_set:
            if words and other and len(words & other) / len(words | other) > 0.85:
                raise ValueError(f"{record_id}: near-duplicate of an eval prompt (Jaccard > 0.85)")


def render(stage: Path) -> dict:
    if stage.exists():
        raise ValueError(f"refusing to reuse {stage}")
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        coding_records = [_coding_record(case, root) for case in coding.cases()]
        tool_records = [tooluse.execute(scenario) for scenario in tooluse.cases()]
        agent_records = agentic.records()

    train = [r for r in coding_records if not r.id.endswith("-3")]
    dev = [r for r in coding_records if r.id.endswith("-3")]
    train += [r for r in tool_records if not r.id.endswith("-3")]
    dev += [r for r in tool_records if r.id.endswith("-3")]
    train += [r for r in agent_records if not r.id.endswith("-3")]
    dev += [r for r in agent_records if r.id.endswith("-3")]
    _disjoint(train + dev)

    stage.mkdir(parents=True)
    write_jsonl(stage / "train.jsonl", train)
    write_jsonl(stage / "dev.jsonl", dev)
    receipt = {
        "schema": 1,
        "train": len(train), "dev": len(dev),
        "by_track": {track: {"train": sum(1 for r in train if r.track == track),
                             "dev": sum(1 for r in dev if r.track == track)}
                     for track in ("coding", "tooluse", "agentic")},
        "train_sha256": digest(train), "dev_sha256": digest(dev),
        "train_file_sha256": hashlib.sha256((stage / "train.jsonl").read_bytes()).hexdigest(),
        "dev_file_sha256": hashlib.sha256((stage / "dev.jsonl").read_bytes()).hexdigest(),
        "split_rule": "variant 3 is dev; variants 0-2 are train; no eval or pilot prompt is reused",
        "disjointness": "normalized exact uniqueness and Jaccard <= 0.85 against all 24 coding eval and 60 pilot dev prompts",
        "scope": "synthetic oracle trajectories for SFT; no teacher API, no final split",
    }
    (stage / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="render and verify, then keep the stage")
    args = parser.parse_args()
    receipt = render(args.stage)
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
