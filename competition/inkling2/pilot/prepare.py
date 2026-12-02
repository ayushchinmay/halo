"""Render development-only inputs and prospective frozen-EP2 reference SFT configs."""

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath
import unicodedata

import yaml

from engineering.ep2_preflight import (
    HALO_COMMIT, IMAGE, MODEL, RECIPE, RECIPE_SHA256, REVISION, TARGET_MODULES, digest, json_line,
    load_recipe, validate_rendered_targets,
)
from pilot.families import FAMILIES, make_cases, reference, task_tools
from pilot.grade import Replay, grade

SEEDS = (42, 123, 456)
DECODE_SEEDS = (37, 107, 271)


def compact(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def normal_prompt(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def example(case) -> dict:
    answer, calls = reference(case)
    final = compact(answer)
    if not grade(case, final, calls)["success"]:
        raise ValueError(f"Reference failed independent grader: {case.id}")
    messages = [{"role": "user", "content": case.prompt}]
    replay = Replay(case)
    for i, call in enumerate(calls, 1):
        call_id = f"call-{i:02}"
        obs = replay.step(call)
        messages.extend([
            {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": call}]},
            {"role": "tool", "name": call["name"], "tool_call_id": call_id, "content": compact(obs)},
        ])
    messages.append({"role": "assistant", "content": final})
    return {"id": case.id, "family": case.family, "domain": case.domain, "messages": messages, "tools": task_tools(case)}


def public_dev(case) -> dict:
    return {"id": case.id, "family": case.family, "domain": case.domain,
            "messages": [{"role": "user", "content": case.prompt}], "tools": task_tools(case)}


def render(stage: Path, runtime_stage: PurePosixPath) -> dict:
    if not runtime_stage.is_absolute() or len(runtime_stage.parts) < 2 or ".." in runtime_stage.parts:
        raise ValueError("Choose a dedicated absolute POSIX runtime directory")
    base = load_recipe(RECIPE)
    datasets = {split: make_cases(split) for split in ("train", "dev")}
    if set(FAMILIES["train"]) & set(FAMILIES["dev"]):
        raise ValueError("Duplicate split family")
    all_cases = datasets["train"] + datasets["dev"]
    if len({c.id for c in all_cases}) != len(all_cases) or len({normal_prompt(c.prompt) for c in all_cases}) != len(all_cases):
        raise ValueError("Task ID or normalized prompt duplication")
    train_file, dev_file = "train-reference.jsonl", "dev-requests.jsonl"
    output = {
        train_file: b"".join(json_line(example(case)) for case in datasets["train"]),
        dev_file: b"".join(json_line(public_dev(case)) for case in datasets["dev"]),
    }
    for seed in SEEDS:
        config = dict(base, dataset=str(runtime_stage / train_file), tools_field="tools", output_dir=str(runtime_stage / f"reference-{seed}"),
                      max_length=512, max_steps=60, seed=seed, data_seed=seed, dataset_num_proc=1,
                      packing=False, padding_free=False, gradient_checkpointing_plan="off", save_strategy="steps",
                      save_steps=30, save_only_model=False, allow_optimizer_warm_restart=False, ignore_data_skip=False,
                      logging_nan_inf_filter=False, max_consecutive_nonfinite_steps=1, push_to_hub=False)
        output[f"reference-{seed}.yaml"] = yaml.safe_dump(config, sort_keys=False).encode("utf-8")
        validate_rendered_targets(output[f"reference-{seed}.yaml"])
    manifest = {
        "schema": 2, "pilot": "reference-sft-a2", "status": "staged-not-admitted",
        "objective": "first development screen of stock vs executable-reference SFT; no teacher data",
        "runtime_stage": str(runtime_stage), "train_source": "original procedural reference solutions, no API or third-party samples",
        "split_rule": "family/mechanism before rendering; exact normalized prompt uniqueness; no final access",
        "rows_by_family": {split: dict(Counter(c.family for c in cases)) for split, cases in datasets.items()},
        "model": MODEL, "model_revision": REVISION, "halo_commit": HALO_COMMIT, "training_image": IMAGE,
        "base_recipe_sha256_lf": RECIPE_SHA256, "training_seeds": SEEDS, "paired_decoding_seeds": DECODE_SEEDS,
        "attention_target_static_count": len(TARGET_MODULES),
        "stock": {"training": False, "engine_id": None, "metric": "paired success at a frozen development deadline"},
        "provenance": {f"pilot/{p.name}": digest(p.read_bytes().replace(b"\r\n", b"\n"))
                       for p in (Path(__file__), Path(__file__).with_name("families.py"), Path(__file__).with_name("grade.py"))},
        "sha256": {key: digest(value) for key, value in output.items()},
        "must_verify": ["credit-only compute admission and bounded execution", "two-step save/reload and local export gate",
                        "rendered chat template with valid assistant-only masks incl. actual tool rows",
                        "observed per-seed accepted data count, supervised token exposure, and measured step envelope",
                        "actual stock Hermes identity and outcome-blind development budgets and decision thresholds"],
        "limitations": "five development families, declarative maintenance unit tests, no final holdout, no measured scores",
    }
    stage.mkdir(parents=True, exist_ok=False)
    for key, value in output.items():
        (stage / key).write_bytes(value)
    (stage / "receipt.json").write_bytes(json_line(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--runtime-stage", type=PurePosixPath, required=True)
    args = parser.parse_args()
    receipt = render(args.stage, args.runtime_stage)
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
