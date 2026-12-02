"""Render a pinned two-step Halo EP2 serialization smoke; never launch anything."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import yaml

RECIPE = Path(__file__).with_name("inkling2-mini-frozen-ep2-smoke.yaml")
RECIPE_SHA256 = "285dffbe0161e404a5d2bfab5231382ed482a7c5a0e6eec44853c425be74ac67"
HALO_COMMIT = "14a6ce3199ce22005bd683e8f60c67391637b4bc"
IMAGE = "public.ecr.aws/whitecircle/halo@sha256:828187917641e74394a435d907de31fb69a8d3d579dc8cf974fc009e16f4040c"
MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
CASES = ("blue", "copper", "elm", "linen", "maple", "sand", "silver", "violet")
DATASET = "serialization-only.jsonl"
CONFIG = "smoke.yaml"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj")
TARGET_PATTERN = rf".*language_model\.layers\.\d+\.self_attn\.({'|'.join(PROJECTIONS)})\.linear"
TARGET_MODULES = {
    f"model.language_model.layers.{i}.self_attn.{p}.linear"
    for i in range(24) for p in PROJECTIONS
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def json_line(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True) + "\n").encode("utf-8")


def load_recipe(recipe: Path) -> dict:
    source = recipe.read_bytes().replace(b"\r\n", b"\n")
    if digest(source) != RECIPE_SHA256:
        raise ValueError("EP2 recipe fingerprint mismatch (expected the captured file, LF-normalized)")
    return yaml.safe_load(source)


def validate_rendered_targets(config_bytes: bytes) -> None:
    pattern = yaml.safe_load(config_bytes)["lora_target_modules"]
    if pattern != TARGET_PATTERN or not all(re.fullmatch(pattern, key) for key in TARGET_MODULES):
        raise ValueError("Rendered LoRA regex does not preserve the Mini attention target contract")


def render(recipe: Path, stage: Path, runtime_stage: PurePosixPath) -> dict:
    if not runtime_stage.is_absolute() or len(runtime_stage.parts) < 2 or ".." in runtime_stage.parts:
        raise ValueError("runtime stage must be a dedicated absolute POSIX path")
    config = load_recipe(recipe)
    rows = b"".join(
        json_line({"messages": [
            {"role": "user", "content": f"Return just the text in brackets: [{word}]"},
            {"role": "assistant", "content": word},
        ]}) for word in CASES
    )
    config.update({
        "dataset": [str(runtime_stage / DATASET)],
        "output_dir": str(runtime_stage / "continuous"),
        "dataset_num_proc": 1,
        "test_size": 0.25,
        "packing": False,
        "padding_free": False,
        "max_length": 512,
        "gradient_checkpointing_plan": "off",
        "save_only_model": False,
        "allow_optimizer_warm_restart": False,
        "ignore_data_skip": False,
        "logging_nan_inf_filter": False,
        "max_consecutive_nonfinite_steps": 1,
        "push_to_hub": False,
    })
    config_bytes = yaml.safe_dump(config, sort_keys=False).encode("utf-8")
    validate_rendered_targets(config_bytes)
    receipt = {
        "schema": 2,
        "scope": "static-only; no training, checkpoint, or deployment result",
        "halo_commit": HALO_COMMIT,
        "training_image": IMAGE,
        "model": MODEL,
        "model_revision": REVISION,
        "recipe_sha256_lf": RECIPE_SHA256,
        "attention_target_static_count": len(TARGET_MODULES),
        "dataset_role": "original serialization-only synthetic rows; never a train/dev/test family",
        "rows": len(CASES),
        "runtime_stage": str(runtime_stage),
        "sha256": {CONFIG: digest(config_bytes), DATASET: digest(rows)},
    }
    stage.mkdir(parents=True, exist_ok=False)
    (stage / CONFIG).write_bytes(config_bytes)
    (stage / DATASET).write_bytes(rows)
    (stage / "receipt.json").write_bytes(json_line(receipt))
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=RECIPE)
    parser.add_argument("--stage", type=Path, required=True, help="New local preview directory")
    parser.add_argument("--runtime-stage", type=PurePosixPath, required=True, help="Mount path inside the Halo image")
    args = parser.parse_args()
    try:
        receipt = render(args.recipe, args.stage, args.runtime_stage)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"EP2 render refused: {exc}\n")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
