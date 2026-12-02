"""Audit the pinned llama.cpp Mini name map without loading model weights."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

REVISION = "5917b39ff7b58a808eced9d5c3d63b06f57d6972"
INPUTS = {
    "constants.py": "3e637e339284da81df558c83b9aa4efb9ca3106cf983da15da67766a5d9118db",
    "tensor_mapping.py": "2556159a10103798e0eb8ff043a37fed657d2efc188754433e8ce457303fbf6f",
    "inkling2.py": "cd603283de855895f9ba78d768fb5b33f2d6036bd6af3d5f5e2f0b08a2789697",
    "convert_lora_to_gguf.py": "9d278b02b1a7a848372f893015c078d150b5c0590859310c1a133440e772ff95",
    "hf-index-pinned.json": "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838",
}
ATTENTION = {
    "q_proj": ("wq_du", "attn_q"),
    "k_proj": ("wk_dv", "attn_k"),
    "v_proj": ("wv_dv", "attn_v"),
    "relative_position_bias": ("wr_du", "attn_rel"),
    "o_proj": ("wo_ud", "attn_output"),
}


def load_exact(directory: Path, name: str) -> bytes:
    with (directory / name).open("rb") as stream:
        payload = stream.read(1 << 20)
    if hashlib.sha256(payload).hexdigest() != INPUTS[name]:
        raise ValueError(f"Input fingerprint mismatch: {name}")
    return payload


def run(directory: Path) -> dict:
    files = {name: load_exact(directory, name) for name in INPUTS}
    # Execute only the two hash-pinned stdlib mapping modules. The converter and
    # model implementation are reviewed as source, not imported or run.
    package = "_halo_pinned_gguf"
    qualified = {stem: f"{package}.{stem}" for stem in ("constants", "tensor_mapping")}
    if set(qualified.values()) & sys.modules.keys():
        raise ValueError("Name-map module collision")
    modules = {}
    try:
        for stem, key in qualified.items():
            module = ModuleType(key)
            module.__package__ = package
            sys.modules[key] = modules[stem] = module
            exec(compile(files[f"{stem}.py"], f"{stem}.py", "exec"), vars(module))
        name_map = modules["tensor_mapping"].TensorNameMap(modules["constants"].MODEL_ARCH.INKLING2_LOOP, 24)
        weight_map = json.loads(files["hf-index-pinned.json"])["weight_map"]
        direct, unmapped, alias = [], [], []
        for layer in range(24):
            for projection, (stored, target) in ATTENTION.items():
                output = f"blk.{layer}.{target}.weight"
                source_key = f"model.llm.layers.{layer}.attn.{stored}.weight"
                if source_key not in weight_map or name_map.get_name(source_key.replace("model.llm.", "model."), (".weight",)) != output:
                    raise ValueError(f"Release weight does not map to expected slot: {source_key}")
                # The reviewed converter strips base_model.model., the LoRA A/B
                # suffix and .linear.; Inkling2 normalizes the language tower.
                key = f"model.layers.{layer}.self_attn.{projection}.weight"
                mapped = name_map.get_name(key, (".weight",))
                if mapped == output:
                    direct.append(key)
                elif mapped is None and projection == "relative_position_bias":
                    unmapped.append(key)
                    candidate = f"model.layers.{layer}.self_attn.r_proj.weight"
                    if name_map.get_name(candidate, (".weight",)) != output:
                        raise ValueError(f"Candidate alias maps to the wrong tensor: {candidate}")
                    alias.append(output)
                else:
                    raise ValueError(f"Unexpected mapping for {key}: {mapped}")
    finally:
        for key in qualified.values():
            sys.modules.pop(key, None)
    if (len(direct), len(unmapped), len(set(alias))) != (96, 24, 24):
        raise ValueError("Name audit no longer reproduces the expected layout")
    return {"revision": REVISION, "scope": "actual name-table lookup only, no adapter or model conversion",
            "release_slots_checked": 120, "direct_slots": len(direct), "unmapped_slots": unmapped,
            "candidate_alias_slots": alias, "source_sha256": INPUTS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.inputs), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
