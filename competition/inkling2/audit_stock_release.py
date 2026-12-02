"""Verify pinned Inkling-2-Mini release metadata without downloading tensor payloads."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path
from urllib.request import Request, urlopen

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
ROOT = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
SHARD = "model-00001-of-00001.safetensors"
SHARD_BYTES = 19_526_019_168
HEADER_SHA256 = "4b1fa8297cb1a0f6484c707bef69e7f0f81d08325ccf2c5b25b86d528f64acf2"
EXPERT = re.compile(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(.+)")
METADATA_LIMIT = 32_000_000
METADATA_FILES = (
    "config.json", "generation_config.json", "chat_template.jinja",
    "tokenizer_config.json", "tokenizer.json",
)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch_shard_range(start: int, stop: int) -> bytes:
    request = Request(
        f"{ROOT}{SHARD}?download=true&halo_header_stop={stop}",
        headers={"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
    )
    with urlopen(request, timeout=25) as response:
        expected = f"bytes {start}-{stop}/{SHARD_BYTES}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError("Expected exact partial content; refusing to read the response body")
        data = response.read(stop - start + 2)
    if len(data) != stop - start + 1:
        raise ValueError("Unexpected byte count in shard range")
    return data


def expected_expert_layout(*, nvfp4: bool) -> dict[str, dict]:
    spec = {}
    for projection, width in (("w13", 2304), ("w2", 1152)):
        weight_shape = [128, 2304, width // 2 if nvfp4 else width]
        scale_shape = [128, 2304, width // (16 if nvfp4 else 32)]
        spec[f"{projection}_weight"] = {"dtype": "U8" if nvfp4 else "F8_E4M3", "shape": weight_shape}
        spec[f"{projection}_weight_scale"] = {"dtype": "F8_E4M3" if nvfp4 else "U8", "shape": scale_shape}
        if nvfp4:
            spec[f"{projection}_weight_amax"] = {"dtype": "F32", "shape": [128]}
            spec[f"{projection}_weight_outer_scale_denominator"] = {"dtype": "F32", "shape": [1]}
    return spec


def validate_experts(header: dict) -> dict:
    layers = {layer: {} for layer in range(24)}
    for key, tensor in header.items():
        if match := EXPERT.fullmatch(key):
            layer, name = match.groups()
            if int(layer) not in layers:
                raise ValueError(f"Unexpected expert layer {layer}")
            layers[int(layer)][name] = {field: tensor[field] for field in ("dtype", "shape")}
    layout = {"NVFP4": expected_expert_layout(nvfp4=True), "MXFP8": expected_expert_layout(nvfp4=False)}
    formats = {layer: "NVFP4" if layer < 20 else "MXFP8" for layer in layers}
    for layer, tensors in layers.items():
        if tensors != layout[formats[layer]]:
            raise ValueError(f"Unexpected packed expert metadata on layer {layer}")
    return {"layer_formats": formats, "layout_by_format": layout}


def audit() -> dict:
    size, = struct.unpack("<Q", fetch_shard_range(0, 7))
    if not 0 < size < 2**20:
        raise ValueError("Unexpected header length")
    raw = fetch_shard_range(8, 7 + size)
    if digest(raw) != HEADER_SHA256:
        raise ValueError("Pinned shard header checksum changed")
    experts = validate_experts(json.loads(raw))
    files = {}
    for name in METADATA_FILES:
        with urlopen(ROOT + name, timeout=25) as response:
            data = response.read(METADATA_LIMIT + 1)
        if len(data) > METADATA_LIMIT:
            raise ValueError(f"{name} exceeds metadata receipt limit")
        files[name] = {"bytes": len(data), "sha256": digest(data)}
        if name == "config.json":
            loop = json.loads(data)["text_config"]["loop_config"]
            if (loop["core_start"], loop["core_end"], loop["num_passes"]) != (6, 18, 3):
                raise ValueError("Unexpected loop configuration")
    return {
        "model": MODEL, "revision": REVISION, "evidence_scope": "release metadata only; no tensor payload read",
        "shard": SHARD, "shard_bytes": SHARD_BYTES, "header_bytes": size, "header_sha256": HEADER_SHA256,
        "loop": loop, "experts": experts, "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write a new receipt (never overwrite an existing one)")
    args = parser.parse_args()
    receipt = json.dumps(audit(), indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(receipt, end="")
    else:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(receipt)


if __name__ == "__main__":
    main()
