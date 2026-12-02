"""Check a release-layout, attention-only fold without loading Halo or torch."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

INDEX = "model.safetensors.index.json"
SHARD = "model-00001-of-00001.safetensors"
SHARD_HASH = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
CHUNK = 1 << 20
ATTENTION = {
    f"model.llm.layers.{layer}.attn.{projection}.weight"
    for layer in range(24) for projection in ("wq_du", "wk_dv", "wv_dv", "wr_du", "wo_ud")
}


@dataclass(frozen=True)
class Tensor:
    path: Path
    dtype: str
    shape: tuple[int, ...]
    start: int
    stop: int


def unique_keys(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_header(path: Path) -> dict[str, Tensor]:
    with path.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        if not 0 < size <= 16 * CHUNK:
            raise ValueError(f"Invalid safetensors header size: {path}")
        header = json.loads(stream.read(size), object_pairs_hook=unique_keys)
    header.pop("__metadata__", None)
    offset = 8 + size
    tensors = {}
    for key, record in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
        start, stop = (n + 8 + size for n in record["data_offsets"])
        if start != offset or stop < start:
            raise ValueError(f"Invalid or overlapping extent: {path}:{key}")
        tensors[key] = Tensor(path, record["dtype"], tuple(record["shape"]), start, stop)
        offset = stop
    if offset != path.stat().st_size:
        raise ValueError(f"Shard length does not match its header: {path}")
    return tensors


def inventory(directory: Path) -> dict[str, Tensor]:
    index = directory / INDEX
    if not index.exists():
        return read_header(directory / "model.safetensors")
    mapping = json.loads(index.read_bytes(), object_pairs_hook=unique_keys)["weight_map"]
    tensors = {}
    for filename in sorted(set(mapping.values())):
        if filename != Path(filename).name or not filename.endswith(".safetensors"):
            raise ValueError(f"Unexpected shard path: {filename}")
        for key, tensor in read_header(directory / filename).items():
            if key in tensors or mapping.get(key) != filename:
                raise ValueError(f"Shard inventory disagrees with index: {key}")
            tensors[key] = tensor
    if tensors.keys() != mapping.keys():
        raise ValueError("Shard inventory is incomplete")
    return tensors


def tensor_hash(tensor: Tensor) -> str:
    digest = hashlib.sha256()
    remaining = tensor.stop - tensor.start
    with tensor.path.open("rb") as stream:
        stream.seek(tensor.start)
        while remaining:
            data = stream.read(min(CHUNK, remaining))
            if not data:
                raise ValueError(f"Truncated tensor: {tensor.path}")
            digest.update(data)
            remaining -= len(data)
    return digest.hexdigest()


def compare(base: dict[str, Tensor], folded: dict[str, Tensor]) -> dict:
    if base.keys() != folded.keys() or not ATTENTION <= base.keys():
        raise ValueError("Tensor roster changed or the stock attention targets are missing")
    changed = []
    experts = {}
    for key in sorted(base):
        left, right = base[key], folded[key]
        if (left.dtype, left.shape, left.stop - left.start) != (right.dtype, right.shape, right.stop - right.start):
            raise ValueError(f"Tensor layout changed: {key}")
        a, b = tensor_hash(left), tensor_hash(right)
        if a != b:
            if key not in ATTENTION:
                raise ValueError(f"Unexpected tensor mutation: {key}")
            changed.append(key)
        if ".mlp.experts." in key:
            experts[key] = a
    if not changed or not experts:
        raise ValueError("No attention delta or no packed expert tensors found")
    return {"verified_tensors": len(base), "changed_attention_keys": changed, "unchanged_expert_sha256": experts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--folded", type=Path, required=True)
    args = parser.parse_args()
    try:
        with (args.base / SHARD).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHARD_HASH:
                raise ValueError("Stock shard does not match the pinned Hub blob")
        for name in ("config.json", "hf_quant_config.json"):
            if (args.base / name).read_bytes() != (args.folded / name).read_bytes():
                raise ValueError(f"Release configuration changed: {name}")
        base_tensors = inventory(args.base)
        if not all(tensor.path == args.base / SHARD for tensor in base_tensors.values()):
            raise ValueError("Stock index references a different shard")
        result = compare(base_tensors, inventory(args.folded))
    except (OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        parser.exit(1, f"Packed fold audit failed: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
