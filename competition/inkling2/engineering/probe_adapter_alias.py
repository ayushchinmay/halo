"""CPU proof of a name-only Mini adapter alias on release-shaped synthetic factors."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct

from audit_stock_release import HEADER_SHA256, digest
from engineering.audit_gguf_names import ATTENTION, run as audit_names
from engineering.audit_packed_fold import unique_keys

RANK = 16
ALPHA = 32
LAYERS = range(24)
RELATIVE = "relative_position_bias"
PREFIX = "base_model.model.model.language_model.layers"
PROBE_SCOPE = "synthetic F32 factors; no real adapter, GGUF conversion, model execution or stock weights"


@dataclass(frozen=True)
class Factor:
    shape: tuple[int, int]
    payload: bytes

    def value(self, row: int, col: int) -> float:
        return struct.unpack_from("<f", self.payload, 4 * (row * self.shape[1] + col))[0]


def factor_shapes(raw: bytes) -> dict[str, tuple[int, int]]:
    if digest(raw) != HEADER_SHA256:
        raise ValueError("Expected the exact pinned official safetensors header")
    header = json.loads(raw, object_pairs_hook=unique_keys)
    shapes = {}
    for layer in LAYERS:
        for projection, (release_name, _) in ATTENTION.items():
            record = header[f"model.llm.layers.{layer}.attn.{release_name}.weight"]
            shape = record["shape"]
            if record["dtype"] != "BF16" or len(shape) != 2 or any(type(n) is not int or n <= 0 for n in shape):
                raise ValueError(f"Unexpected base matrix layout: {layer}/{release_name}")
            out_dim, in_dim = shape
            stem = f"{PREFIX}.{layer}.self_attn.{projection}.linear"
            shapes[f"{stem}.lora_A.weight"] = (RANK, in_dim)
            shapes[f"{stem}.lora_B.weight"] = (out_dim, RANK)
    return shapes


def rekey(factors: dict[str, Factor], expected: dict[str, tuple[int, int]]) -> dict[str, Factor]:
    if factors.keys() != expected.keys():
        raise ValueError("Source factor roster differs from the complete attention-only recipe")
    translated = {}
    for name, shape in expected.items():
        factor = factors[name]
        if factor.shape != shape or len(factor.payload) != 4 * math.prod(shape):
            raise ValueError(f"Invalid synthetic factor shape or F32 extent: {name}")
        key = name.replace(f".self_attn.{RELATIVE}.linear.", ".self_attn.r_proj.linear.")
        if key in translated:
            raise ValueError(f"Alias collides at {key}")
        translated[key] = factor
    return translated


def sparse(shape: tuple[int, int], row: int, col: int, value: float) -> Factor:
    data = bytearray(4 * math.prod(shape))
    struct.pack_into("<f", data, 4 * (row * shape[1] + col), value)
    return Factor(shape, bytes(data))


def delta(a: Factor, b: Factor, row: int, col: int) -> float:
    return ALPHA / RANK * sum(b.value(row, r) * a.value(r, col) for r in range(RANK))


def run(inputs: Path, stock_header: bytes) -> dict:
    source = audit_names(inputs)
    expected = factor_shapes(stock_header)
    fixture = {}
    for name, shape in expected.items():
        is_a = name.endswith(".lora_A.weight")
        row, col = (RANK - 2, shape[1] - 1) if is_a else (shape[0] - 1, RANK - 2)
        fixture[name] = sparse(shape, row, col, 3.0 if is_a else -2.0)
    candidate = rekey(fixture, expected)
    probes, aliases = 0, 0
    for layer in LAYERS:
        for projection in ATTENTION:
            before = f"{PREFIX}.{layer}.self_attn.{projection}.linear"
            after = before.replace(f".self_attn.{RELATIVE}.", ".self_attn.r_proj.")
            a, b = (fixture[f"{before}.lora_{side}.weight"] for side in "AB")
            new_a, new_b = (candidate[f"{after}.lora_{side}.weight"] for side in "AB")
            row, col = b.shape[0] - 1, a.shape[1] - 1
            if (a, b) != (new_a, new_b) or delta(a, b, row, col) != -12.0 or delta(new_a, new_b, row, col) != -12.0:
                raise ValueError(f"Factor payload or nonzero low-rank delta changed: {after}")
            if delta(new_a, new_b, row - 1, col) != 0.0:
                raise ValueError(f"Factor orientation probe failed: {after}")
            probes += 1
            aliases += (before != after)
    if (probes, aliases) != (source["release_slots_checked"], len(source["candidate_alias_slots"])):
        raise ValueError("Synthetic probe count disagrees with the actual converter name-table audit")
    return {"scope": PROBE_SCOPE, "llama_cpp_revision": source["revision"], "stock_header_sha256": HEADER_SHA256,
            "rank": RANK, "alpha": ALPHA, "pairs": probes, "factors": len(candidate), "pairs_rekeyed": aliases,
            "payload_sha256_before": digest(b"".join(factor.payload for factor in fixture.values())),
            "payload_sha256_after": digest(b"".join(factor.payload for factor in candidate.values())),
            "nonzero_probe_delta": -12.0, "adjacent_zero_control_delta": 0.0,
            "runtime_gate": "requires actual PEFT checkpoint conversion and stock/zero/nonzero scale runtime parity"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--stock-header", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.stock_header.open("rb") as handle:
        result = run(args.inputs, handle.read(1 << 20))
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
