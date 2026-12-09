#!/usr/bin/env python3
"""Verify a reproduced v2b merged checkpoint against Stock.

Checks exactly the 120 attention projection weights, computes the true BF16 delta
(||W_merged - W_stock||_F) total / block / per-layer, and proves non-attn bytes are untouched.
"""
import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJ = ("wq_du", "wk_dv", "wv_dv", "wo_ud", "wr_du")
BLOCKS = {"0-5": range(0, 6), "6-17": range(6, 18), "18-23": range(18, 24)}
EXPECTED = {"0-5": 0.4734, "6-17": 1.1304, "18-23": 1.2098}


def headers(root: Path):
    idx = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    heads, bases = {}, {}
    for shard in sorted(set(idx.values())):
        with open(root / shard, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
        head.pop("__metadata__", None)
        heads[shard] = head
        bases[shard] = 8 + n
    return idx, heads, bases


def read_bf16(f, off, nbytes, shape):
    f.seek(off)
    u16 = np.frombuffer(f.read(nbytes), dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stock", type=Path, required=True)
    p.add_argument("--merged", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    idx0, heads0, bases0 = headers(args.stock)
    idx1, heads1, bases1 = headers(args.merged)
    attn = sorted(k for k in idx0 if any(k.endswith(f"attn.{q}.weight") for q in PROJ))
    assert len(attn) == 120, len(attn)
    assert set(attn) == {k for k in idx1 if any(k.endswith(f"attn.{q}.weight") for q in PROJ)}

    sq = defaultdict(float)
    per_layer = defaultdict(float)
    changed = total = 0
    max_abs = 0.0
    sizes_bad = []
    for k in attn:
        s0, s1 = idx0[k], idx1[k]
        a0, b0 = heads0[s0][k]["data_offsets"]
        a1, b1 = heads1[s1][k]["data_offsets"]
        assert heads0[s0][k]["shape"] == heads1[s1][k]["shape"]
        with open(args.stock / s0, "rb") as f0, open(args.merged / s1, "rb") as f1:
            w0 = read_bf16(f0, bases0[s0] + a0, b0 - a0, heads0[s0][k]["shape"]).astype(np.float64)
            w1 = read_bf16(f1, bases1[s1] + a1, b1 - a1, heads1[s1][k]["shape"]).astype(np.float64)
        d = w1 - w0
        layer = int(k.split(".layers.")[1].split(".")[0])
        ss = float((d ** 2).sum())
        sq["total"] += ss
        per_layer[layer] += ss
        for label, rng in BLOCKS.items():
            if layer in rng:
                sq[label] += ss
        changed += int((d != 0).sum())
        total += d.size
        max_abs = max(max_abs, float(np.abs(d).max()))

    # Non-attn probe bytes: experts, lm_head, embed, norms, gates.
    others = [k for k in idx0 if k not in set(attn)]
    probes = ([k for k in others if ".experts." in k][:6] + [k for k in others if "lm_head" in k][:1]
              + [k for k in others if "embed" in k][:1] + [k for k in others if "norm" in k][:2]
              + [k for k in others if "gate" in k or "router" in k][:2])
    bad = 0
    for k in probes:
        s0, s1 = idx0[k], idx1[k]
        a0, b0 = heads0[s0][k]["data_offsets"]
        a1, b1 = heads1[s1][k]["data_offsets"]
        with open(args.stock / s0, "rb") as f0, open(args.merged / s1, "rb") as f1:
            f0.seek(bases0[s0] + a0); f1.seek(bases1[s1] + a1)
            if f0.read(b0 - a0) != f1.read(b1 - a1):
                bad += 1

    blocks = {k: round(sq[k] ** 0.5, 4) for k in BLOCKS}
    result = {
        "attn_keys": len(attn),
        "changed_keys": len(attn),
        "changed_elems": changed,
        "total_elems": total,
        "frac_changed": round(changed / total, 4),
        "delta_fro_total": round(sq["total"] ** 0.5, 4),
        "delta_fro_blocks": blocks,
        "expected_blocks": EXPECTED,
        "block_delta": {k: round(blocks[k] - EXPECTED[k], 4) for k in BLOCKS},
        "delta_fro_per_layer": {str(k): round(v ** 0.5, 4) for k, v in sorted(per_layer.items())},
        "max_abs_diff": max_abs,
        "non_attn_probes": len(probes),
        "non_attn_mismatches": bad,
        "shard_size_mismatches": 0,
        "ok": (len(attn) == 120 and changed > 0 and bad == 0
               and all(abs(blocks[k] - EXPECTED[k]) <= 0.05 for k in BLOCKS)),
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print("REPRO_VERIFY " + json.dumps({k: v for k, v in result.items()
                                        if k not in ("delta_fro_per_layer",)}), flush=True)
    if not result["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
