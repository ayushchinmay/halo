"""Exercise the pinned native Mini LoRA path using only locally generated weights."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import traceback

import gguf
import numpy as np
from safetensors.numpy import save_file

from engineering.audit_gguf_names import ATTENTION
from engineering.probe_adapter_alias import ALPHA, PREFIX, RANK

ARCH = "inkling2_loop"
LAYERS, START, END, PASSES, BLOCK = 24, 6, 18, 3, 6
D, HEADS, KV, HD, REL, EXT, SWA, CONV, EXP, FF, GATE, VOCAB = 64, 4, 2, 16, 8, 256, 32, 3, 4, 64, 8, 64
WINDOWS = [i % 3 != 2 for i in range(LAYERS)]
PINNED_REVISION = "690b87d88151dbd775bb6eff5581663688785928"
SOURCE_FILES = {
    "convert_lora_to_gguf.py": "9d278b02b1a7a848372f893015c078d150b5c0590859310c1a133440e772ff95",
    "conversion/inkling2.py": "aace332cd7a8b13fe5ba69abeb59d06fef4f8166aad4232a7f2ef7ae14bdf3d7",
    "gguf-py/gguf/tensor_mapping.py": "c653a1993368f9967ef3788949f9e71c88b123938889d1180d13ac76b38aa463",
    "gguf-py/gguf/constants.py": "2e8a39d4fe586cf4934cd649f2f30e7ba70306adbe27786530f406b73b2b4c10",
}
ORDER = tuple(ATTENTION)
RELATIVE = "relative_position_bias"
TARGET = re.compile(rf"{re.escape(PREFIX)}\.([0-9]+)\.self_attn\.({'|'.join(ORDER)})\.linear\.lora_([AB])\.weight")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalize(raw, projections):
    roster = {(i, proj, side) for i in range(LAYERS) for proj in projections for side in "AB"}
    peft, gguf_expected = {}, {}
    for key, factor in raw.items():
        match = TARGET.fullmatch(key)
        if not match:
            raise ValueError(f"Unexpected synthetic PEFT factor: {key}")
        layer, proj, side = match.groups()
        slot = (int(layer), proj, side)
        if slot not in roster or layer != str(slot[0]):
            raise ValueError(f"Unplanned synthetic target or duplicate: {key}")
        roster.remove(slot)
        alias = "r_proj" if proj == RELATIVE else proj
        peft[f"{PREFIX}.{layer}.self_attn.{alias}.lora_{side}.weight"] = factor
        gguf_expected[f"blk.{layer}.{ATTENTION[proj][1]}.weight.lora_{side.lower()}"] = factor
    if roster:
        raise ValueError("Incomplete synthetic PEFT roster")
    return peft, gguf_expected


def fixture(seed):
    rng = np.random.default_rng(seed)

    def rand(*shape, scale=0.1):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)

    tensors = {
        "token_embd.weight": rand(VOCAB, D), "token_embd_norm.weight": np.ones(D, np.float32),
        "output.weight": rand(VOCAB, D, scale=0.3), "output_norm.weight": np.ones(D, np.float32),
        "output_res_query.weight": rand(D),
    }
    raw, merged = {}, {}
    attention = {
        "q_proj": ("attn_q", (HD * HEADS, D)), "k_proj": ("attn_k", (HD * KV, D)),
        "v_proj": ("attn_v", (HD * KV, D)), "o_proj": ("attn_output", (D, HD * HEADS)),
        "relative_position_bias": ("attn_rel", (REL * HEADS, D)),
    }
    for i, window in enumerate(WINDOWS):
        local = {key: rand(*shape) for key, shape in attention.values()}
        local.update({
            "attn_gate": rand(HD * HEADS, D), "attn_q_clip": np.ones((HEADS, HD), np.float32),
            "attn_sink_proj": rand(HEADS, D), "attn_rel_bias": rand(SWA if window else EXT, REL, scale=0.3),
            "attn_rel_clip": np.ones((HEADS, REL), np.float32), "attn_k_conv": rand(HD * KV, CONV),
            "attn_v_conv": rand(HD * KV, CONV), "attn_post_conv": rand(D, CONV),
            "ffn_post_conv": rand(D, CONV), "ffn_res_query": rand(D),
            "ffn_norm": np.ones(D, np.float32), "ffn_gate_inp": rand(EXP, D),
            "ffn_gate_up_exps": rand(EXP, 2 * FF, D), "ffn_down_exps": rand(EXP, D, FF),
        })
        if i:
            local["attn_res_query"] = rand(D) if window else rand(3, D)
        if window:
            local["attn_norm"] = np.ones(D, np.float32)
        else:
            for kind in "qkv":
                local[f"attn_{kind}_inp_norm"] = np.ones(D, np.float32)
            for kind in "kv":
                local[f"attn_{kind}_conv_proj"] = rand(CONV * KV, D)
        if START <= i < END:
            local["loop_msg_query"] = rand(4, D)
            for ctrl in ("q", "k", "v", "ffn"):
                local[f"loop_{ctrl}_ctrl_down"] = rand(GATE, 2 * D)
                local[f"loop_{ctrl}_ctrl_gain"] = rand(D, GATE)
                local[f"loop_{ctrl}_ctrl_forget"] = rand(D, GATE)
        tensors.update((f"blk.{i}.{k}.weight", v) for k, v in local.items())
        for proj, (target, (out_dim, in_dim)) in attention.items():
            a, b = rand(RANK, in_dim), rand(out_dim, RANK)
            for side, factor in zip("AB", (a, b), strict=True):
                raw[f"{PREFIX}.{i}.self_attn.{proj}.linear.lora_{side}.weight"] = factor
            name = f"blk.{i}.{target}.weight"
            merged[name] = tensors[name] + np.float32(ALPHA / RANK) * (b @ a)
    return tensors, raw, merged


def write_base(path, tensors):
    w = gguf.GGUFWriter(path, ARCH)
    w.add_name("Synthetic Inkling loop parity fixture")
    w.add_file_type(0)
    w.add_context_length(256)
    w.add_embedding_length(D)
    w.add_block_count(LAYERS)
    w.add_head_count(HEADS)
    w.add_head_count_kv(KV)
    w.add_key_length(HD)
    w.add_value_length(HD)
    w.add_key_length_swa(HD)
    w.add_value_length_swa(HD)
    w.add_feed_forward_length(FF)
    w.add_expert_feed_forward_length(FF)
    w.add_expert_count(EXP)
    w.add_expert_used_count(2)
    w.add_expert_weights_scale(1.0)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_activation_situ_beta(1.0)
    w.add_activation_situ_linear_beta(1.0)
    w.add_attn_res_block_size(BLOCK)
    w.add_relative_length(REL)
    w.add_relative_extent(EXT)
    w.add_qk_clip(4.0)
    w.add_relative_clip(4.0)
    w.add_log_scale_floor(16)
    w.add_log_scale_alpha(0.1)
    w.add_sliding_window(SWA)
    w.add_sliding_window_pattern(WINDOWS)
    w.add_shortconv_l_cache(CONV)
    w.add_rope_dimension_count(0)
    w.add_loop_start(START)
    w.add_loop_end(END)
    w.add_loop_count(PASSES)
    w.add_loop_gate_rank(GATE)
    w.add_loop_varying(False)
    w.add_vocab_size(VOCAB)
    w.add_vocab_size_unpadded(VOCAB)
    w.add_tokenizer_model("llama")
    w.add_token_list(["<unk>", "<s>", "</s>", *(f"t{i}" for i in range(3, VOCAB))])
    w.add_token_scores([0.0] * VOCAB)
    w.add_token_types([2, 3, 3] + [1] * (VOCAB - 3))
    w.add_unk_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_add_bos_token(False)
    for name, tensor in tensors.items():
        w.add_tensor(name, tensor)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_synthetic_peft(stage, variants):
    base = stage / "synthetic-hf-config"
    base.mkdir()
    config = dict(
        architectures=["Inkling2LoopForCausalLM"], model_type=ARCH, num_hidden_layers=LAYERS,
        hidden_size=D, num_attention_heads=HEADS, num_key_value_heads=KV, head_dim=HD,
        layer_types=["hybrid_sliding" if w else "hybrid" for w in WINDOWS],
        n_layers_per_attn_res_block=BLOCK,
        loop_config=dict(core_start=START, core_end=END, num_passes=PASSES, gate_rank=GATE, is_varloop=False),
    )
    (base / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name, factors in variants.items():
        path = stage / name
        path.mkdir()
        (path / "adapter_config.json").write_text(json.dumps({"r": RANK, "lora_alpha": ALPHA, "peft_type": "LORA"}), encoding="utf-8")
        save_file(factors, path / "adapter_model.safetensors")
    return base


def run_command(cmd, log, timeout=90):
    env = {"PATH": os.defpath, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with log.open("xb") as f:
        return subprocess.run([str(x) for x in cmd], env=env, cwd=log.parent,
                              stdout=f, stderr=subprocess.STDOUT, timeout=timeout, check=False)


def converter_worker(converter, config, stage, variants):
    """Run unchanged converter CLI code, sharing imports to avoid slow repeated torch loads."""
    import torch

    if torch.version.cuda is not None:
        raise RuntimeError("Expected CPU-only PyTorch")
    path = sys.path.copy()
    statuses = {}
    for name in variants:
        out, log = stage / f"adapter-{name}.gguf", stage / f"converter-{name}.log"
        sys.argv = [str(converter), "--base", str(config), "--outtype", "f32", "--outfile", str(out), str(stage / name)]
        sys.path[:] = [str(converter.parent), *path]
        with log.open("x", encoding="utf-8") as f, redirect_stdout(f), redirect_stderr(f):
            try:
                runpy.run_path(str(converter), run_name="__main__")
                statuses[name] = 0
            except SystemExit as exc:
                statuses[name] = exc.code if isinstance(exc.code, int) else 1
            except Exception:
                traceback.print_exc()
                statuses[name] = 1
            finally:
                for handler in logging.getLogger().handlers[:]:
                    logging.getLogger().removeHandler(handler)
                    handler.close()
    return statuses


def run(source, binary, stage, seed):

    converter = source / "convert_lora_to_gguf.py"
    if (any(sha(source / name) != want for name, want in SOURCE_FILES.items())
            or Path(gguf.__file__).resolve().parent != source / "gguf-py/gguf"):
        raise ValueError("Use the checksum-verified b12611 source archive and its bundled GGUF package")
    stage.mkdir(parents=False, exist_ok=False)
    tensors, raw, merged = fixture(seed)
    relative = {k: v for k, v in raw.items() if f".self_attn.{RELATIVE}." in k}
    rel_merged = {k: v for k, v in merged.items() if k.endswith(".attn_rel.weight")}
    expected_failures = {
        "raw": (relative, ".self_attn.relative_position_bias.linear.weight"),
        "alias-only": ({k.replace(f".{RELATIVE}.", ".r_proj."): v for k, v in relative.items()}, ".self_attn.r_proj.linear.weight"),
        "unwrap-only": ({k.replace(".linear.", "."): v for k, v in relative.items()}, ".self_attn.relative_position_bias.weight"),
    }
    candidates = {
        "relative": (*normalize(relative, (RELATIVE,)), rel_merged),
        "all-attention": (*normalize(raw, ORDER), merged),
    }
    write_base(stage / "base.gguf", tensors)
    config = write_synthetic_peft(stage, {k: v[0] for k, v in (expected_failures | candidates).items()})

    variants = list(expected_failures | candidates)
    # The helper loads no model code or weights from HF. Only our generated local fixture and
    # the fingerprinted upstream converter are passed into a bounded, credential-free child.
    worker_log = stage / "converter-worker.log"
    helper = ("import json,sys; from pathlib import Path; "
              "from engineering.probe_gguf_runtime import converter_worker; "
              "print(json.dumps(converter_worker(*map(Path,sys.argv[1:4]),sys.argv[4:])))")
    cmd = [sys.executable, "-B", "-c", helper, converter, config, stage, *variants]
    worker_env = {"PATH": os.defpath, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                  "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                  "PYTHONPATH": os.pathsep.join((str(Path(__file__).resolve().parents[1]), str(source / "gguf-py")))}
    with worker_log.open("xb") as f:
        proc = subprocess.run([str(x) for x in cmd], env=worker_env, cwd=stage, stdout=f,
                              stderr=subprocess.STDOUT, timeout=150, check=False)
    if proc.returncode:
        raise RuntimeError(f"Converter helper failed; inspect {worker_log}")
    statuses = json.loads(worker_log.read_text().splitlines()[-1])
    if statuses.keys() != set(variants):
        raise RuntimeError(f"Missing converter statuses; inspect {worker_log}")

    def convert(name):
        out, log = stage / f"adapter-{name}.gguf", stage / f"converter-{name}.log"
        return statuses[name], out, log

    for name, (_, unmapped) in expected_failures.items():
        rc, out, log = convert(name)
        if rc != 1 or "ValueError: Can not map tensor 'model.layers." not in log.read_text() or unmapped not in log.read_text() or out.exists():
            raise RuntimeError(f"Unexpected negative control; inspect {log}")
    scores = {}
    for name, (_, expected, updates) in candidates.items():
        rc, out, log = convert(name)
        if rc or not out.is_file():
            raise RuntimeError(f"Normalized conversion failed; inspect {log}")
        adapter = gguf.GGUFReader(out)
        if len(adapter.tensors) != len(expected) or {t.name for t in adapter.tensors} != expected.keys():
            raise ValueError("GGUF adapter roster differs from required attention targets")
        for tensor in adapter.tensors:
            original = expected[tensor.name]
            if tensor.data.shape != original.shape or tensor.data.tobytes() != original.tobytes():
                raise ValueError(f"Converter changed the shape, orientation, or F32 bytes: {tensor.name}")
        oracle, native_log = stage / f"oracle-{name}.gguf", stage / f"native-{name}.log"
        write_base(oracle, tensors | updates)
        if run_command([binary, stage / "base.gguf", out, oracle], native_log).returncode:
            raise RuntimeError(f"Native comparison failed; inspect {native_log}")
        score = next(line for line in native_log.read_text().splitlines() if line.startswith('{"stock_vs_zero"'))
        scores[name] = dict(json.loads(score), converted_factors=len(expected))
    result = dict(scope="synthetic native conversion and inference; no trained adapter, official weights or model score",
                  seed=seed, revision=PINNED_REVISION, rank=RANK, alpha=ALPHA, native_comparisons=scores,
                  physical_layers=LAYERS, logical_layers=LAYERS + (PASSES - 1) * (END - START), passes=PASSES,
                  expected_rejections={name: msg for name, (_, msg) in expected_failures.items()},
                  artifact_sha256={f.name: sha(f) for f in stage.glob("*.gguf")})
    (stage / "receipt.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    run(args.source.resolve(), args.binary.resolve(), args.stage.resolve(), args.seed)


if __name__ == "__main__":
    main()
