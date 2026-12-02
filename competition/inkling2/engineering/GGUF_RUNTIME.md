# Inkling-2-Mini GGUF adapter: native CPU portability check

**Result (2026-12-02): passes on synthetic weights.** We ran the source converter and native runtime from [llama.cpp b12611](https://github.com/ggml-org/llama.cpp/releases/tag/b12611) (`690b87d88151dbd775bb6eff5581663688785928`). The base fixture has 24 physical layers, three shared passes over layers `[6,18)`, 48 logical cache slots, mixed sliding/full attention and short convolutions, but reduced widths and F32 random weights. It uses no student checkpoint, trained adapter, vision tensors, or MTP.

## Correction to the name audit

On b12611, the earlier relative-position alias alone does **not** work. The converter still rejects `self_attn.r_proj.linear.weight`. Removing `.linear` without changing `relative_position_bias` also fails. The tested normalization removes the exact `.linear` suffix from the wrapped projection module for each of the five attention targets, and renames `relative_position_bias` to `r_proj` in the adapter copy only. The upstream converter is unchanged. Original names, alias-only names, and unwrap-only names were retained as explicit failing controls. Converter source, architecture, mapping and constants are separately fingerprinted; the earlier static audit in the project used a different source snapshot and did not exercise the full converter.

## Native observations

The unmodified converter preserved all 240 F32 factor payloads, shapes and orientations for the complete 120-pair attention roster, and all 48 factors for the isolated relative-only arm. For each of three synthetic seeds (`42`, `123`, `456`), the native CPU probe used the same base with no adapter, then at scale 0 and scale 1 with fresh contexts. It compared full-vocabulary logits at 8, 47, and 79 tokens, including after the 32-token sliding window, and compared one-shot with chunked prefill. The oracle replaces only the affected synthetic matrices with FP32 `W + (alpha/r) B@A`; this merged model is a test oracle, **not** the proposed deployment format. Test: absolute logit difference ≤ `2e-4`; nonzero adapter effect > `0.01`.

| Absolute logit comparisons across three runs | Relative-only | All attention |
|---|---:|---:|
| No adapter vs. scale 0 | 0 | 0 |
| Minimum across runs of the largest no-adapter vs. scale 1 difference | 2.684 | 6.622 |
| Scale 1 vs. independently merged oracle | 5.603e-6 | 7.629e-6 |
| Scale 1 one-shot vs. chunked | 3.636e-6 | 2.623e-6 |

Worst no-adapter one-shot vs. chunked difference was `3.338e-6`. Raw converter behavior, native logs and artifact hashes are generated per seed in the designated staging directory. These are implementation checks, **not** stock/challenger quality, latency, EP2 save/resume or precision evidence. Next re-check with the actual checkpoint-exported PEFT keys and dtypes, then perform same-quantization local stock/zero/adapted comparisons on one authorized, lineage-pinned real base. The frozen Halo NVFP4/MXFP8 bank and sidecar checks remain separate.

## Reproduce on Linux x86-64 (CPU only)

Run at the kit root. Requires CPython 3.13, `uv`, `curl`, `tar`, `sha256sum`, `g++` with C++17, and a fresh work directory on a local filesystem (off a Windows bind mount if possible). Download public source/dependencies only; no checkpoint download or cloud compute. This uses an exact version list for Python dependencies, not a wheel hash lock.

```sh
set -eu
work=$(mktemp -d)
rev=690b87d88151dbd775bb6eff5581663688785928
curl -fsSL --max-time 90 --max-filesize 72000000 -o "$work/source.tar.gz" "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev"
curl -fsSL --max-time 90 --max-filesize 23184875 -o "$work/runtime.tar.gz" https://github.com/ggml-org/llama.cpp/releases/download/b12611/llama-b12611-bin-ubuntu-x64.tar.gz
(cd "$work" && printf '%s\n' \
  '3da0702f6760faac5476f546f2b2556ec48b4efe55e46ab995a20563b1acb31c  source.tar.gz' \
  'd2a270c7043ddfbc4f243aab0fcb34b8f647b2eb71ac80813b43d4e367db7035  runtime.tar.gz' | sha256sum -c -)
tar -xzf "$work/source.tar.gz" -C "$work"
tar -xzf "$work/runtime.tar.gz" -C "$work"
src="$work/llama.cpp-$rev"
bin="$work/llama-b12611"
uv venv --python 3.13 "$work/env"
UV_CACHE_DIR="$work/uv-cache" uv pip install --no-deps --python "$work/env/bin/python" \
  --index-url https://pypi.org/simple --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match -r engineering/requirements-gguf-cpu.txt
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I "$src/include" -I "$src/ggml/include" \
  engineering/probe_gguf_runtime.cpp -L "$bin" -Wl,-rpath,"$bin" -lllama -lggml -o "$bin/mini-logit-probe"
for seed in 42 123 456; do
  PYTHONPATH="$src/gguf-py" timeout 205s "$work/env/bin/python" -B -m engineering.probe_gguf_runtime \
    --source "$src" --binary "$bin/mini-logit-probe" --stage "$work/probe-$seed" --seed "$seed"
done
```

Each fresh stage includes `receipt.json` only after every mapping, payload and native logit comparison passes. The runner does not score model-generated text and does not execute any generated code. Do not add fixture GGUFs, weights, logs or machine-specific receipts to the competition repository.
