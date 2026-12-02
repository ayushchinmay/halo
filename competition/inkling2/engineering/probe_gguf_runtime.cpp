// Native CPU-only logit oracle for the synthetic Inkling loop fixture.
#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using context_ptr = std::unique_ptr<llama_context, decltype(&llama_free)>;
using adapter_ptr = std::unique_ptr<llama_adapter_lora, decltype(&llama_adapter_lora_free)>;

static model_ptr load(const char * path) {
    auto params = llama_model_default_params();
    ggml_backend_dev_t no_devices[] = {nullptr};
    params.devices = no_devices;
    params.n_gpu_layers = 0;
    model_ptr model(llama_model_load_from_file(path, params), llama_model_free);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != 64) {
        throw std::runtime_error("Cannot load the expected synthetic GGUF");
    }
    return model;
}

static std::vector<float> evaluate(llama_model * model, llama_adapter_lora * adapter, float scale, bool chunked) {
    auto params = llama_context_default_params();
    params.n_ctx = 256;
    params.n_batch = 128;
    params.n_ubatch = 128;
    params.n_threads = 2;
    params.n_threads_batch = 2;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.type_k = GGML_TYPE_F32;
    params.type_v = GGML_TYPE_F32;
    params.offload_kqv = false;
    context_ptr ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx || (adapter && llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale))) {
        throw std::runtime_error("Cannot create context or apply adapter");
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) {
        throw std::runtime_error("Cannot allocate a batch");
    }
    std::vector<float> scores;
    // Independent contexts and explicit positions. The late probes cross the synthetic SWA size (32).
    for (int length : {8, 47, 79}) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        for (int start = 0; start < length;) {
            llama_batch_ext_clear(batch.get());
            int count = std::min(length - start, chunked ? (start == 0 ? 7 : 3) : length);
            for (int i = 0; i < count; ++i) {
                llama_pos pos = start + i;
                auto tok = 3 + (pos * pos + 13 * pos + 7) % 61;
                int idx = llama_batch_ext_add_token(batch.get(), 0, tok);
                if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos) ||
                    !llama_batch_ext_set_output_logits(batch.get(), idx, pos == length - 1)) {
                    throw std::runtime_error("Cannot add a token to the test batch");
                }
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("Decode failed");
            }
            start += count;
        }
        auto * logits = llama_get_logits_ith(ctx.get(), -1);
        if (!logits || !std::all_of(logits, logits + 64, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("Missing or nonfinite logits");
        }
        scores.insert(scores.end(), logits, logits + 64);
    }
    return scores;
}

static float distance(const std::vector<float> & lhs, const std::vector<float> & rhs) {
    if (lhs.size() != 192 || lhs.size() != rhs.size()) {
        throw std::runtime_error("Invalid or unmatched logit vectors");
    }
    float result = 0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        result = std::max(result, std::abs(lhs[i] - rhs[i]));
    }
    return result;
}

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s BASE.gguf ADAPTER.gguf MERGED_ORACLE.gguf\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    ggml_backend_load_all();
    int rc = 1;
    try {
        auto base = load(argv[1]);
        auto oracle = load(argv[3]);
        adapter_ptr adapter(llama_adapter_lora_init(base.get(), argv[2]), llama_adapter_lora_free);
        if (!adapter) {
            throw std::runtime_error("Cannot load converted GGUF adapter");
        }
        auto stock = evaluate(base.get(), nullptr, 0.0f, false);
        auto zero = evaluate(base.get(), adapter.get(), 0.0f, false);
        auto adapted = evaluate(base.get(), adapter.get(), 1.0f, false);
        auto merged = evaluate(oracle.get(), nullptr, 0.0f, false);
        float stock_zero = distance(stock, zero);
        float effect = distance(stock, adapted);
        float active_oracle = distance(adapted, merged);
        float stock_cache = distance(stock, evaluate(base.get(), nullptr, 0.0f, true));
        float adapted_cache = distance(adapted, evaluate(base.get(), adapter.get(), 1.0f, true));
        constexpr float tol = 2e-4f;
        std::printf("{\"stock_vs_zero\":%.9g,\"stock_vs_active\":%.9g,\"active_vs_merge_oracle\":%.9g,"
                    "\"stock_full_vs_chunked\":%.9g,\"active_full_vs_chunked\":%.9g,\"tolerance\":%.9g,"
                    "\"minimum_active_effect\":%.9g,\"logits_per_path\":192,\"prompt_lengths\":[8,47,79]}\n",
                    stock_zero, effect, active_oracle, stock_cache, adapted_cache, tol, 0.01);
        rc = !(stock_zero <= tol && effect > 0.01f && active_oracle <= tol && stock_cache <= tol && adapted_cache <= tol);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
    }
    llama_backend_free();
    return rc;
}
