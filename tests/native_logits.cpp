// Read raw logits after a prompt and a cached decode through the public C API.
#include "llama.h"
#include <array>
#include <cstdio>
#include <cstdlib>

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4) {
        return 1;
    }
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = std::atoi(argv[2]);
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        return 2;
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = 32;
    cp.n_batch = 16;
    cp.n_ubatch = 16;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return 3;
    }
    if (argc == 4) {
        auto * lora = llama_adapter_lora_init(model, argv[3]);
        float scale = 1;
        if (!lora || llama_set_adapters_lora(ctx, &lora, 1, &scale)) {
            return 4;
        }
    }
    auto batch = llama_batch_ext_init(ctx);
    const std::array<llama_token, 4> ids = {2, 13, 11, 5};
    const auto n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (int start : {0, 3}) {
        llama_batch_ext_clear(batch);
        int count = start == 0 ? 3 : 1;
        for (int i = 0; i < count; ++i) {
            llama_pos pos = start + i;
            int idx = llama_batch_ext_add_token(batch, 0, ids[pos]);
            llama_batch_ext_set_pos(batch, idx, &pos);
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) {
            return 5;
        }
        for (int i = 0; i < count; ++i) {
            if (std::fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, stdout) != size_t(n_vocab)) {
                return 6;
            }
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
