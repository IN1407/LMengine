// Narrow ABI boundary for pinned llama.cpp structures. Requests, generation,
// recurrence and buffer sizes are controlled by the Rust worker.
#include "llama.h"
#include "chat.h"
#include "fit.h"
#include "sampling.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using json = nlohmann::json;
struct Session {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::vector<std::unique_ptr<llama_context, decltype(&llama_free)>> contexts;
    std::vector<std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)>> batches;
    std::unique_ptr<common_sampler, decltype(&common_sampler_free)> sampler{nullptr, common_sampler_free};
    common_chat_templates_ptr templates;
    const llama_vocab * vocab = nullptr;
    int width = 0;
    int n_vocab = 0;
    std::string text;
    std::vector<llama_token> tokens;
};

thread_local char last_error[1024] = {};

template<class F>
bool checked(F call) noexcept {
    try {
        call();
        return true;
    } catch (const std::exception & e) {
        snprintf(last_error, sizeof(last_error), "%s", e.what());
    } catch (...) {
        snprintf(last_error, sizeof(last_error), "Unknown llama.cpp failure");
    }
    return false;
}
void require(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}
}

extern "C" {
const char * lf_error() noexcept { return last_error; }

Session * lf_open(const char * path, const char * config, int * width, int * vocab) noexcept {
    std::unique_ptr<Session> s;
    bool ok = checked([&] {
        llama_backend_init();
        s = std::make_unique<Session>();
        const auto o = json::parse(config);
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = o.at("gpu");
        mp.load_mode = llama_load_mode_from_str(o.value("load_mode", "auto").c_str());
        s->model.reset(llama_model_load_from_file(path, mp));
        auto * model = s->model.get();
        require(model, "Cannot load GGUF weights");
        char arch[128] = {};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        const std::string kind = arch;
        require(kind == "gpt2" || kind == "llama" || kind == "qwen2" || kind == "qwen3",
                "Unsupported graph for recurrent inference");
        s->width = llama_model_n_embd_inp(model);
        require(s->width == llama_model_n_embd_out(model) && s->width > 0 && s->width <= 65536,
                "Invalid or unequal hidden and embedding widths");
        s->vocab = llama_model_get_vocab(model);
        s->n_vocab = llama_vocab_n_tokens(s->vocab);
        require(s->n_vocab > 0 && s->n_vocab <= 4194304, "Invalid vocabulary size");
        auto cp = llama_context_default_params();
        cp.n_ctx = o.at("context");
        cp.n_batch = cp.n_ubatch = o.at("batch").get<uint32_t>();
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.n_threads = cp.n_threads_batch = o.at("threads").get<int>();
        cp.offload_kqv = o.value("kv_offload", true);
        cp.rope_freq_base = o.value("rope_freq_base", 0.0f);
        cp.rope_freq_scale = o.value("rope_freq_scale", 0.0f);
        const auto flash = o.value("flash_attn", "auto");
        cp.flash_attn_type = flash == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED :
                             flash == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
        for (int i = 0; i < o.at("passes").get<int>(); ++i) {
            s->contexts.emplace_back(llama_init_from_model(model, cp), llama_free);
            auto * ctx = s->contexts.back().get();
            require(ctx && llama_get_memory(ctx), "Cannot allocate independent KV cache. Reduce context or passes.");
            s->batches.emplace_back(llama_batch_ext_init(ctx), llama_batch_ext_free);
            require(s->batches.back() != nullptr, "Batch allocation failed");
        }
        *width = s->width;
        *vocab = s->n_vocab;
        if (std::getenv("LITTLEBIT_REPORT_MEMORY")) {
            size_t weights = 0, contexts = 0, compute = 0;
            for (size_t i = 0; i < s->contexts.size(); ++i) {
                for (const auto & row : common_memory_breakdown_rows(s->contexts[i].get())) {
                    if (i == 0) weights += row.model;
                    contexts += row.context;
                    compute += row.compute;
                }
            }
            std::fprintf(stderr, "littlebit_model_bytes=%zu context_bytes=%zu compute_bytes=%zu\n",
                         weights, contexts, compute);
            std::fflush(stderr);
        }
    });
    return ok ? s.release() : nullptr;
}

void lf_close(Session * s) noexcept {
    delete s;
    llama_backend_free();
}

bool lf_prompt(Session * s, const char * request, const char ** prompt, size_t * length) noexcept {
    return checked([&] {
        if (!s->templates) s->templates = common_chat_templates_init(s->model.get(), "");
        require(s->templates != nullptr, "Cannot initialize model chat template");
        const auto body = json::parse(request);
        common_chat_templates_inputs inputs;
        for (const auto & message : body.at("messages")) {
            common_chat_msg m;
            m.role = message.at("role").get<std::string>();
            m.content = message.at("content").get<std::string>();
            if (m.role == "assistant") {
                m.reasoning_content = message.value("reasoning_content", std::string{});
            }
            inputs.messages.push_back(std::move(m));
        }
        if (body.contains("chat_template_kwargs")) {
            const auto & kwargs = body.at("chat_template_kwargs");
            if (kwargs.contains("enable_thinking")) {
                inputs.enable_thinking = kwargs.at("enable_thinking");
            }
            for (const auto & kv : kwargs.items()) {
                inputs.chat_template_kwargs[kv.key()] = kv.value().dump();
            }
        }
        s->text = common_chat_templates_apply(s->templates.get(), inputs).prompt.str();
        *prompt = s->text.data();
        *length = s->text.size();
    });
}

bool lf_tokens(Session * s, const char * text, int length, bool add, bool special,
               const int ** tokens, size_t * count) noexcept {
    return checked([&] {
        int n = llama_tokenize(s->vocab, text, length, nullptr, 0, add, special);
        require(n <= 0 && n >= -16777216, "Prompt too large");
        s->tokens.resize(-n);
        if (n) {
            n = llama_tokenize(s->vocab, text, length, s->tokens.data(), -n, add, special);
            require(n >= 0, "Tokenization failed");
        }
        *count = n;
        *tokens = s->tokens.data();
    });
}

bool lf_begin(Session * s, const char * request, const int * tokens, size_t n) noexcept {
    return checked([&] {
        for (auto & ctx : s->contexts) llama_memory_clear(llama_get_memory(ctx.get()), true);
        const auto b = json::parse(request);
        common_params_sampling p;
        p.seed = b.value("seed", LLAMA_DEFAULT_SEED);
        p.temp = b.value("temperature", p.temp);
        p.top_p = b.value("top_p", p.top_p);
        p.top_k = b.value("top_k", p.top_k);
        p.min_p = b.value("min_p", p.min_p);
        p.typ_p = b.value("typical_p", p.typ_p);
        p.penalty_last_n = b.value("repeat_last_n", p.penalty_last_n);
        p.penalty_repeat = b.value("repeat_penalty", p.penalty_repeat);
        p.penalty_freq = b.value("frequency_penalty", p.penalty_freq);
        p.penalty_present = b.value("presence_penalty", p.penalty_present);
        p.dry_multiplier = b.value("dry_multiplier", p.dry_multiplier);
        p.dry_base = b.value("dry_base", p.dry_base);
        p.dry_allowed_length = b.value("dry_allowed_length", p.dry_allowed_length);
        p.dry_penalty_last_n = b.value("dry_penalty_last_n", p.dry_penalty_last_n);
        p.xtc_probability = b.value("xtc_probability", p.xtc_probability);
        p.xtc_threshold = b.value("xtc_threshold", p.xtc_threshold);
        p.mirostat = b.value("mirostat", p.mirostat);
        p.mirostat_tau = b.value("mirostat_tau", p.mirostat_tau);
        p.mirostat_eta = b.value("mirostat_eta", p.mirostat_eta);
        s->sampler.reset(common_sampler_init(s->model.get(), p));
        require(s->sampler != nullptr, "Cannot initialize sampler");
        for (size_t i = 0; i < n; ++i) common_sampler_accept(s->sampler.get(), tokens[i], false);
    });
}

// On return, hidden contains either all n rows (between passes) or just the last row.
bool lf_decode(Session * s, unsigned pass, int position, int n, const int * ids,
               const float * embeddings, float * hidden, bool all) noexcept {
    return checked([&] {
        auto * ctx = s->contexts.at(pass).get();
        auto * batch = s->batches.at(pass).get();
        llama_batch_ext_clear(batch);
        for (int i = 0; i < n; ++i) {
            llama_pos pos = position + i;
            int row = ids ? llama_batch_ext_add_token(batch, 0, ids[i]) :
                llama_batch_ext_add_embd(batch, 0, {embeddings + size_t(i) * s->width, 1, size_t(s->width)});
            require(row >= 0 && llama_batch_ext_set_pos(batch, row, &pos), "Cannot set batch position");
            require(llama_batch_ext_set_output_logits(batch, row, all || i == n - 1), "Batch output failed");
        }
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "GGUF decode failed");
        for (int i = 0; i < (all ? n : 1); ++i) {
            const auto * row = llama_get_embeddings_ith(ctx, all ? i : -1);
            require(row, "Decoder did not expose hidden states");
            std::copy_n(row, s->width, hidden + size_t(i) * s->width);
        }
    });
}

bool lf_logits(Session * s, float * output) noexcept {
    return checked([&] {
        auto * logits = llama_get_logits_ith(s->contexts.back().get(), -1);
        require(logits, "Decoder did not expose logits");
        std::copy_n(logits, s->n_vocab, output);
    });
}

bool lf_sample(Session * s, int * token, bool * end) noexcept {
    return checked([&] {
        *token = common_sampler_sample(s->sampler.get(), s->contexts.back().get(), -1);
        require(*token >= 0 && *token < s->n_vocab, "Invalid sampled token");
        common_sampler_accept(s->sampler.get(), *token, true);
        *end = llama_vocab_is_eog(s->vocab, *token);
    });
}

bool lf_piece(Session * s, int id, const char ** piece, size_t * length) noexcept {
    return checked([&] {
        require(id >= 0 && id < s->n_vocab, "Token ID outside vocabulary");
        s->text.resize(256);
        int n = llama_token_to_piece(s->vocab, id, s->text.data(), 256, 0, true);
        if (n < 0) {
            require(n > -16777216, "Token piece too large");
            s->text.resize(-n);
            n = llama_token_to_piece(s->vocab, id, s->text.data(), -n, 0, true);
        }
        require(n >= 0, "Cannot decode token piece");
        *piece = s->text.data();
        *length = n;
    });
}
}
