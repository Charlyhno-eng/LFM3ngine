#include "lfm_chat_sampler.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace {

constexpr size_t top_k = 50;
constexpr size_t shortlist_size = top_k + PENALTY_WINDOW;
constexpr size_t candidate_capacity = 256;
enum SamplerStep { penalties, rank, temperature, draw, step_count };

bool shortlist_logits(llama_sampler *chain, const float *logits, llama_token vocab_size,
                      llama_token_data (&candidates)[candidate_capacity]) {
    const auto higher = [](const llama_token_data &a, const llama_token_data &b) {
        return a.logit > b.logit;
    };
    size_t count = 0;
    float cutoff = -std::numeric_limits<float>::infinity();
    for (llama_token id = 0; id < vocab_size; ++id) {
        const float score = logits[id];
        if (score <= cutoff) {
            continue;
        }
        if (std::isnan(score)) {
            return false;
        }
        candidates[count++] = {id, score, 0.0f};
        if (count == candidate_capacity) {
            std::partial_sort(candidates, candidates + shortlist_size + 1, candidates + count, higher);
            count = shortlist_size + 1;
            cutoff = candidates[shortlist_size].logit;
        }
    }
    if (count <= shortlist_size) {
        return false;
    }
    std::partial_sort(candidates, candidates + shortlist_size + 1, candidates + count, higher);
    const float best_discarded = candidates[shortlist_size].logit;

    // The repeat penalty can only lower the scores of at most PENALTY_WINDOW
    // tokens. Keep one extra raw score to check the cutoff after penalties.
    llama_token_data_array shortlisted{candidates, shortlist_size, -1, true};
    llama_sampler_apply(llama_sampler_chain_get(chain, penalties), &shortlisted);
    std::partial_sort(candidates, candidates + top_k + 1, candidates + shortlist_size, higher);
    if (candidates[top_k - 1].logit <= best_discarded) {
        return false;
    }
    // The full top-k sampler has its own ordering for equal logits.
    for (size_t i = 1; i <= top_k; ++i) {
        if (candidates[i - 1].logit == candidates[i].logit) {
            return false;
        }
    }
    return true;
}

} // namespace

llama_sampler *mini_chat_sampler_init(const llama_vocab *vocab, uint32_t seed, bool greedy) {
    auto params = llama_sampler_chain_default_params();
    params.no_perf = true;
    auto *chain = llama_sampler_chain_init(params);
    if (greedy) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        return chain;
    }

    // LiquidAI's general chat defaults for LFM3. shortlist_logits relies on
    // this repeat penalty and its history length.
    const int size = llama_vocab_n_tokens(vocab);
    llama_sampler_chain_add(chain, llama_sampler_init_penalties(size, PENALTY_WINDOW, 1.1f, 0.0f, 0.0f));
    llama_sampler_chain_add(chain, llama_sampler_init_top_k(static_cast<int>(top_k)));
    llama_sampler_chain_add(chain, llama_sampler_init_temp(0.1f));
    llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
    return chain;
}

llama_token mini_chat_sampler_sample(llama_sampler *chain, llama_context *ctx, int32_t index) {
    if (llama_sampler_chain_n(chain) != step_count) {
        return llama_sampler_sample(chain, ctx, index);
    }

    // Mini runs the sampler on the host against the logits of each output.
    const float *logits = llama_get_logits_ith(ctx, index);
    const auto *vocab = llama_model_get_vocab(llama_get_model(ctx));
    const llama_token vocab_size = llama_vocab_n_tokens(vocab);
    llama_token_data candidates[candidate_capacity];
    if (!logits || !shortlist_logits(chain, logits, vocab_size, candidates)) {
        return llama_sampler_sample(chain, ctx, index);
    }

    llama_token_data_array selected{candidates, top_k, -1, true};
    llama_sampler_apply(llama_sampler_chain_get(chain, temperature), &selected);
    llama_sampler_apply(llama_sampler_chain_get(chain, draw), &selected);
    GGML_ASSERT(selected.selected >= 0 && selected.selected < static_cast<int64_t>(selected.size));
    const llama_token token = selected.data[selected.selected].id;
    llama_sampler_accept(chain, token);
    return token;
}
