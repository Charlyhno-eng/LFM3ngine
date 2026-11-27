#ifndef MINI_LFM_CHAT_SAMPLER_H
#define MINI_LFM_CHAT_SAMPLER_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { PENALTY_WINDOW = 64 };

struct llama_sampler *mini_chat_sampler_init(const struct llama_vocab *vocab, uint32_t seed, bool greedy);
llama_token mini_chat_sampler_sample(struct llama_sampler *chain, struct llama_context *ctx, int32_t index);

#ifdef __cplusplus
}
#endif

#endif
