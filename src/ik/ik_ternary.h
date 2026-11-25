#pragma once

#include "ggml.h"

// Unused type ID in the pinned IK revision. Used only for CPU weights in RAM.
#define MINI_TYPE_PQ2_COMPACT ((enum ggml_type)162)

enum { MINI_TERNARY_BLOCK = 128, MINI_TERNARY_BYTES = 28 };
// Private flash-attention op parameter in the pinned IK graph.
enum { MINI_ATTN_WORKERS_PARAM = 8, MINI_REFERENCE_WORKERS = 3 };
// Private metadata for the experimental PQ2_0 tied output matvec.
enum {
    MINI_OUTPUT_LAYOUT_PARAM = 13,
    MINI_SHORTLIST_PARAM = 14,
    MINI_SHORTLIST_COLUMNS = 2048,
    MINI_SHORTLIST_VOCAB = 248320,
    MINI_SHORTLIST_SPECIAL_TOKENS = 512,
};

struct llama_model;

#ifdef __cplusplus
extern "C" {
#endif

bool mini_ternary_supported(void);
bool mini_ternary_can_pack(const struct ggml_tensor *tensor);
void mini_ternary_pack(const struct ggml_tensor *source, struct ggml_tensor *packed);
bool mini_ternary_repack(struct ggml_tensor *tensor);
void mini_ternary_enable_shortlist(struct llama_model *model);
void mini_ternary_matmul(const struct ggml_tensor *weights, const void *input,
                         size_t input_stride, void *output, size_t output_stride,
                         int64_t tokens, int worker, int workers);
void mini_hadamard_signed(struct ggml_tensor *output, int worker, int workers);

#ifdef __cplusplus
}
#endif

#if !defined(__cplusplus) && defined(__linux__) && defined(__x86_64__) && \
    (defined(__GNUC__) || defined(__clang__))
#include <stdatomic.h>
#define MINI_TERNARY_WORK_SHARING

void mini_ternary_matvec_shared(const struct ggml_tensor *weights, const void *input,
                                float *output, atomic_int *next_tile);
#endif
