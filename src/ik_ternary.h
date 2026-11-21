#pragma once

#include "ggml.h"

// Unused type ID in the pinned IK revision. Used only for CPU weights in RAM.
#define MINI_TYPE_PQ2_COMPACT ((enum ggml_type)162)

enum { MINI_TERNARY_BLOCK = 128, MINI_TERNARY_BYTES = 28 };
// Private flash-attention op parameter in the pinned IK graph.
enum { MINI_ATTN_WORKERS_PARAM = 8, MINI_REFERENCE_WORKERS = 3 };

#ifdef __cplusplus
extern "C" {
#endif

bool mini_ternary_supported(void);
bool mini_ternary_can_pack(const struct ggml_tensor *tensor);
void mini_ternary_pack(const struct ggml_tensor *source, struct ggml_tensor *packed);
bool mini_ternary_repack(struct ggml_tensor *tensor);
void mini_ternary_matvec(const struct ggml_tensor *weights, const void *activation,
                         float *output, int worker, int workers);

#ifdef __cplusplus
}
#endif
