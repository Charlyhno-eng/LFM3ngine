#pragma once

#include <stdbool.h>
#include <stdint.h>

#if defined(__AVX512F__) && defined(__F16C__) && !defined(__AVX512FP16__)
#define MINI_F16_GROUPED_ATTENTION 1

struct ggml_tensor;

#ifdef __cplusplus
extern "C"
#endif
bool mini_f16_attention_group(const struct ggml_tensor *dst, int worker, int workers,
                              int64_t chunk_size, float *partials);
#else
#define MINI_F16_GROUPED_ATTENTION 0
#endif
