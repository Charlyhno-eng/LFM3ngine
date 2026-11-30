#pragma once

#include <stdbool.h>
#include <stdint.h>

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__F16C__)
#define MINI_Q8_GROUPED_ATTENTION 1

struct ggml_tensor;

#ifdef __cplusplus
extern "C"
#endif
bool mini_q8_attention_group(const struct ggml_tensor *dst, int64_t ic_start, int64_t ic_end,
                             float *partials, int64_t partial_stride);
#ifdef __cplusplus
extern "C"
#endif
bool mini_q8_attention_short(const struct ggml_tensor *dst, int worker, int workers,
                             int64_t chunk_size, float *partials);
#else
#define MINI_Q8_GROUPED_ATTENTION 0
#endif
