#pragma once

#if defined(__AVX512F__) && defined(__F16C__) && !defined(__AVX512FP16__)
#define MINI_F16_GROUPED_ATTENTION 1

#include <cstdint>

struct ggml_tensor;

bool mini_f16_attention_group(const ggml_tensor * dst, int worker, int workers,
                              int64_t chunk_size, float * partials);
#else
#define MINI_F16_GROUPED_ATTENTION 0
#endif
