#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__) && defined(__F16C__)
#define MINI_Q8_GROUPED_ATTENTION 1

#include <cstdint>

struct ggml_tensor;

bool mini_q8_attention_group(const ggml_tensor * dst, int64_t ic_start, int64_t ic_end,
                             float * partials, int64_t partial_stride);
#else
#define MINI_Q8_GROUPED_ATTENTION 0
#endif
