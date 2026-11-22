#pragma once

#include <stddef.h>

#if defined(__AVX512F__) && defined(GGML_USE_IQK_MULMAT)
enum { MINI_DELTA_HEAD = 128 };

void mini_delta_decode_128(int heads, int gqa_ratio, int repeat_type,
                           size_t value_stride, const float *q, const float *k,
                           const float *v, const float *g, const float *beta,
                           const float *state_in, float *output, float *state_out,
                           int worker, int workers);
#endif
