#include "ik_delta.h"

#if defined(__AVX512F__) && defined(GGML_USE_IQK_MULMAT)
#include <immintrin.h>
#include <math.h>

void mini_delta_decode_128(int heads, int gqa_ratio, int repeat_type,
                           size_t value_stride, const float *q, const float *k,
                           const float *v, const float *g, const float *beta,
                           const float *state_in, float *output, float *state_out,
                           int worker, int workers)
{
    enum { HEAD = MINI_DELTA_HEAD, LANES = 16, VECTORS = HEAD / LANES };
    const int heads_per_worker = (heads + workers - 1) / workers;
    const int begin = worker * heads_per_worker;
    const int end = heads - begin < heads_per_worker ? heads : begin + heads_per_worker;
    const float scale = 1.0f / sqrtf((float)HEAD);
    const __m512 state_min = _mm512_set1_ps(-1e6f);
    const __m512 state_max = _mm512_set1_ps(1e6f);

    for (int h = begin; h < end; ++h) {
        const size_t qk_head = repeat_type == 0 ? h / gqa_ratio : h % (heads / gqa_ratio);
        const float *query = q + qk_head * HEAD;
        const float *key = k + qk_head * HEAD;
        const float *value = v + h * value_stride;
        const float *old_state = state_in + (size_t)h * HEAD * HEAD;
        float *new_state = state_out + (size_t)h * HEAD * HEAD;

        __m512 key_query = _mm512_setzero_ps();
        for (int row = 0; row < HEAD; row += LANES) {
            key_query = _mm512_fmadd_ps(_mm512_loadu_ps(key + row),
                                        _mm512_loadu_ps(query + row), key_query);
        }
        const float beta_val = 1.0f / (1.0f + expf(-beta[h]));
        const float decay = expf(fminf(g[h], 50.0f));
        const __m512 beta_vec = _mm512_set1_ps(beta_val);
        const __m512 beta_decay = _mm512_set1_ps(beta_val * decay);
        const __m512 decay_scale = _mm512_set1_ps(decay * scale);
        const __m512 attn = _mm512_set1_ps(_mm512_reduce_add_ps(key_query) * scale);
        const __m512 decay_vec = _mm512_set1_ps(decay);

        // The single-token path can read input state through both passes.
        // Finish the read-only projections before updating any in-place state.
        __m512 state_key[VECTORS] = {0};
        __m512 state_query[VECTORS] = {0};
        for (int col = 0; col < HEAD; ++col) {
            const __m512 key_col = _mm512_set1_ps(key[col]);
            const __m512 query_col = _mm512_set1_ps(query[col]);
            for (int lane = 0; lane < VECTORS; ++lane) {
                const __m512 state = _mm512_loadu_ps(old_state + col * HEAD + lane * LANES);
                state_key[lane] = _mm512_fmadd_ps(state, key_col, state_key[lane]);
                state_query[lane] = _mm512_fmadd_ps(state, query_col, state_query[lane]);
            }
        }

        for (int lane = 0; lane < VECTORS; ++lane) {
            const int offset = lane * LANES;
            const __m512 v_local = _mm512_loadu_ps(value + offset);
            state_key[lane] = _mm512_sub_ps(_mm512_mul_ps(v_local, beta_vec),
                                            _mm512_mul_ps(state_key[lane], beta_decay));
            const __m512 out = _mm512_fmadd_ps(state_key[lane], attn,
                                              _mm512_mul_ps(state_query[lane], decay_scale));
            _mm512_storeu_ps(output + (size_t)h * HEAD + offset, out);
        }

        for (int col = 0; col < HEAD; ++col) {
            const __m512 key_col = _mm512_set1_ps(key[col]);
            for (int lane = 0; lane < VECTORS; ++lane) {
                const size_t offset = col * HEAD + lane * LANES;
                const __m512 old = _mm512_loadu_ps(old_state + offset);
                const __m512 next = _mm512_fmadd_ps(state_key[lane], key_col, _mm512_mul_ps(old, decay_vec));
                const __m512 clamped = _mm512_max_ps(state_min, _mm512_min_ps(state_max, next));
                _mm512_storeu_ps(new_state + offset, clamped);
            }
        }
    }
}
#endif
