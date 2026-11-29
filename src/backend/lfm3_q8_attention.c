#include "lfm3_q8_attention.h"

#if MINI_Q8_GROUPED_ATTENTION
#include "vec.h"

#include <math.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

static inline float mini_q8_dot_sum(__m256 v)
{
    // Keep the reduction order of ggml_vec_dot_q8_0_q8_0.
    __m128 sum = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    return _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)));
}

static inline __m512i mini_q8_join_queries(const block_q8_0 *first, const block_q8_0 *second)
{
    const __m256i lo = _mm256_loadu_si256((const __m256i *)(first->qs));
    const __m256i hi = _mm256_loadu_si256((const __m256i *)(second->qs));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

// Decode one position. Four query heads share each K/V row and keep their own
// online softmax state. Write the same partials consumed by ggml's reducer.
// The grouping is inspired by OpenSet LLM's attn-fast.inc.
bool mini_q8_attention_group(
        const struct ggml_tensor *dst, int64_t ic_start, int64_t ic_end, float *partials, int64_t partial_stride)
{
    enum { group_size = 4 };
    enum { head_size = 128 };
    enum { blocks = head_size / QK8_0 };
    const struct ggml_tensor *q = dst->src[0];
    const struct ggml_tensor *k = dst->src[1];
    const struct ggml_tensor *v = dst->src[2];
    const struct ggml_tensor *mask = dst->src[3];
    if (k->ne[0] != head_size || v->ne[0] != head_size ||
        k->ne[2] != v->ne[2] || q->ne[2] != group_size * k->ne[2] || dst->src[4] ||
        ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f ||
        (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->nb[0] != sizeof(ggml_fp16_t)))) {
        return false;
    }

    const ggml_fp16_t *mask_row = mask ? mask->data : NULL;
    const float scale = ggml_get_op_params_f32(dst, 0);
    const ggml_from_float_t quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const __m512i sign_bit = _mm512_set1_epi8(-128);
    for (int64_t kv_head = 0; kv_head < k->ne[2]; ++kv_head) {
        const int64_t first_head = kv_head * group_size;
        block_q8_0 query[group_size][blocks];
        float maxima[group_size], sums[group_size] = {0};
        _Alignas(64) float accumulators[group_size][head_size] = {0};
        for (int h = 0; h < group_size; ++h) {
            maxima[h] = -INFINITY;
            const char *row = (const char *)(q->data) + (first_head + h) * q->nb[2];
            quantize((const float *)(row), query[h], head_size);
        }

        // Each half holds one query's Q8_0 block with 128 added to each
        // byte so VNNI can read the queries as unsigned.
        __m512i query_pairs[blocks][group_size / 2];
        __m512 query_scales[blocks][group_size / 2];
        for (int block = 0; block < blocks; ++block) {
            for (int pair = 0; pair < group_size / 2; ++pair) {
                const block_q8_0 *first = &query[2 * pair][block];
                const block_q8_0 *second = &query[2 * pair + 1][block];
                query_pairs[block][pair] = _mm512_xor_si512(mini_q8_join_queries(first, second), sign_bit);
                query_scales[block][pair] = _mm512_mask_blend_ps(
                    0xff00, _mm512_set1_ps(_cvtsh_ss(first->d)), _mm512_set1_ps(_cvtsh_ss(second->d)));
            }
        }

        const char *k_base = (const char *)(k->data) + kv_head * k->nb[2];
        const char *v_base = (const char *)(v->data) + kv_head * v->nb[2];
        for (int64_t ic = ic_start; ic < ic_end; ++ic) {
            const float mv = mask_row ? _cvtsh_ss(mask_row[ic]) : 0.0f;
            if (mv == -INFINITY) {
                continue;
            }

            const block_q8_0 *k_row = (const block_q8_0 *)(k_base + ic * k->nb[1]);
            __m512 dot[group_size / 2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
            for (int block = 0; block < blocks; ++block) {
                const __m256i *key_bytes = (const __m256i *)(k_row[block].qs);
                const __m512i key = _mm512_broadcast_i64x4(_mm256_loadu_si256(key_bytes));
                // Both query pairs share the subtraction of 128 * sum(key)
                // in each four-byte dot product.
                const __m512i correction = _mm512_sub_epi32(_mm512_setzero_si512(),
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), sign_bit, key));
                const __m512 key_scale = _mm512_set1_ps(_cvtsh_ss(k_row[block].d));
                for (int pair = 0; pair < group_size / 2; ++pair) {
                    const __m512i quant = query_pairs[block][pair];
                    const __m512i products = _mm512_dpbusd_epi32(correction, quant, key);
                    dot[pair] = _mm512_fmadd_ps(_mm512_mul_ps(key_scale, query_scales[block][pair]),
                                               _mm512_cvtepi32_ps(products), dot[pair]);
                }
            }

            float scores[group_size];
            for (int pair = 0; pair < group_size / 2; ++pair) {
                scores[2 * pair] = mini_q8_dot_sum(_mm512_castps512_ps256(dot[pair]));
                scores[2 * pair + 1] = mini_q8_dot_sum(
                    _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(dot[pair]), 1)));
            }
            __m512 weights[group_size];
            for (int h = 0; h < group_size; ++h) {
                const float s = scores[h] * scale + mv;
                float ms = 1.0f;
                float vs = 1.0f;
                if (s > maxima[h]) {
                    ms = expf(maxima[h] - s);
                    maxima[h] = s;
                    ggml_vec_scale_f32(head_size, accumulators[h], ms);
                } else {
                    vs = expf(s - maxima[h]);
                }
                sums[h] = sums[h] * ms + vs;
                weights[h] = _mm512_set1_ps(vs);
            }

            const block_q8_0 *v_row = (const block_q8_0 *)(v_base + ic * v->nb[1]);
            for (int block = 0; block < blocks; ++block) {
                const __m512 d = _mm512_set1_ps(_cvtsh_ss(v_row[block].d));
                for (int lane = 0; lane < QK8_0; lane += 16) {
                    const __m128i *value_bytes = (const __m128i *)(v_row[block].qs + lane);
                    const __m128i quant = _mm_loadu_si128(value_bytes);
                    const __m512 values = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(quant)));
                    for (int h = 0; h < group_size; ++h) {
                        float *out = accumulators[h] + block * QK8_0 + lane;
                        _mm512_store_ps(out, _mm512_fmadd_ps(values, weights[h], _mm512_load_ps(out)));
                    }
                }
            }
        }

        for (int h = 0; h < group_size; ++h) {
            float *partial = partials + (first_head + h) * partial_stride;
            partial[0] = maxima[h];
            partial[1] = sums[h];
            memcpy(partial + 2, accumulators[h], sizeof(accumulators[h]));
        }
    }
    return true;
}
#endif
