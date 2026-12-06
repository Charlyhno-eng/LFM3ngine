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

enum { group_size = 4, head_size = 128, blocks = head_size / QK8_0 };
enum { max_kv_heads = 4, tile_size = 256, wide_tile_size = 32, partial_size = 2 + head_size };
struct attention_group {
    __m512i queries[blocks][group_size / 2];
    __m512i corrections[blocks][group_size / 2];
    __m512 scales[blocks][group_size / 2];
    float maxima[group_size];
    float sums[group_size];
    _Alignas(64) float accumulators[group_size][head_size];
};

#if defined(__GLIBC__) && defined(__AVX512VL__) && defined(__FMA__)
#define MINI_Q8_WIDE_SOFTMAX 1
#else
#define MINI_Q8_WIDE_SOFTMAX 0
#endif

#if MINI_Q8_WIDE_SOFTMAX
static inline __m128 mini_q8_exp4(__m128 x)
{
    // Reduce exp(x) to 2^exponent * exp(r), with |r| <= log(2)/2.
    const __m256d input = _mm256_cvtps_pd(x);
    const __m256d exponent = _mm256_round_pd(_mm256_mul_pd(input, _mm256_set1_pd(0x1.71547652b82fep+0)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r = _mm256_fnmadd_pd(exponent, _mm256_set1_pd(0x1.62e42fefa39efp-1), input);
    const __m256d square = _mm256_mul_pd(r, r);
    const __m256d fourth = _mm256_mul_pd(square, square);
    const __m256d p1 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 6), _mm256_set1_pd(1.0 / 2));
    const __m256d p2 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 120), _mm256_set1_pd(1.0 / 24));
    const __m256d p3 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 5040), _mm256_set1_pd(1.0 / 720));
    const __m256d p4 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 362880), _mm256_set1_pd(1.0 / 40320));
    const __m256d tail = _mm256_fmadd_pd(fourth, p4, _mm256_fmadd_pd(square, p3, p2));
    const __m256d mantissa = _mm256_fmadd_pd(square, _mm256_fmadd_pd(square, tail, p1),
        _mm256_add_pd(_mm256_set1_pd(1.0), r));
    const __m256d wide = _mm256_scalef_pd(mantissa, exponent);
    const __m128 rounded = _mm256_cvtpd_ps(wide);

    // A normal float discards 29 bits of the double significand. Use
    // expf within 1/128 ULP of halfway. This covers the polynomial's
    // truncation error and the glibc expf nearest-rounding error bound.
    const int64_t halfway = INT64_C(1) << 28;
    const int64_t guard = INT64_C(1) << 22;
    const __m256i discarded = _mm256_and_si256(_mm256_castpd_si256(wide), _mm256_set1_epi64x(2 * halfway - 1));
    const __m256i distance = _mm256_sub_epi64(discarded, _mm256_set1_epi64x(halfway - guard));
    unsigned near_tie = _mm256_cmp_epu64_mask(distance, _mm256_set1_epi64x(2 * guard), _MM_CMPINT_LE);
    if (!near_tie) {
        return rounded;
    }
    float args[group_size];
    float values[group_size];
    _mm_storeu_ps(args, x);
    _mm_storeu_ps(values, rounded);
    do {
        const int head = __builtin_ctz(near_tie);
        values[head] = expf(args[head]);
        near_tie &= near_tie - 1;
    } while (near_tie);
    return _mm_loadu_ps(values);
}

static inline __m256 mini_q8_exp8(__m256 x)
{
    // Reduce exp(x) to 2^exponent * exp(r), with |r| <= log(2)/2.
    const __m512d input = _mm512_cvtps_pd(x);
    const __m512d exponent = _mm512_roundscale_pd(_mm512_mul_pd(input, _mm512_set1_pd(0x1.71547652b82fep+0)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d r = _mm512_fnmadd_pd(exponent, _mm512_set1_pd(0x1.62e42fefa39efp-1), input);
    const __m512d square = _mm512_mul_pd(r, r);
    const __m512d fourth = _mm512_mul_pd(square, square);
    // Seventh-degree Chebyshev interpolant on [-log(2)/2, log(2)/2].
    const __m512d p0 = _mm512_fmadd_pd(r,
        _mm512_set1_pd(0x1.fffffffff6107p-1), _mm512_set1_pd(0x1.ffffffffa713dp-1));
    const __m512d p1 = _mm512_fmadd_pd(r,
        _mm512_set1_pd(0x1.5555557e8093ep-3), _mm512_set1_pd(0x1.0000005c89a11p-1));
    const __m512d p2 = _mm512_fmadd_pd(r,
        _mm512_set1_pd(0x1.1110a6126b81fp-7), _mm512_set1_pd(0x1.555464a14e0e9p-5));
    const __m512d p3 = _mm512_fmadd_pd(r,
        _mm512_set1_pd(0x1.a17e0583140c1p-13), _mm512_set1_pd(0x1.6da752d72cd8cp-10));
    const __m512d low = _mm512_fmadd_pd(square, p1, p0);
    const __m512d high = _mm512_fmadd_pd(square, p3, p2);
    const __m512d mantissa = _mm512_fmadd_pd(fourth, high, low);
    const __m512d wide = _mm512_scalef_pd(mantissa, exponent);
    const __m256 rounded = _mm512_cvtpd_ps(wide);

    // A normal float discards 29 bits of the double significand. Use
    // expf within 1/128 ULP of halfway. This covers the polynomial's
    // approximation error and the glibc expf nearest-rounding error bound.
    const int64_t halfway = INT64_C(1) << 28;
    const int64_t guard = INT64_C(1) << 22;
    const __m512i discarded = _mm512_and_si512(_mm512_castpd_si512(wide), _mm512_set1_epi64(2 * halfway - 1));
    const __m512i distance = _mm512_sub_epi64(discarded, _mm512_set1_epi64(halfway - guard));
    unsigned near_tie = _mm512_cmp_epu64_mask(distance, _mm512_set1_epi64(2 * guard), _MM_CMPINT_LE);
    if (!near_tie) {
        return rounded;
    }
    float args[2 * group_size];
    float values[2 * group_size];
    _mm256_storeu_ps(args, x);
    _mm256_storeu_ps(values, rounded);
    do {
        const int lane = __builtin_ctz(near_tie);
        values[lane] = expf(args[lane]);
        near_tie &= near_tie - 1;
    } while (near_tie);
    return _mm256_loadu_ps(values);
}

static inline bool mini_q8_can_pair(__m128 logits, __m128 maxima, __m128 argument)
{
    // Keep the original maximum comparison, including when subtracting
    // nearby logits produces a flushed subnormal.
    return !_mm_cmp_ps_mask(logits, maxima, _CMP_NLE_UQ) &&
           !_mm_cmp_ps_mask(argument, _mm_set1_ps(-80.0f), _CMP_NGE_UQ);
}

static inline void mini_q8_broadcast_weights(__m128 weights, __m512 broadcast[group_size])
{
    const __m512 values = _mm512_broadcast_f32x4(weights);
    broadcast[0] = _mm512_shuffle_ps(values, values, 0x00);
    broadcast[1] = _mm512_shuffle_ps(values, values, 0x55);
    broadcast[2] = _mm512_shuffle_ps(values, values, 0xaa);
    broadcast[3] = _mm512_shuffle_ps(values, values, 0xff);
}

static inline bool mini_q8_softmax4(struct attention_group *state, const float scores[group_size],
                                   float scale, float mask, __m512 weights[group_size])
{
    const __m128 logits = _mm_fmadd_ps(_mm_loadu_ps(scores), _mm_set1_ps(scale), _mm_set1_ps(mask));
    const __m128 maxima = _mm_loadu_ps(state->maxima);
    const __mmask8 increased = _mm_cmp_ps_mask(logits, maxima, _CMP_GT_OQ);
    const __m128 delta = _mm_sub_ps(logits, maxima);
    const __m128 argument = _mm_mask_sub_ps(delta, increased, maxima, logits);
    // Leave initial -infinity maxima and results near underflow to scalar expf.
    if (_mm_cmp_ps_mask(argument, _mm_set1_ps(-80.0f), _CMP_NGE_UQ)) {
        return false;
    }

    const __m128 one = _mm_set1_ps(1.0f);
    const __m128 factors = mini_q8_exp4(argument);
    const __m128 value_weights = _mm_mask_mov_ps(factors, increased, one);
    const __m128 previous_weights = _mm_mask_mov_ps(one, increased, factors);
    _mm_storeu_ps(state->sums, _mm_fmadd_ps(_mm_loadu_ps(state->sums), previous_weights, value_weights));
    if (increased) {
        _mm_storeu_ps(state->maxima, _mm_mask_mov_ps(maxima, increased, logits));
        float factor[group_size];
        _mm_storeu_ps(factor, factors);
        for (int h = 0; h < group_size; ++h) {
            if (increased & (1u << h)) {
                ggml_vec_scale_f32(head_size, state->accumulators[h], factor[h]);
            }
        }
    }
    mini_q8_broadcast_weights(value_weights, weights);
    return true;
}
#endif

static inline __attribute__((always_inline))
void mini_q8_attention_scores(const struct attention_group *state, const block_q8_0 *k_row,
                              __m512i sign_bit, float scores[group_size])
{
    __m512 dot[group_size / 2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int block = 0; block < blocks; ++block) {
        const __m256i *key_bytes = (const __m256i *)(k_row[block].qs);
        const __m256i biased_key = _mm256_xor_si256(_mm256_loadu_si256(key_bytes),
                                                  _mm512_castsi512_si256(sign_bit));
        const __m512i key = _mm512_broadcast_i64x4(biased_key);
        const __m512 key_scale = _mm512_set1_ps(_cvtsh_ss(k_row[block].d));
        for (int pair = 0; pair < group_size / 2; ++pair) {
            const __m512i quant = state->queries[block][pair];
            const __m512i products = _mm512_dpbusd_epi32(state->corrections[block][pair], key, quant);
            dot[pair] = _mm512_fmadd_ps(_mm512_mul_ps(key_scale, state->scales[block][pair]),
                                       _mm512_cvtepi32_ps(products), dot[pair]);
        }
    }

    for (int pair = 0; pair < group_size / 2; ++pair) {
        scores[2 * pair] = mini_q8_dot_sum(_mm512_castps512_ps256(dot[pair]));
        scores[2 * pair + 1] = mini_q8_dot_sum(
            _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(dot[pair]), 1)));
    }
}

static inline __attribute__((always_inline))
void mini_q8_attention_values(struct attention_group *state, const block_q8_0 *v_row,
                              const __m512 weights[group_size])
{
    for (int block = 0; block < blocks; ++block) {
        const __m512 d = _mm512_set1_ps(_cvtsh_ss(v_row[block].d));
        for (int lane = 0; lane < QK8_0; lane += 16) {
            const __m128i *value_bytes = (const __m128i *)(v_row[block].qs + lane);
            const __m128i quant = _mm_loadu_si128(value_bytes);
            const __m512 values = _mm512_mul_ps(d, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(quant)));
            for (int h = 0; h < group_size; ++h) {
                float *out = state->accumulators[h] + block * QK8_0 + lane;
                _mm512_store_ps(out, _mm512_fmadd_ps(values, weights[h], _mm512_load_ps(out)));
            }
        }
    }
}

#if MINI_Q8_WIDE_SOFTMAX
static inline __attribute__((always_inline))
void mini_q8_attention_value_pair(struct attention_group *state, const block_q8_0 *first,
                                  const block_q8_0 *second, __m128 first_factors, __m128 second_factors)
{
    __m512 first_weights[group_size];
    __m512 second_weights[group_size];
    mini_q8_broadcast_weights(first_factors, first_weights);
    mini_q8_broadcast_weights(second_factors, second_weights);
    // Keep the two FMAs in position order, with only one load and store of
    // each accumulator. Neither position changes the softmax maximum.
    for (int block = 0; block < blocks; ++block) {
        const __m512 first_scale = _mm512_set1_ps(_cvtsh_ss(first[block].d));
        const __m512 second_scale = _mm512_set1_ps(_cvtsh_ss(second[block].d));
        for (int lane = 0; lane < QK8_0; lane += 16) {
            const __m128i first_quant = _mm_loadu_si128((const __m128i *)(first[block].qs + lane));
            const __m128i second_quant = _mm_loadu_si128((const __m128i *)(second[block].qs + lane));
            const __m512 first_values = _mm512_mul_ps(first_scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(first_quant)));
            const __m512 second_values = _mm512_mul_ps(second_scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(second_quant)));
            for (int h = 0; h < group_size; ++h) {
                float *out = state->accumulators[h] + block * QK8_0 + lane;
                const __m512 previous = _mm512_fmadd_ps(first_values, first_weights[h], _mm512_load_ps(out));
                _mm512_store_ps(out, _mm512_fmadd_ps(second_values, second_weights[h], previous));
            }
        }
    }
}
#endif

// Specialize the grouped and short paths so the short loop stays scalar.
#if MINI_Q8_WIDE_SOFTMAX
static inline __attribute__((always_inline))
#else
static
#endif
void mini_q8_attention_run(
        const struct ggml_tensor *dst, int64_t ic_start, int64_t ic_end,
        int64_t first_kv_head, int64_t group_count, float *partials, int64_t partial_stride,
        bool wide_softmax)
{
    const struct ggml_tensor *q = dst->src[0];
    const struct ggml_tensor *k = dst->src[1];
    const struct ggml_tensor *v = dst->src[2];
    const struct ggml_tensor *mask = dst->src[3];
    const ggml_fp16_t *mask_row = mask ? mask->data : NULL;
    const float scale = ggml_get_op_params_f32(dst, 0);
    const ggml_from_float_t quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
    const __m512i sign_bit = _mm512_set1_epi8(-128);
    const __m512i zero = _mm512_setzero_si512();
    struct attention_group states[max_kv_heads] = {0};
    for (int64_t group = 0; group < group_count; ++group) {
        const int64_t first_head = (first_kv_head + group) * group_size;
        block_q8_0 query[group_size][blocks];
        struct attention_group *state = &states[group];
        for (int h = 0; h < group_size; ++h) {
            state->maxima[h] = -INFINITY;
            const char *row = (const char *)(q->data) + (first_head + h) * q->nb[2];
            quantize((const float *)(row), query[h], head_size);
        }

        // Precompute the correction for the unsigned keys used by VNNI.
        for (int block = 0; block < blocks; ++block) {
            for (int pair = 0; pair < group_size / 2; ++pair) {
                const block_q8_0 *first = &query[2 * pair][block];
                const block_q8_0 *second = &query[2 * pair + 1][block];
                const __m512i queries = mini_q8_join_queries(first, second);
                state->queries[block][pair] = queries;
                state->corrections[block][pair] = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, sign_bit, queries));
                state->scales[block][pair] = _mm512_mask_blend_ps(
                    0xff00, _mm512_set1_ps(_cvtsh_ss(first->d)), _mm512_set1_ps(_cvtsh_ss(second->d)));
            }
        }
    }
    // Heads at each position share cache lines. For the wide softmax
    // path, 32 positions keep the K/V working set near 34 KiB for L1 reuse.
    const int64_t positions_per_tile = wide_softmax ? wide_tile_size : tile_size;
    for (int64_t start = ic_start; start < ic_end; start += positions_per_tile) {
        const int64_t limit = start + positions_per_tile;
        const int64_t end = limit < ic_end ? limit : ic_end;
        for (int64_t group = 0; group < group_count; ++group) {
            struct attention_group *state = &states[group];
            const int64_t kv_head = first_kv_head + group;
            const char *k_base = (const char *)(k->data) + kv_head * k->nb[2];
            const char *v_base = (const char *)(v->data) + kv_head * v->nb[2];
            for (int64_t ic = start; ic < end; ++ic) {
                const float mv = mask_row ? _cvtsh_ss(mask_row[ic]) : 0.0f;
                if (mv == -INFINITY) {
                    continue;
                }

                float scores[group_size];
                const block_q8_0 *k_row = (const block_q8_0 *)(k_base + ic * k->nb[1]);
                mini_q8_attention_scores(state, k_row, sign_bit, scores);

#if MINI_Q8_WIDE_SOFTMAX
                // Each head has the same maximum for both positions in
                // the common case. Share one exponential without changing
                // the order of the sums or weighted values.
                if (wide_softmax && ic + 1 < end) {
                    const float next_mask = mask_row ? _cvtsh_ss(mask_row[ic + 1]) : 0.0f;
                    const __m128 maxima = _mm_loadu_ps(state->maxima);
                    const __m128 logit_scale = _mm_set1_ps(scale);
                    const __m128 logits = _mm_fmadd_ps(_mm_loadu_ps(scores), logit_scale, _mm_set1_ps(mv));
                    const __m128 argument = _mm_sub_ps(logits, maxima);
                    if (mini_q8_can_pair(logits, maxima, argument) && next_mask != -INFINITY) {
                        float next_scores[group_size];
                        const block_q8_0 *next_k = (const block_q8_0 *)(k_base + (ic + 1) * k->nb[1]);
                        mini_q8_attention_scores(state, next_k, sign_bit, next_scores);
                        const __m128 next_logits = _mm_fmadd_ps(_mm_loadu_ps(next_scores), logit_scale,
                                                               _mm_set1_ps(next_mask));
                        const __m128 next_argument = _mm_sub_ps(next_logits, maxima);
                        if (mini_q8_can_pair(next_logits, maxima, next_argument)) {
                            const __m256 args = _mm256_insertf128_ps(_mm256_castps128_ps256(argument),
                                                                    next_argument, 1);
                            const __m256 factors = mini_q8_exp8(args);
                            const __m128 first = _mm256_castps256_ps128(factors);
                            const __m128 second = _mm256_extractf128_ps(factors, 1);
                            const __m128 first_sum = _mm_add_ps(_mm_loadu_ps(state->sums), first);
                            _mm_storeu_ps(state->sums, _mm_add_ps(first_sum, second));

                            const block_q8_0 *first_v = (const block_q8_0 *)(v_base + ic * v->nb[1]);
                            const block_q8_0 *second_v = (const block_q8_0 *)(v_base + (ic + 1) * v->nb[1]);
                            mini_q8_attention_value_pair(state, first_v, second_v, first, second);
                            ++ic;
                            continue;
                        }
                    }
                }
#endif
                __m512 weights[group_size];
#if MINI_Q8_WIDE_SOFTMAX
                if (!wide_softmax || !mini_q8_softmax4(state, scores, scale, mv, weights))
#endif
                {
                    for (int h = 0; h < group_size; ++h) {
                        const float s = scores[h] * scale + mv;
                        float ms = 1.0f;
                        float vs = 1.0f;
                        if (s > state->maxima[h]) {
                            ms = expf(state->maxima[h] - s);
                            state->maxima[h] = s;
                            ggml_vec_scale_f32(head_size, state->accumulators[h], ms);
                        } else {
                            vs = expf(s - state->maxima[h]);
                        }
                        state->sums[h] = state->sums[h] * ms + vs;
                        weights[h] = _mm512_set1_ps(vs);
                    }
                }

                const block_q8_0 *v_row = (const block_q8_0 *)(v_base + ic * v->nb[1]);
                mini_q8_attention_values(state, v_row, weights);
            }
        }
    }

    for (int64_t group = 0; group < group_count; ++group) {
        const struct attention_group *state = &states[group];
        const int64_t first_head = (first_kv_head + group) * group_size;
        for (int h = 0; h < group_size; ++h) {
            float *partial = partials + (first_head + h) * partial_stride;
            partial[0] = state->maxima[h];
            partial[1] = state->sums[h];
            memcpy(partial + 2, state->accumulators[h], sizeof(state->accumulators[h]));
        }
    }
}

static bool mini_q8_can_group(const struct ggml_tensor *dst)
{
    const struct ggml_tensor *q = dst->src[0];
    const struct ggml_tensor *k = dst->src[1];
    const struct ggml_tensor *v = dst->src[2];
    const struct ggml_tensor *mask = dst->src[3];
    return k->ne[0] == head_size && v->ne[0] == head_size &&
           k->ne[2] == v->ne[2] && q->ne[2] == group_size * k->ne[2] && !dst->src[4] &&
           ggml_get_op_params_f32(dst, 1) == 0.0f && ggml_get_op_params_f32(dst, 2) == 0.0f &&
           (!mask || (mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && mask->nb[0] == sizeof(ggml_fp16_t)));
}

// Four query heads share each K/V row and keep their own softmax state.
// The grouping is inspired by OpenSet LLM's attn-fast.inc.
bool mini_q8_attention_group(
        const struct ggml_tensor *dst, int64_t ic_start, int64_t ic_end, float *partials, int64_t partial_stride)
{
    if (!mini_q8_can_group(dst)) {
        return false;
    }

    const struct ggml_tensor *k = dst->src[1];
    const int64_t kv_heads = k->ne[2];
#if MINI_Q8_WIDE_SOFTMAX
    const bool wide_softmax = k->ne[1] >= 4096 && _MM_GET_ROUNDING_MODE() == _MM_ROUND_NEAREST;
#else
    const bool wide_softmax = false;
#endif
    for (int64_t first = 0; first < kv_heads; first += max_kv_heads) {
        const int64_t remaining = kv_heads - first;
        const int64_t count = remaining < max_kv_heads ? remaining : max_kv_heads;
        mini_q8_attention_run(dst, ic_start, ic_end, first, count, partials, partial_stride, wide_softmax);
    }
    return true;
}

static bool mini_q8_is_padding_mask(const ggml_fp16_t *mask, int64_t length)
{
    if (!mask) {
        return true;
    }

    const __m512i negative_infinity = _mm512_set1_epi16((short)0xfc00);
    const __m512i zero = _mm512_setzero_si512();
    int64_t i = 0;
    for (; i + 32 <= length; i += 32) {
        const __m512i values = _mm512_loadu_si512(mask + i);
        if ((_mm512_cmpeq_epi16_mask(values, zero) |
             _mm512_cmpeq_epi16_mask(values, negative_infinity)) != UINT32_MAX) {
            return false;
        }
    }
    for (; i < length; ++i) {
        if (mask[i] != 0 && mask[i] != 0xfc00) {
            return false;
        }
    }
    return true;
}

static void mini_q8_attention_run_short(const struct ggml_tensor *dst, int64_t start, int64_t end,
                                        int worker, float *partials, int64_t stride)
{
    mini_q8_attention_run(dst, start, end, worker, 1, partials, stride, false);
}

bool mini_q8_attention_short(const struct ggml_tensor *dst, int worker, int workers,
                             int64_t chunk_size, float *partials)
{
    const struct ggml_tensor *k = dst->src[1];
    if (workers != max_kv_heads || k->ne[2] != workers ||
        dst->nb[1] != head_size * sizeof(float) || !mini_q8_can_group(dst)) {
        return false;
    }

    if (!partials) {
        const struct ggml_tensor *mask = dst->src[3];
        if (mask && !mini_q8_is_padding_mask(mask->data, k->ne[1])) {
            return false;
        }
        float local[max_kv_heads * group_size * partial_size];
        mini_q8_attention_run_short(dst, 0, k->ne[1], worker, local, partial_size);
        const int first_head = worker * group_size;
        for (int h = first_head; h < first_head + group_size; ++h) {
            const float *partial = local + h * partial_size;
            const float sum = partial[1];
            const __m512 inverse = _mm512_set1_ps(sum == 0.0f ? 0.0f : 1.0f / sum);
            float *row = (float *)((char *)dst->data + h * dst->nb[1]);
            for (int lane = 0; lane < head_size; lane += 16) {
                const __m512 value = _mm512_loadu_ps(partial + 2 + lane);
                _mm512_storeu_ps(row + lane, _mm512_mul_ps(value, inverse));
            }
        }
        return true;
    }

    // Give every worker the same mask while retaining the original reduction boundaries.
    for (int chunk = 0; chunk < workers; ++chunk) {
        const int64_t start = chunk * chunk_size;
        const int64_t limit = start + chunk_size;
        const int64_t end = limit < k->ne[1] ? limit : k->ne[1];
        mini_q8_attention_run_short(dst, start, end, worker,
                                    partials + chunk * partial_size, workers * partial_size);
    }
    return true;
}
#endif
