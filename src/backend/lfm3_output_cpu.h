#pragma once

#include "lfm3_output.h"

#if MINI_X86_K_ROWS && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512VNNI__)
#define MINI_FAST_OUTPUT_KERNEL 1
#include "ggml-quants.h"

static inline void mini_expand_q6(const block_q6_K *input, __m512 *values) {
    const __m256i low_mask = _mm256_set1_epi8(0x0f);
    const __m256i high_mask = _mm256_set1_epi8(3);
    const __m512 factor = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(input->d));
    for (int half = 0; half < 2; ++half) {
        const uint8_t * low = input->ql + half * 64;
        const __m256i high = _mm256_loadu_si256((const __m256i *) (input->qh + half * 32));
#pragma GCC unroll 4
        for (int group = 0; group < 4; ++group) {
            const int lane = half * 8 + group * 2;
            const __m256i packed = _mm256_loadu_si256((const __m256i *) (low + (group % 2) * 32));
            const __m256i low_bits = _mm256_and_si256(_mm256_srli_epi16(packed, group >= 2 ? 4 : 0), low_mask);
            const __m256i high_bits = _mm256_and_si256(_mm256_srli_epi16(high, group * 2), high_mask);
            const __m256i levels = _mm256_sub_epi8(
                _mm256_or_si256(low_bits, _mm256_slli_epi16(high_bits, 4)), _mm256_set1_epi8(32));
            const __m512i scales = _mm512_mask_set1_epi16(
                _mm512_set1_epi16(input->scales[lane]), 0xffff0000, input->scales[lane + 1]);
            // The product fits in 12 significant bits, so multiplying it by the
            // 11-bit half-precision scale gives the same float as scalar Q6_K.
            const __m512i products = _mm512_mullo_epi16(_mm512_cvtepi8_epi16(levels), scales);
            const __m512 values0 = _mm512_mul_ps(factor, _mm512_cvtepi32_ps(
                _mm512_cvtepi16_epi32(_mm512_castsi512_si256(products))));
            const __m512 values1 = _mm512_mul_ps(factor, _mm512_cvtepi32_ps(
                _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(products, 1))));
            values[lane] = values0;
            values[lane + 1] = values1;
        }
    }
}

#if defined(__GFNI__)
#define MINI_Q3_DECODE 1
#include "lfm3_q3_decode.h"
#else
#define MINI_Q3_DECODE 0
#endif

enum {
    MINI_OUTPUT_WIDTH = 2048,
    MINI_OUTPUT_GROUP = QK_K,
    MINI_OUTPUT_GROUPS = MINI_OUTPUT_WIDTH / MINI_OUTPUT_GROUP,
    MINI_OUTPUT_SHORTLIST = 2048,
    MINI_OUTPUT_PREFIX = 6,
    MINI_OUTPUT_SUFFIX = MINI_OUTPUT_GROUPS - MINI_OUTPUT_PREFIX,
};

struct mini_output_block {
    uint8_t codes[MINI_OUTPUT_GROUP / 4];
    ggml_fp16_t scale;
};

struct mini_fast_output {
#if MINI_Q3_DECODE
    struct mini_q3_cache *q3;
#endif
    const struct ggml_tensor * source;
    struct mini_output_block * weights;
    int32_t eog[MINI_OUTPUT_MAX_EOG];
    size_t eog_count;
    bool split_rows;
    bool full_logits;
    mini_output_check check;
    void *check_data;
    bool shortlist_valid;
    const int32_t *allowed_rows;
    size_t allowed_count;
};

struct mini_output_candidate {
    float score;
    int row;
};
#else
#define MINI_FAST_OUTPUT_KERNEL 0
#endif

void mini_reset_decode_cache(struct ggml_threadpool *pool) {
#if MINI_FAST_OUTPUT_KERNEL && MINI_Q3_DECODE
    if (pool->fast_output) {
        mini_q3_free(pool->fast_output->q3);
        pool->fast_output->q3 = calloc(1, sizeof(*pool->fast_output->q3));
    }
#else
    (void)pool;
#endif
}

#if MINI_FAST_OUTPUT_KERNEL
void mini_enable_fast_output(struct ggml_threadpool * pool, const int32_t * eog, size_t count) {
    if (pool->fast_output || count > MINI_OUTPUT_MAX_EOG) {
        return;
    }
    struct mini_fast_output * output = calloc(1, sizeof(*output));
    if (!output) {
        return;
    }
    memcpy(output->eog, eog, count * sizeof(*eog));
    output->eog_count = count;
    pool->fast_output = output;
    mini_reset_decode_cache(pool);
}

void mini_set_output_policy(struct ggml_threadpool *pool, bool full_logits,
                            mini_output_check check, void *data) {
    if (pool->fast_output) {
        pool->fast_output->full_logits = full_logits;
        pool->fast_output->check = check;
        pool->fast_output->check_data = data;
        pool->fast_output->allowed_rows = NULL;
        pool->fast_output->allowed_count = 0;
    }
}

static void mini_free_fast_output(struct mini_fast_output * output) {
    if (output) {
#if MINI_Q3_DECODE
        mini_q3_free(output->q3);
#endif
        free(output->weights);
        free(output);
    }
}

static void mini_output_quantize_block(const block_q6_K * input, struct mini_output_block * block) {
    const __m512i abs_bits = _mm512_set1_epi32(INT32_MAX);
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 three = _mm512_set1_ps(3.0f);
    __m512 magnitudes[MINI_OUTPUT_GROUP / 16];
    __mmask16 positive[MINI_OUTPUT_GROUP / 16];
    __m512 total = zero;
    __m512 values[QK_K / 16];
    mini_expand_q6(input, values);
    for (int lane = 0; lane < MINI_OUTPUT_GROUP / 16; ++lane) {
        positive[lane] = _mm512_cmp_ps_mask(values[lane], zero, _CMP_GE_OQ);
        magnitudes[lane] = _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(values[lane]), abs_bits));
        total = _mm512_add_ps(total, magnitudes[lane]);
    }

    // Alternate rounding to {-3, -1, 1, 3} and fitting the least-squares scale.
    float scale = fmaxf(_mm512_reduce_add_ps(total) * (0.58f / MINI_OUTPUT_GROUP), 1e-10f);
    for (int iteration = 0; iteration < 4; ++iteration) {
        const __m512 threshold = _mm512_set1_ps(2.0f * scale);
        __m512 products = zero;
        int outer_count = 0;
        for (int lane = 0; lane < MINI_OUTPUT_GROUP / 16; ++lane) {
            const __mmask16 outer = _mm512_cmp_ps_mask(magnitudes[lane], threshold, _CMP_GT_OQ);
            const __m512 levels = _mm512_mask_blend_ps(outer, one, three);
            products = _mm512_fmadd_ps(magnitudes[lane], levels, products);
            outer_count += __builtin_popcount((unsigned) outer);
        }
        const float squares = (float) (MINI_OUTPUT_GROUP + 8 * outer_count);
        scale = fmaxf(_mm512_reduce_add_ps(products) / squares, 1e-10f);
    }

    const __m512 threshold = _mm512_set1_ps(2.0f * scale);
    for (int group = 0; group < MINI_OUTPUT_GROUP / 64; ++group) {
        __m128i packed = _mm_setzero_si128();
        for (int plane = 0; plane < 4; ++plane) {
            const int lane = 4 * group + plane;
            const __mmask16 outer = _mm512_cmp_ps_mask(magnitudes[lane], threshold, _CMP_GT_OQ);
            const __mmask16 low_bit = (__mmask16) ~(positive[lane] ^ outer);
            const __m128i high_codes = _mm_maskz_set1_epi8(positive[lane], 2);
            const __m128i low_codes = _mm_maskz_set1_epi8(low_bit, 1);
            const __m128i codes = _mm_or_si128(high_codes, low_codes);
            packed = _mm_or_si128(packed, _mm_slli_epi16(codes, 2 * plane));
        }
        _mm_storeu_si128((__m128i *) (block->codes + 16 * group), packed);
    }
    block->scale = GGML_CPU_FP32_TO_FP16(scale);
}

// Keep the first six blocks contiguous across the vocabulary so that
// rejected rows do not pull the remaining two blocks into the scan.
static inline struct mini_output_block * mini_output_suffix(const struct mini_fast_output * output, int row) {
    return output->weights + MINI_OUTPUT_VOCAB * MINI_OUTPUT_PREFIX + row * MINI_OUTPUT_SUFFIX;
}

static void mini_output_quantize_rows(struct mini_fast_output * output, int start, int end) {
    const struct ggml_tensor * source = output->source;
    for (int row = start; row < end; ++row) {
        const char * data = (const char *) source->data + row * source->nb[1];
        const block_q6_K * input = (const block_q6_K *) data;

        const int width = output->split_rows ? MINI_OUTPUT_PREFIX : MINI_OUTPUT_GROUPS;
        for (int group = 0; group < width; ++group) {
            mini_output_quantize_block(input + group, output->weights + row * width + group);
        }
        for (int group = width; group < MINI_OUTPUT_GROUPS; ++group) {
            mini_output_quantize_block(input + group, mini_output_suffix(output, row) + (group - width));
        }
    }
}

static void mini_output_prepare_activation(__m128i * correction, const block_q8_K * activation) {
    for (int sub = 0; sub < MINI_OUTPUT_GROUPS; ++sub) {
        const __m128i sums01 = _mm_loadu_si128((const __m128i *) activation[sub].bsums);
        const __m128i sums23 = _mm_loadu_si128((const __m128i *) (activation[sub].bsums + 8));
        const __m128i pairs = _mm_add_epi16(sums01, sums23);
        const __m128i sums = _mm_add_epi16(pairs, _mm_srli_si128(pairs, 8));
        correction[sub] = _mm_mullo_epi32(_mm_cvtepi16_epi32(sums), _mm_set1_epi32(-3));
    }
}

static inline __m512i mini_output_unpack_codes(const uint8_t * codes) {
    const __m512i packed = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i *) codes));
    // Expand four groups of 16 weights into bytes, multiplying each code by two.
#if defined(__GFNI__)
    const __m512i unpack = _mm512_setr_epi64(
        0x0001020000000000, 0x0001020000000000, 0x0004080000000000, 0x0004080000000000,
        0x0010200000000000, 0x0010200000000000, 0x0040800000000000, 0x0040800000000000);
    return _mm512_gf2p8affine_epi64_epi8(packed, unpack, 0);
#else
    const __m512i by2 = _mm512_mask_srli_epi16(packed, 0xff00ff00, packed, 2);
    const __m512i shifted = _mm512_mask_srli_epi16(by2, 0xffff0000, by2, 4);
    return _mm512_slli_epi16(_mm512_and_si512(shifted, _mm512_set1_epi8(3)), 1);
#endif
}

static inline __m128 mini_output_accumulate(
        const struct mini_output_block * weights, const block_q8_K * activations,
        const __m128i * correction, int count, __m128 total) {
    for (int sub = 0; sub < count; ++sub) {
        const uint8_t * codes = weights[sub].codes;
        const int8_t * values = activations[sub].qs;
        // VNNI multiplies unsigned codes by signed activations. This seed
        // subtracts 3 * sum(activation) to recover the signed levels.
        __m512i first = _mm512_zextsi128_si512(correction[sub]);
        __m512i second = _mm512_setzero_si512();
        first = _mm512_dpbusd_epi32(first, mini_output_unpack_codes(codes), _mm512_loadu_si512(values));
        second = _mm512_dpbusd_epi32(second, mini_output_unpack_codes(codes + 16), _mm512_loadu_si512(values + 64));
        first = _mm512_dpbusd_epi32(first, mini_output_unpack_codes(codes + 32), _mm512_loadu_si512(values + 128));
        second = _mm512_dpbusd_epi32(second, mini_output_unpack_codes(codes + 48), _mm512_loadu_si512(values + 192));
        // Apply one scale per Q8_K block, after summing all four integer products.
        const __m512i sum = _mm512_add_epi32(first, second);
        const __m128i low = _mm_add_epi32(_mm512_castsi512_si128(sum), _mm512_extracti32x4_epi32(sum, 1));
        const __m128i high = _mm_add_epi32(_mm512_extracti32x4_epi32(sum, 2), _mm512_extracti32x4_epi32(sum, 3));
        const __m128 dot = _mm_cvtepi32_ps(_mm_add_epi32(low, high));
        const __m128 weighted = _mm_mul_ps(dot, _mm_set1_ps(GGML_CPU_FP16_TO_FP32(weights[sub].scale)));
        total = _mm_fmadd_ps(weighted, _mm_set1_ps(activations[sub].d), total);
    }
    return total;
}

static inline float mini_output_reduce(__m128 total) {
    const __m128 halves = _mm_add_ps(total, _mm_movehl_ps(total, total));
    return _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps(halves, halves, 0x55)));
}

static void mini_output_sift(struct mini_output_candidate * heap, int count, int root) {
    const struct mini_output_candidate entry = heap[root];
    for (int child = root * 2 + 1; child < count; child = root * 2 + 1) {
        if (child + 1 < count && heap[child + 1].score < heap[child].score) {
            ++child;
        }
        if (entry.score <= heap[child].score) {
            break;
        }
        heap[root] = heap[child];
        root = child;
    }
    heap[root] = entry;
}

static inline __m128 mini_output_begin(const struct mini_fast_output * output, int row,
                                       const block_q8_K * activation, const __m128i * correction) {
    const int width = output->split_rows ? MINI_OUTPUT_PREFIX : MINI_OUTPUT_GROUPS;
    return mini_output_accumulate(output->weights + row * width, activation, correction, width, _mm_setzero_ps());
}

static inline float mini_output_finish(const struct mini_fast_output * output, int row, __m128 total,
                                       const block_q8_K * activation, const __m128i * correction) {
    if (output->split_rows) {
        total = mini_output_accumulate(mini_output_suffix(output, row), activation + MINI_OUTPUT_PREFIX,
                                       correction + MINI_OUTPUT_PREFIX, MINI_OUTPUT_SUFFIX, total);
    }
    return mini_output_reduce(total);
}

static inline void mini_output_offer(struct mini_output_candidate * heap, int count, int row, float score) {
    if (score > heap[0].score) {
        heap[0] = (struct mini_output_candidate) { score, row };
        mini_output_sift(heap, count, 0);
    }
}

static void mini_output_scan_split(const struct mini_fast_output * output, const block_q8_K * activation,
                                   const __m128i * correction, struct mini_output_candidate * heap,
                                   int shortlist, int start, int end, float cutoff) {
    // Batch the surviving rows to overlap the scattered suffix reads.
    enum { batch = 64 };
    for (int base = start; base < end; base += batch) {
        __m128 partials[batch];
        int rows[batch];
        int count = 0;
        for (int row = base; row < base + batch && row < end; ++row) {
            const __m128 total = mini_output_accumulate(output->weights + row * MINI_OUTPUT_PREFIX,
                    activation, correction, MINI_OUTPUT_PREFIX, _mm_setzero_ps());
            if (mini_output_reduce(total) < cutoff) {
                continue;
            }
            const char * data = (const char *) mini_output_suffix(output, row);
            for (size_t j = 0; j < MINI_OUTPUT_SUFFIX * sizeof(*output->weights); j += 64) {
                _mm_prefetch(data + j, _MM_HINT_T0);
            }
            rows[count] = row;
            partials[count++] = total;
        }
        for (int i = 0; i < count; ++i) {
            const int row = rows[i];
            const float score = mini_output_finish(output, row, partials[i], activation, correction);
            mini_output_offer(heap, shortlist, row, score);
        }
    }
}

static void mini_output_score_row(const struct ggml_tensor * weights, const block_q8_K * activation,
                                  float * logits, int row) {
    const char * data = (const char *) weights->data + row * weights->nb[1];
    mini_q6_k_rows(MINI_OUTPUT_WIDTH, logits + row, data, activation, weights->nb[1], 1, 0);
}

static bool mini_compute_fast_output(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    struct mini_fast_output * output = params->threadpool->fast_output;
    if (!output || output->full_logits || params->use_ref ||
        params->nth < 1 || params->nth > MINI_OUTPUT_MAX_THREADS) {
        return false;
    }
    const struct ggml_tensor * weights = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    if (weights->type != GGML_TYPE_Q6_K || weights->ne[0] != MINI_OUTPUT_WIDTH ||
        weights->ne[1] != MINI_OUTPUT_VOCAB || !ggml_is_matrix(weights) ||
        !ggml_is_contiguous(weights) || input->type != GGML_TYPE_F32 || !ggml_is_vector(input) ||
        !ggml_is_vector(dst) || strcmp(dst->name, "result_output") != 0) {
        return false;
    }
    const block_q8_K * activation = params->wdata;
    bool nonzero = false;
    for (int i = 0; i < MINI_OUTPUT_WIDTH / QK_K; ++i) {
        if (!isfinite(activation[i].d)) {
            return false;
        }
        nonzero |= activation[i].d != 0.0f;
    }
    if (!nonzero) {
        return false;
    }

    const int start = MINI_OUTPUT_VOCAB * params->ith / params->nth;
    const int end = MINI_OUTPUT_VOCAB * (params->ith + 1) / params->nth;
    // Divide the fixed candidate budget along the same boundaries as the vocabulary.
    const int shortlist = MINI_OUTPUT_SHORTLIST * (params->ith + 1) / params->nth -
                          MINI_OUTPUT_SHORTLIST * params->ith / params->nth;
    if (!output->source) {
        // All workers must observe the uninitialized state before publishing it.
        ggml_barrier(params->threadpool);
        if (params->ith == 0) {
            output->weights = malloc(MINI_OUTPUT_VOCAB * MINI_OUTPUT_GROUPS * sizeof(*output->weights));
            output->split_rows = params->nth == 4 && !output->check;
            output->source = weights;
        }
        ggml_barrier(params->threadpool);
        if (output->weights) {
            mini_output_quantize_rows(output, start, end);
        }
    }
    if (output->source != weights || !output->weights) {
        return false;
    }

    __m128i correction[MINI_OUTPUT_GROUPS];
    mini_output_prepare_activation(correction, activation);
    struct mini_output_candidate heap[shortlist];
    const bool filter = output->split_rows && params->nth == 4 && !output->check;
    float sum = 0.0f, squares = 0.0f;
    for (int i = 0; i < shortlist; ++i) {
        const int row = start + i;
        const __m128 total = mini_output_begin(output, row, activation, correction);
        if (filter) {
            const float partial = mini_output_reduce(total);
            sum += partial;
            squares += partial * partial;
        }
        heap[i] = (struct mini_output_candidate) {
            mini_output_finish(output, row, total, activation, correction), row,
        };
    }
    for (int i = shortlist / 2 - 1; i >= 0; --i) {
        mini_output_sift(heap, shortlist, i);
    }

    if (filter) {
        // This estimate can reject a row with a strong suffix. Keep the
        // full two-bit scan for grammars and other worker counts.
        const float mean = sum / shortlist;
        const float cutoff = mean + 0.5f * sqrtf(fmaxf(squares / shortlist - mean * mean, 0.0f));
        mini_output_scan_split(output, activation, correction, heap, shortlist, start + shortlist, end, cutoff);
    } else {
        for (int row = start + shortlist; row < end; ++row) {
            const __m128 total = mini_output_begin(output, row, activation, correction);
            const float score = mini_output_finish(output, row, total, activation, correction);
            mini_output_offer(heap, shortlist, row, score);
        }
    }

    float * logits = dst->data;
    for (int row = start; row < end; ++row) {
        logits[row] = -INFINITY;
    }
    for (int i = 0; i < shortlist; ++i) {
        mini_output_score_row(weights, activation, logits, heap[i].row);
    }
    for (size_t i = 0; i < output->eog_count; ++i) {
        const int row = output->eog[i];
        if (row >= start && row < end && logits[row] == -INFINITY) {
            mini_output_score_row(weights, activation, logits, row);
        }
    }
    if (output->check) {
        // Check the completed shortlist before leaving the projection. Every
        // worker falls back together, without replaying a recurrent model step.
        ggml_barrier(params->threadpool);
        if (params->ith == 0) {
            output->shortlist_valid = output->check(logits, output->check_data,
                                                    &output->allowed_rows, &output->allowed_count);
        }
        ggml_barrier(params->threadpool);
        if (output->shortlist_valid) {
            return true;
        }
        // Sparse grammars can recover with exact scores for just the legal
        // rows. For dense sets the regular contiguous projection is cheaper.
        if (output->allowed_count > MINI_OUTPUT_VOCAB / 8) {
            return false;
        }
        for (int row = start; row < end; ++row) {
            logits[row] = -INFINITY;
        }
        for (size_t i = 0; i < output->allowed_count; ++i) {
            const int row = output->allowed_rows[i];
            if (row >= start && row < end) {
                mini_output_score_row(weights, activation, logits, row);
            }
        }
    }
    return true;
}
#else
void mini_enable_fast_output(struct ggml_threadpool * pool, const int32_t * eog, size_t count) {
    (void) pool;
    (void) eog;
    (void) count;
}
void mini_set_output_policy(struct ggml_threadpool *pool, bool full_logits,
                            mini_output_check check, void *data) {
    (void) pool;
    (void) full_logits;
    (void) check;
    (void) data;
}
#endif
