#include "lfm3_f16_attention.h"

#if MINI_F16_GROUPED_ATTENTION
#include "vec.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr int group_size = 4;
constexpr int head_size = 128;
constexpr int lanes = 16;
constexpr int blocks = head_size / lanes;
constexpr int tile_size = 16;
constexpr ggml_fp16_t masked_cell = 0xfc00; // F16 negative infinity.

inline __m512 load_f16(const ggml_fp16_t * row) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(row)));
}

inline float dot_f16(const __m512 * key, const __m512 * query) {
    // The two 64-element steps and the reduction match ggml_vec_dot_f16.
    __m512 sums[4];
    for (int b = 0; b < 4; ++b) {
        const __m512 lo = _mm512_fmadd_ps(key[b], query[b], _mm512_setzero_ps());
        sums[b] = _mm512_fmadd_ps(key[b + 4], query[b + 4], lo);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sums[0], sums[2]),
                                             _mm512_add_ps(sums[1], sums[3])));
}

struct ValueStep {
    const ggml_fp16_t * row;
    // Filled with scores before normalization replaces them with weights.
    float weights[group_size];
    float scales[group_size];
    unsigned rescale;
};

void accumulate_values(const ValueStep * steps, int count, __m256i (&accumulators)[blocks][group_size]) {
    // Work on two adjacent vectors of each head at a time. This keeps
    // the accumulators in registers across positions and outside expf calls.
    for (int b = 0; b < blocks; b += 2) {
        __m256i lo[group_size], hi[group_size];
        for (int h = 0; h < group_size; ++h) {
            lo[h] = accumulators[b][h];
            hi[h] = accumulators[b + 1][h];
        }
        for (int i = 0; i < count; ++i) {
            const ValueStep & step = steps[i];
            const __m512 value_lo = load_f16(step.row + b * lanes);
            const __m512 value_hi = load_f16(step.row + (b + 1) * lanes);
            if (step.rescale) {
                for (int h = 0; h < group_size; ++h) {
                    if (step.rescale & (1u << h)) {
                        const __m512 scale = _mm512_set1_ps(step.scales[h]);
                        lo[h] = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_cvtph_ps(lo[h]), scale), 0);
                        hi[h] = _mm512_cvtps_ph(_mm512_mul_ps(_mm512_cvtph_ps(hi[h]), scale), 0);
                    }
                }
            }
            for (int h = 0; h < group_size; ++h) {
                const __m512 acc_lo = _mm512_cvtph_ps(lo[h]);
                const __m512 acc_hi = _mm512_cvtph_ps(hi[h]);
                const __m512 weight = _mm512_set1_ps(step.weights[h]);
                lo[h] = _mm512_cvtps_ph(_mm512_fmadd_ps(value_lo, weight, acc_lo), 0);
                hi[h] = _mm512_cvtps_ph(_mm512_fmadd_ps(value_hi, weight, acc_hi), 0);
            }
        }
        for (int h = 0; h < group_size; ++h) {
            accumulators[b][h] = lo[h];
            accumulators[b + 1][h] = hi[h];
        }
    }
}

void normalize_scores(ValueStep * steps, int count, float * maxima, float * sums) {
    for (int h = 0; h < group_size; ++h) {
        float maximum = maxima[h];
        float sum = sums[h];
        for (int i = 0; i < count; ++i) {
            ValueStep & step = steps[i];
            const float score = step.weights[h];
            float ms = 1.0f;
            float vs = 1.0f;
            if (score > maximum) {
                ms = expf(maximum - score);
                maximum = score;
                step.scales[h] = ms;
                step.rescale |= 1u << h;
            } else {
                vs = expf(score - maximum);
            }
            sum = sum * ms + vs;
            step.weights[h] = vs;
        }
        maxima[h] = maximum;
        sums[h] = sum;
    }
}

void compute_chunk(const ggml_tensor * k, const ggml_tensor * v, int head,
                   const ggml_fp16_t * mask, int64_t start, int64_t end,
                   const __m512 (&queries)[group_size][blocks], float scale,
                   float * partials, int64_t stride) {
    const auto * keys = static_cast<const char *>(k->data) + head * k->nb[2];
    const auto * values = static_cast<const char *>(v->data) + head * v->nb[2];
    float maxima[group_size] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float sums[group_size] = {};
    __m256i accumulators[blocks][group_size] = {};
    ValueStep steps[tile_size];
    int count = 0;

    for (int64_t i = start; i < end; ++i) {
        const ggml_fp16_t cell = mask ? mask[i] : 0;
        if (cell == masked_cell) {
            continue;
        }
        const float bias = _cvtsh_ss(cell);

        const auto * key_row = reinterpret_cast<const ggml_fp16_t *>(keys + i * k->nb[1]);
        __m512 key[blocks];
        for (int b = 0; b < blocks; ++b) {
            key[b] = load_f16(key_row + b * lanes);
        }

        ValueStep & step = steps[count++];
        step.row = reinterpret_cast<const ggml_fp16_t *>(values + i * v->nb[1]);
        step.rescale = 0;
        for (int h = 0; h < group_size; ++h) {
            // ggml rounds the scaled dot separately from the mask addition.
#if defined(__GNUC__)
            float scaled = dot_f16(key, queries[h]) * scale;
            __asm__("" : "+v"(scaled)); // Prevent contraction into an FMA.
#else
            const __m128 dot = _mm_set_ss(dot_f16(key, queries[h]));
            const float scaled = _mm_cvtss_f32(_mm_mul_round_ss(dot, _mm_set_ss(scale),
                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#endif
            step.weights[h] = scaled + bias;
        }

        if (count == tile_size) {
            normalize_scores(steps, count, maxima, sums);
            accumulate_values(steps, count, accumulators);
            count = 0;
        }
    }
    if (count) {
        normalize_scores(steps, count, maxima, sums);
        accumulate_values(steps, count, accumulators);
    }

    for (int h = 0; h < group_size; ++h) {
        float * partial = partials + h * stride;
        partial[0] = maxima[h];
        partial[1] = sums[h];
        for (int b = 0; b < blocks; ++b) {
            _mm512_storeu_ps(partial + 2 + b * lanes, _mm512_cvtph_ps(accumulators[b][h]));
        }
    }
}

} // namespace

bool mini_f16_attention_group(const ggml_tensor * dst, int worker, int workers,
                              int64_t chunk_size, float * partials) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (workers != 4 || k->ne[2] != workers || v->ne[2] != workers ||
        q->ne[2] != group_size * workers || k->ne[0] != head_size || v->ne[0] != head_size ||
        dst->src[4] || ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f ||
        (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->nb[0] != sizeof(ggml_fp16_t)))) {
        return false;
    }

    __m512 queries[group_size][blocks];
    for (int h = 0; h < group_size; ++h) {
        const auto * row = static_cast<const char *>(q->data) + (group_size * worker + h) * q->nb[2];
        ggml_fp16_t query[head_size];
        ggml_get_type_traits_cpu(GGML_TYPE_F16)->from_float(reinterpret_cast<const float *>(row), query, head_size);
        for (int b = 0; b < blocks; ++b) {
            queries[h][b] = load_f16(query + b * lanes);
        }
    }

    const auto * mask_row = mask ? static_cast<const ggml_fp16_t *>(mask->data) : nullptr;
    const float scale = ggml_get_op_params_f32(dst, 0);
    const int64_t partial_size = 2 + head_size;
    const int64_t stride = workers * partial_size;
    // Assign a KV head to each worker so every worker sees the same mask.
    // Keep ggml's chunk boundaries and partials layout for the reduction.
    for (int chunk = 0; chunk < workers; ++chunk) {
        const int64_t start = chunk * chunk_size;
        const int64_t end = std::min(start + chunk_size, k->ne[1]);
        float * out = partials + group_size * worker * stride + chunk * partial_size;
        compute_chunk(k, v, worker, mask_row, start, end, queries, scale, out, stride);
    }
    return true;
}
#endif
