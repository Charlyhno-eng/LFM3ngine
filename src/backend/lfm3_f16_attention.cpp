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

void compute_chunk(const ggml_tensor * k, const ggml_tensor * v, int head,
                   const ggml_fp16_t * mask, int64_t start, int64_t end,
                   const __m512 (&queries)[group_size][blocks], float scale,
                   float * partials, int64_t stride) {
    const auto * keys = static_cast<const char *>(k->data) + head * k->nb[2];
    const auto * values = static_cast<const char *>(v->data) + head * v->nb[2];
    float maxima[group_size] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float sums[group_size] = {};
    alignas(32) ggml_fp16_t accumulators[group_size][head_size] = {};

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

        __m512 weights[group_size];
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
            const float score = scaled + bias;
            float ms = 1.0f;
            float vs = 1.0f;
            if (score > maxima[h]) {
                ms = expf(maxima[h] - score);
                maxima[h] = score;
                ggml_vec_scale_f16(head_size, accumulators[h], ms);
            } else {
                vs = expf(score - maxima[h]);
            }
            sums[h] = sums[h] * ms + vs;
            weights[h] = _mm512_set1_ps(vs);
        }

        // Share each conversion of V across the four heads. Round each
        // accumulator back to F16 after every update, as ggml does.
        const auto * value_row = reinterpret_cast<const ggml_fp16_t *>(values + i * v->nb[1]);
        for (int b = 0; b < blocks; ++b) {
            const __m512 value = load_f16(value_row + b * lanes);
            for (int h = 0; h < group_size; ++h) {
                ggml_fp16_t * acc = accumulators[h] + b * lanes;
                const __m512 update = _mm512_fmadd_ps(value, weights[h], load_f16(acc));
                _mm256_store_si256(reinterpret_cast<__m256i *>(acc), _mm512_cvtps_ph(update, 0));
            }
        }
    }

    for (int h = 0; h < group_size; ++h) {
        float * partial = partials + h * stride;
        partial[0] = maxima[h];
        partial[1] = sums[h];
        for (int b = 0; b < blocks; ++b) {
            _mm512_storeu_ps(partial + 2 + b * lanes, load_f16(accumulators[h] + b * lanes));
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
    for (int i = 0; i < workers; ++i) {
        const int chunk = (worker + i) % workers;
        const int64_t start = chunk * chunk_size;
        const int64_t end = std::min(start + chunk_size, k->ne[1]);
        float * out = partials + group_size * worker * stride + chunk * partial_size;
        compute_chunk(k, v, worker, mask_row, start, end, queries, scale, out, stride);
    }
    return true;
}
#endif
