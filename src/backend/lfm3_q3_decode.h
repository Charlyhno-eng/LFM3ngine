#pragma once

// Prompt-calibrated, lossy decode cache. Each tile covers 16 output rows and 32
// consecutive inputs. One VNNI lane accumulates a complete output row.
struct mini_q3_tile {
    uint8_t low[128];
    uint64_t high[8];
    uint8_t scales[16];
};

enum { MINI_Q3_TILES_PER_BLOCK = QK_K / 32 };
_Static_assert(sizeof(struct mini_q3_tile) == 208, "Unexpected Q3 tile padding");

struct mini_q3_cache {
    int count;
    struct {
        const struct ggml_tensor *source;
        struct mini_q3_tile *tiles;
    } matrices[160];
};

static void mini_q3_free(struct mini_q3_cache *cache) {
    if (cache) {
        for (int i = 0; i < cache->count; ++i) {
            free(cache->matrices[i].tiles);
        }
        free(cache);
    }
}

// Weight squared error by input energy in the first prompt batch.
// A floor keeps channels that were quiet in this sample relevant later.
static void mini_q3_importance(const struct ggml_tensor *input, float *importance, float *mean, int width) {
    memset(mean, 0, width * sizeof(float));
    if (input->type != GGML_TYPE_F32 || !ggml_is_matrix(input) || input->ne[1] <= 1 ||
        input->nb[0] != sizeof(float)) {
        for (int j = 0; j < width; ++j) {
            importance[j] = 1.0f;
        }
        return;
    }
    memset(importance, 0, width * sizeof(float));
    for (int t = 0; t < input->ne[1]; ++t) {
        const float *x = (const float *)((const char *)input->data + t * input->nb[1]);
        for (int j = 0; j < width; ++j) {
            mean[j] += x[j];
            importance[j] += x[j] * x[j];
        }
    }
    float total = 0;
    for (int j = 0; j < width; ++j) {
        total += importance[j];
    }
    for (int j = 0; j < width; ++j) {
        // Dampen the mean correction because later tokens differ from prefill.
        mean[j] *= 0.8f / input->ne[1];
        importance[j] = total > 0 ? (importance[j] + 0.05f * total / width) : 1.0f;
    }
}

// Return the mean contribution lost to rounding, (W - W3) * mean(input).
static float mini_q3_pack(struct mini_q3_tile *tile, const float *weights, int lane,
                          const float *importance, const float *mean) {
    __m512 error = _mm512_setzero_ps();
    for (int j = 0; j < MINI_Q3_TILES_PER_BLOCK; ++j, ++tile) {
        const __m512 values[2] = { _mm512_loadu_ps(weights + j * 32), _mm512_loadu_ps(weights + j * 32 + 16) };
        const __m512 factors[2] = { _mm512_loadu_ps(importance + j * 32), _mm512_loadu_ps(importance + j * 32 + 16) };
        const float maximum = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(values[0]), _mm512_abs_ps(values[1])));
        const int center = (GGML_CPU_FP32_TO_FP16(maximum * 0.25f) + 64) >> 7;
        float best = INFINITY;
        __m512 codes[2] = {0};
        uint8_t selected = 0;
        // Search nine representable scales near max/4, with both signs.
        // Negating both scale and codes gives the extra level to +4.
        for (int i = -5; i <= 3; ++i) {
            const int magnitude = MIN(127, MAX(1, center + i));
            const float scale = GGML_CPU_FP16_TO_FP32(magnitude << 7);
            __m512 rounded[2];
            for (int p = 0; p < 2; ++p) {
                rounded[p] = _mm512_roundscale_ps(_mm512_mul_ps(values[p], _mm512_set1_ps(1.0f / scale)), 0);
            }
            for (int sign = 0; sign < 2; ++sign) {
                __m512 qs[2], costv = _mm512_setzero_ps();
                for (int p = 0; p < 2; ++p) {
                    qs[p] = _mm512_min_ps(_mm512_set1_ps(3 + sign),
                                          _mm512_max_ps(_mm512_set1_ps(-4 + sign), rounded[p]));
                    const __m512 diff = _mm512_fnmadd_ps(qs[p], _mm512_set1_ps(scale), values[p]);
                    costv = _mm512_fmadd_ps(_mm512_mul_ps(diff, diff), factors[p], costv);
                }
                const float cost = _mm512_reduce_add_ps(costv);
                if (cost < best) {
                    best = cost;
                    selected = magnitude | (sign << 7);
                    for (int p = 0; p < 2; ++p) {
                        codes[p] = sign ? _mm512_sub_ps(_mm512_setzero_ps(), qs[p]) : qs[p];
                    }
                }
            }
        }
        tile->scales[lane] = selected;
        const float signed_scale = GGML_CPU_FP16_TO_FP32(((selected & 127) << 7) | ((selected & 128) << 8));
        for (int p = 0; p < 2; ++p) {
            error = _mm512_fmadd_ps(_mm512_fnmadd_ps(codes[p], _mm512_set1_ps(signed_scale), values[p]),
                                    _mm512_loadu_ps(mean + j * 32 + p * 16), error);
            const __m512i biased = _mm512_add_epi32(_mm512_cvtps_epi32(codes[p]), _mm512_set1_epi32(4));
            __m128i bytes = _mm512_cvtepi32_epi8(biased);
            const unsigned high = _mm_movemask_epi8(_mm_slli_epi16(bytes, 5));
            uint32_t low = 0;
            for (int group = 0; group < 4; ++group) {
                low |= (_mm_cvtsi128_si32(bytes) & 0x03030303u) << (2 * group);
                bytes = _mm_srli_si128(bytes, 4);
                tile->high[group + 4 * p] |= (uint64_t)((high >> (4 * group)) & 15) << (lane * 4);
            }
            memcpy(tile->low + 64 * p + lane * 4, &low, sizeof(low));
        }
    }
    return _mm512_reduce_add_ps(error);
}

// Build on the first visit, including batched prefill. The original matrix
// remains available for prompt batches. Each worker owns whole zeroed tiles.
static const struct mini_q3_tile *mini_q3_prepare(struct mini_q3_cache *cache,
        const struct ggml_compute_params *params, const struct ggml_tensor *weights, const struct ggml_tensor *input) {
    if (!cache || params->nth != 4 || params->use_ref ||
        (weights->type != GGML_TYPE_Q4_K && weights->type != GGML_TYPE_Q6_K) ||
        (weights->ne[0] != 2048 && weights->ne[0] != 7680) ||
        weights->ne[1] > 7680 || weights->ne[1] % 64 || !ggml_is_matrix(weights) ||
        !ggml_is_contiguous(weights) || strncmp(weights->name, "blk.", 4) != 0) {
        return NULL;
    }
    // Keep the first layer, attention keys/values and short-convolution
    // output projections at GGUF precision throughout the conversation.
    const char *name = weights->name;
    if (strncmp(name, "blk.0.", 6) == 0 || strstr(name, ".shortconv.out_proj.") ||
        strstr(name, ".attn_k.") || strstr(name, ".attn_v.")) {
        return NULL;
    }
    const int index = cache->count;
    for (int i = 0; i < index; ++i) {
        if (cache->matrices[i].source == weights) {
            return cache->matrices[i].tiles;
        }
    }
    if (index >= (int)(sizeof(cache->matrices) / sizeof(cache->matrices[0]))) {
        return NULL;
    }
    const int blocks = weights->ne[0] / QK_K;
    const int count = weights->ne[1] * blocks;
    ggml_barrier(params->threadpool);
    if (params->ith == 0) {
        cache->matrices[index].source = weights;
        // The per-row corrections follow the last tile in the same allocation.
        const size_t bytes = count / 16 * MINI_Q3_TILES_PER_BLOCK * sizeof(struct mini_q3_tile);
        cache->matrices[index].tiles = calloc(1, bytes + weights->ne[1] * sizeof(float));
        ++cache->count;
    }
    ggml_barrier(params->threadpool);
    struct mini_q3_tile *tiles = cache->matrices[index].tiles;
    if (tiles) {
        float values[QK_K];
        float importance[7680], mean[7680];
        float *bias = (float *)(tiles + count / 16 * MINI_Q3_TILES_PER_BLOCK);
        mini_q3_importance(input, importance, mean, weights->ne[0]);
        for (int i = params->ith * count / 4; i < (params->ith + 1) * count / 4; ++i) {
            if (weights->type == GGML_TYPE_Q4_K) {
                dequantize_row_q4_K((const block_q4_K *)weights->data + i, values, QK_K);
            } else {
                dequantize_row_q6_K((const block_q6_K *)weights->data + i, values, QK_K);
            }
            const int row = i / blocks;
            const int offset = i % blocks * QK_K;
            const int first = (row / 16 * blocks + i % blocks) * MINI_Q3_TILES_PER_BLOCK;
            bias[row] += mini_q3_pack(tiles + first, values, row % 16, importance + offset, mean + offset);
        }
        ggml_barrier(params->threadpool);
    }
    return tiles;
}

static void mini_q3_rows(const struct mini_q3_tile *tile, const block_q8_K *input,
                         int blocks, const float *bias, float *out, int rows) {
    for (int row = 0; row < rows; row += 16) {
        __m512 sum = _mm512_loadu_ps(bias + row);
        for (int k = 0; k < blocks; ++k) {
            __m512 acc = _mm512_setzero_ps();
            for (int j = 0; j < MINI_Q3_TILES_PER_BLOCK; ++j, ++tile) {
                // Bias codes into [0,7] for unsigned x signed dot products.
                __m512i dot = _mm512_set1_epi32(-4 * (input[k].bsums[2 * j] + input[k].bsums[2 * j + 1]));
                for (int group = 0; group < 8; ++group) {
                    const __m512i low = _mm512_loadu_si512(tile->low + 64 * (group / 4));
                    const __m512i map = _mm512_set1_epi64(0x0102000000000000ULL << (2 * (group % 4)));
                    __m512i codes = _mm512_gf2p8affine_epi64_epi8(low, map, 0);
                    codes = _mm512_mask_add_epi8(codes, tile->high[group], codes, _mm512_set1_epi8(4));
                    int32_t values;
                    memcpy(&values, input[k].qs + j * 32 + group * 4, sizeof(values));
                    dot = _mm512_dpbusd_epi32(dot, codes, _mm512_set1_epi32(values));
                }
                const __m256i scales = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)tile->scales));
                const __m256i half = _mm256_and_si256(_mm256_slli_epi16(scales, 7), _mm256_set1_epi16(-16385));
                acc = _mm512_fmadd_ps(_mm512_cvtph_ps(half), _mm512_cvtepi32_ps(dot), acc);
            }
            sum = _mm512_fmadd_ps(_mm512_set1_ps(input[k].d), acc, sum);
        }
        // Empirical correction for shrinkage from fitting the low-bit weights.
        _mm512_storeu_ps(out + row, _mm512_mul_ps(sum, _mm512_set1_ps(1.02f)));
    }
}
