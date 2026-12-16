#pragma once

#include <sys/mman.h>

// Prompt-calibrated, lossy decode cache. Each tile covers 16 output rows and 32
// consecutive inputs. One VNNI lane accumulates a complete output row.
struct mini_q3_tile {
    uint32_t packed[3][16];
    uint8_t scales[16];
};

enum { MINI_Q3_TILES_PER_BLOCK = QK_K / 32 };
_Static_assert(sizeof(struct mini_q3_tile) == 208, "Unexpected Q3 tile padding");

// A single matrix can mix verified file slices and freshly packed rows.
// Each worker keeps the same slice throughout the conversation.
struct mini_q3_view {
    const struct mini_q3_tile *tiles;
    const float *bias;
    void *mapping;
    size_t length;
};

#ifdef __linux__
#include "lfm3_q3_disk.h"
#endif

struct mini_q3_cache {
#ifdef __linux__
    struct mini_q3_disk disk;
#endif
    int count;
    struct {
        const struct ggml_tensor *source;
        struct mini_q3_tile *tiles;
        struct mini_q3_view views[4];
    } matrices[160];
};

static void mini_q3_free(struct mini_q3_cache *cache) {
    if (cache) {
        for (int i = 0; i < cache->count; ++i) {
            for (int j = 0; j < 4; ++j) {
                struct mini_q3_view *view = &cache->matrices[i].views[j];
                if (view->mapping) {
                    munmap(view->mapping, view->length);
                }
            }
            free(cache->matrices[i].tiles);
        }
#ifdef __linux__
        if (cache->disk.crypto) {
            close(cache->disk.dir);
            dlclose(cache->disk.crypto);
        }
#endif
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

struct mini_q3_choice {
    float scale, inverse;
    uint8_t code;
};

// Return the mean contribution lost to rounding, (W - W3) * mean(input).
static float mini_q3_pack(struct mini_q3_tile *tile, const __m512 *weights, int lane,
                          const float *importance, const float *mean, const float *scales, const float *inverses,
                          const struct mini_q3_choice *choices) {
    __m512 error = _mm512_setzero_ps();
    // Find all eight centers together so scale loads do not wait for
    // a horizontal maximum and half conversion on each search iteration.
    float maximums[8];
    for (int j = 0; j < 8; ++j) {
        const __m512 a = _mm512_abs_ps(weights[2 * j]);
        const __m512 b = _mm512_abs_ps(weights[2 * j + 1]);
        maximums[j] = _mm512_reduce_max_ps(_mm512_max_ps(a, b));
    }
    const __m256 quarter = _mm256_mul_ps(_mm256_loadu_ps(maximums), _mm256_set1_ps(0.25f));
    const __m128i half = _mm256_cvtps_ph(quarter, 0);
    // Above 127 + 5 even the smallest candidate saturates at 127.
    uint16_t centers[8];
    _mm_storeu_si128((__m128i *)centers, _mm_min_epu16(_mm_set1_epi16(132),
        _mm_srli_epi16(_mm_add_epi16(half, _mm_set1_epi16(64)), 7)));
    for (int j = 0; j < MINI_Q3_TILES_PER_BLOCK; ++j, ++tile) {
        const __m512 values[2] = { weights[2 * j], weights[2 * j + 1] };
        const __m512 factors[2] = { _mm512_loadu_ps(importance + j * 32), _mm512_loadu_ps(importance + j * 32 + 16) };
        const __m512 absolute[2] = { _mm512_abs_ps(values[0]), _mm512_abs_ps(values[1]) };
        const float maximum = maximums[j];
        const int center = centers[j];
        // For absolute weights the two signed ranges only differ in
        // their upper bound. Choose it once for all eight scales.
        __m512 bounds[2][2];
        for (int p = 0; p < 2; ++p) {
            const __mmask16 negative = _mm512_cmp_ps_mask(values[p], _mm512_setzero_ps(), _CMP_LT_OQ);
            bounds[0][p] = _mm512_mask_blend_ps(negative, _mm512_set1_ps(3), _mm512_set1_ps(4));
            bounds[1][p] = _mm512_mask_blend_ps(negative, _mm512_set1_ps(4), _mm512_set1_ps(3));
        }
        __m512 partial[16];
        // Search nine representable scales near max/4, with both signs.
        // Negating both scale and codes gives the extra level to +4.
        for (int i = -5; i <= 2; ++i) {
            const int magnitude = center + i;
            const float scale = scales[magnitude];
            __m512 rounded[2];
            for (int p = 0; p < 2; ++p) {
                rounded[p] = _mm512_roundscale_ps(_mm512_mul_ps(absolute[p], _mm512_set1_ps(inverses[magnitude])), 0);
            }
            for (int sign = 0; sign < 2; ++sign) {
                __m512 costv = _mm512_setzero_ps();
                for (int p = 0; p < 2; ++p) {
                    const __m512 q = _mm512_min_ps(bounds[sign][p], rounded[p]);
                    const __m512 diff = _mm512_fnmadd_ps(q, _mm512_set1_ps(scale), absolute[p]);
                    costv = _mm512_fmadd_ps(_mm512_mul_ps(diff, diff), factors[p], costv);
                }
                partial[(i + 5) * 2 + sign] = costv;
            }
        }
        // Keep the first minimum in magnitude order, positive sign first.
        // Reduce 16 candidates together in the same 8,4,2,1 stride order
        // as GCC's _mm512_reduce_add_ps. Each stage merges adjacent
        // candidates while keeping the remaining sums in separate lanes.
        for (int k = 0; k < 8; ++k) {
            const __m512 a = partial[2 * k], b = partial[2 * k + 1];
            partial[k] = _mm512_add_ps(_mm512_shuffle_f32x4(a, b, 0xee), _mm512_shuffle_f32x4(a, b, 0x44));
        }
        for (int k = 0; k < 4; ++k) {
            const __m512 a = partial[2 * k], b = partial[2 * k + 1];
            partial[k] = _mm512_add_ps(_mm512_shuffle_f32x4(a, b, 0xdd), _mm512_shuffle_f32x4(a, b, 0x88));
        }
        for (int k = 0; k < 2; ++k) {
            const __m512 a = partial[2 * k], b = partial[2 * k + 1];
            partial[k] = _mm512_add_ps(_mm512_shuffle_ps(a, b, 0x44), _mm512_shuffle_ps(a, b, 0xee));
        }
        const __m512 sums = _mm512_add_ps(_mm512_shuffle_ps(partial[0], partial[1], 0x88),
                                          _mm512_shuffle_ps(partial[0], partial[1], 0xdd));
        const __m512 first = _mm512_permutexvar_ps(_mm512_setr_epi32(
            0,4,8,12, 1,5,9,13, 2,6,10,14, 3,7,11,15), sums);
        const float best = _mm512_reduce_min_ps(first);
        const unsigned matches = _mm512_cmp_ps_mask(first, _mm512_set1_ps(best), _CMP_EQ_OQ);
        unsigned index = matches ? __builtin_ctz(matches) : 0;
        // At the largest scale both signs usually round into [-3, 3].
        // In that case the positive sign wins the tie without clipping.
        const int top = MIN(127, center + 3);
        const __m512 step = _mm512_set1_ps(scales[top]);
        const __m512 inv = _mm512_set1_ps(inverses[top]);
        const int shared = maximum * inverses[top] < 3.5f;
        float limit = best;
        for (int sign = 0; sign < (shared ? 1 : 2); ++sign) {
            __m512 cost = _mm512_setzero_ps();
            for (int p = 0; p < 2; ++p) {
                __m512 q = _mm512_roundscale_ps(_mm512_mul_ps(values[p], inv), 0);
                if (!shared) {
                    q = _mm512_min_ps(_mm512_set1_ps(3 + sign), _mm512_max_ps(_mm512_set1_ps(-4 + sign), q));
                }
                const __m512 diff = _mm512_fnmadd_ps(q, step, values[p]);
                cost = _mm512_fmadd_ps(_mm512_mul_ps(diff, diff), factors[p], cost);
            }
            const float total = _mm512_reduce_add_ps(cost);
            if (total < limit) {
                limit = total;
                index = 16 + sign;
            }
        }
        const struct mini_q3_choice choice = choices[2 * center + index];
        tile->scales[lane] = choice.code;
        const float signed_scale = choice.scale;
        const __m512 inverse = _mm512_set1_ps(choice.inverse);
        __m128i halves[2];
        for (int p = 0; p < 2; ++p) {
            const __m512 rounded = _mm512_roundscale_ps(_mm512_mul_ps(values[p], inverse), 0);
            const __m512 codes = _mm512_min_ps(_mm512_set1_ps(3), _mm512_max_ps(_mm512_set1_ps(-4), rounded));
            error = _mm512_fmadd_ps(_mm512_fnmadd_ps(codes, _mm512_set1_ps(signed_scale), values[p]),
                                    _mm512_loadu_ps(mean + j * 32 + p * 16), error);
            const __m512i biased = _mm512_add_epi32(_mm512_cvtps_epi32(codes), _mm512_set1_epi32(4));
            halves[p] = _mm512_cvtepi32_epi8(biased);
        }
        // Form the three planes in parallel, one 32-bit word per plane.
        const __m128i even = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(halves[0]), _mm_castsi128_ps(halves[1]), 0x88));
        const __m128i odd = _mm_castps_si128(_mm_shuffle_ps(_mm_castsi128_ps(halves[0]), _mm_castsi128_ps(halves[1]), 0xdd));
        const __m128i low = _mm_or_si128(even, _mm_slli_epi32(odd, 3));
        const __m128i extra = _mm_srli_si128(halves[1], 8);
        const __m128i planes = _mm_or_si128(_mm_sllv_epi32(low, _mm_setr_epi32(2, 2, 0, 0)),
                                            _mm_and_si128(extra, _mm_set1_epi32(0x03030303)));
        tile->packed[0][lane] = _mm_cvtsi128_si32(planes);
        tile->packed[1][lane] = _mm_extract_epi32(planes, 1);
        tile->packed[2][lane] = _mm_extract_epi32(planes, 2) |
                ((_mm_extract_epi32(halves[1], 2) & 0x04040404u) << 4) |
                ((_mm_extract_epi32(halves[1], 3) & 0x04040404u) << 5);
    }
    return _mm512_reduce_add_ps(error);
}

// Q4_K shares a scale and minimum across each 32-weight search.
static inline void mini_expand_q4(const block_q4_K *input, __m512 *values) {
    const uint8_t *q = input->scales;
    const float d = GGML_CPU_FP16_TO_FP32(input->d);
    const float m = GGML_CPU_FP16_TO_FP32(input->dmin);
#pragma GCC unroll 8
    for (int j = 0; j < 8; ++j) {
        const int scale = j < 4 ? q[j] & 63 : (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        const int minval = j < 4 ? q[j + 4] & 63 : (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        const __m512 step = _mm512_set1_ps(d * scale);
        const __m512 offset = _mm512_set1_ps(m * minval);
        for (int p = 0; p < 2; ++p) {
            const __m128i bytes = _mm_loadu_si128((const __m128i *)(input->qs + j / 2 * 32 + p * 16));
            const __m128i codes = _mm_and_si128(_mm_srli_epi16(bytes, (j & 1) * 4), _mm_set1_epi8(15));
            values[2 * j + p] = _mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes)), step, offset);
        }
    }
}

// Build on the first visit, including batched prefill. The original matrix
// remains available for prompt batches. Each worker writes complete tiles.
static const struct mini_q3_view *mini_q3_prepare(struct mini_q3_cache *cache,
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
            const struct mini_q3_view *view = &cache->matrices[i].views[params->ith];
            return view->tiles ? view : NULL;
        }
    }
    if (index >= (int)(sizeof(cache->matrices) / sizeof(cache->matrices[0]))) {
        return NULL;
    }
    const int blocks = weights->ne[0] / QK_K;
    const int count = weights->ne[1] * blocks;
    ggml_barrier(params->threadpool);
    if (params->ith == 0) {
#ifdef __linux__
        if (index == 0) {
            mini_q3_disk_open(&cache->disk);
        }
#endif
        cache->matrices[index].source = weights;
        // The per-row corrections follow the last tile in the same allocation.
        const size_t bytes = count / 16 * MINI_Q3_TILES_PER_BLOCK * sizeof(struct mini_q3_tile);
        const size_t size = bytes + weights->ne[1] * sizeof(float);
        void *storage = NULL;
#ifdef MADV_HUGEPAGE
        // Request huge pages without rounding up every matrix allocation.
        if (posix_memalign(&storage, 2u << 20, size) == 0) {
            (void)madvise(storage, size, MADV_HUGEPAGE);
        } else
#endif
        {
            storage = malloc(size);
        }
        cache->matrices[index].tiles = storage;
        ++cache->count;
    }
    ggml_barrier(params->threadpool);
    struct mini_q3_tile *tiles = cache->matrices[index].tiles;
    struct mini_q3_view *view = &cache->matrices[index].views[params->ith];
    if (tiles) {
        __m512 values[QK_K / 16];
        float importance[7680], mean[7680];
        float *bias = (float *)(tiles + count / 16 * MINI_Q3_TILES_PER_BLOCK);
        const int rows = weights->ne[1] / 4;
        view->tiles = tiles + params->ith * (rows / 16 * blocks * MINI_Q3_TILES_PER_BLOCK);
        view->bias = bias + params->ith * rows;
        mini_q3_importance(input, importance, mean, weights->ne[0]);
#ifdef __linux__
        struct mini_q3_part part = {0};
        if (cache->disk.crypto && mini_q3_restore(&cache->disk, &part, index, params->ith,
                                                  weights, importance, mean, tiles, bias, view)) {
            ggml_barrier(params->threadpool);
            return view;
        }
#endif
        // Leave fallback pages untouched for workers with a cache hit.
        memset(bias + params->ith * rows, 0, rows * sizeof(float));
        // Pad the lookup tables so center + [-5, 2] needs no per-scale clamp.
        float scale_storage[140], inverse_storage[140];
        float *scales = scale_storage + 5, *inverses = inverse_storage + 5;
        for (int m = -5; m <= 134; ++m) {
            scales[m] = GGML_CPU_FP16_TO_FP32(MIN(127, MAX(1, m)) << 7);
            inverses[m] = 1.0f / scales[m];
        }
        // Each center starts at its magnitude minus five, positive
        // sign first. Include all 18 candidates for the last center.
        enum { choice_count = 2 * 132 + 18 };
        struct mini_q3_choice choices[choice_count];
        for (int i = 0; i < choice_count; ++i) {
            const int magnitude = MIN(127, MAX(1, i / 2 - 5));
            const float sign = (i & 1) ? -1.0f : 1.0f;
            choices[i].code = magnitude | ((i & 1) << 7);
            choices[i].scale = sign * scales[magnitude];
            choices[i].inverse = sign * inverses[magnitude];
        }
        for (int i = params->ith * count / 4; i < (params->ith + 1) * count / 4; ++i) {
            if (weights->type == GGML_TYPE_Q4_K) {
                mini_expand_q4((const block_q4_K *)weights->data + i, values);
            } else {
                mini_expand_q6((const block_q6_K *)weights->data + i, values);
            }
            const int row = i / blocks;
            const int offset = i % blocks * QK_K;
            const int first = (row / 16 * blocks + i % blocks) * MINI_Q3_TILES_PER_BLOCK;
            bias[row] += mini_q3_pack(tiles + first, values, row % 16, importance + offset, mean + offset,
                                     scales, inverses, choices);
        }
#ifdef __linux__
        if (part.save) {
            mini_q3_save(&cache->disk, &part);
        }
#endif
        ggml_barrier(params->threadpool);
    }
    return tiles ? view : NULL;
}

static void mini_q3_rows(const struct mini_q3_tile *tile, const block_q8_K *input,
                         int blocks, const float *bias, float *out, int rows) {
    // All output rows share the correction for unsigned codes biased by four.
    int32_t offsets[7680 / 32];
    for (int k = 0; k < blocks; ++k) {
        for (int j = 0; j < MINI_Q3_TILES_PER_BLOCK; ++j) {
            offsets[k * MINI_Q3_TILES_PER_BLOCK + j] = -4 * (input[k].bsums[2 * j] + input[k].bsums[2 * j + 1]);
        }
    }
    for (int row = 0; row < rows; row += 16) {
        // Each set of 16 rows has at least 64 tiles. Stop looking ahead
        // in the last set so the prefetch stays within this worker's slice.
        const int ahead = row + 16 < rows ? 4 : 0;
        __m512 sum = _mm512_loadu_ps(bias + row);
        for (int k = 0; k < blocks; ++k) {
            __m512 acc = _mm512_setzero_ps();
            for (int j = 0; j < MINI_Q3_TILES_PER_BLOCK; ++j, ++tile) {
                for (int plane = 0; plane < 3; ++plane) {
                    _mm_prefetch((const char *)tile[ahead].packed[plane], _MM_HINT_T0);
                }
                __m512i dot = _mm512_set1_epi32(offsets[k * MINI_Q3_TILES_PER_BLOCK + j]);

                const __m512i high = _mm512_loadu_si512(tile->packed[2]);
                for (int group = 0; group < 8; ++group) {
                    const __m512i plane = _mm512_loadu_si512(tile->packed[group < 6 ? group / 2 : group - 6]);
                    __m512i codes;
                    if (group < 6) {
                        const int shift = (group < 4 ? 2 : 0) + 3 * (group % 2);
                        const __m512i map = _mm512_set1_epi64(0x0102040000000000ULL << shift);
                        codes = _mm512_gf2p8affine_epi64_epi8(plane, map, 0);
                    } else {
                        const __m512i map = _mm512_set1_epi64(0x0000400000000000ULL << (group - 6));
                        const __m512i bit = _mm512_gf2p8affine_epi64_epi8(high, map, 0);
                        // Merge bit 2 from the third plane with (plane & 3).
                        codes = _mm512_ternarylogic_epi32(bit, plane, _mm512_set1_epi8(3), 0xf8);
                    }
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
