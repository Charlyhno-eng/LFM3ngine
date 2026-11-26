#include "ik_ternary.h"

#include "ggml-quants.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>

#define TERNARY_SIMD __attribute__((target("avx512f,avx512bw,avx512vbmi,fma,f16c,bmi2")))

enum {
    TERNARY_ROWS = 64,
    TERNARY_BATCH = 2,
    TERNARY_MAX_BATCH = 5,
    TRITS_PER_CODE = 5,
    TERNARY_GROUPS = (MINI_TERNARY_BLOCK + TRITS_PER_CODE - 1) / TRITS_PER_CODE,
    ENCODE_BITS = 2 * TRITS_PER_CODE,
    MAX_TERNARY_COLUMNS = 8192,
    SHORTLIST_BLOCKS = MINI_SHORTLIST_COLUMNS / MINI_TERNARY_BLOCK,
    SHORTLIST_PREFIX = SHORTLIST_BLOCKS / 2,
    OUTPUT_STRIPE_TILES = 32,
    FULL_OUTPUT_STRIPE_TILES = 8,
    SHORTLIST_DIVISOR = 8,
    SHORTLIST_SPECIAL_TILES = MINI_SHORTLIST_SPECIAL_TOKENS / TERNARY_ROWS,
};

// Pack five ternary weights per byte. Each 128-weight block ends with a
// three-trit group. Keep the original FP16 scales and group bytes by column.
typedef struct {
    ggml_half scales[TERNARY_ROWS];
    uint8_t codes[TERNARY_GROUPS][TERNARY_ROWS];
} TernaryWeights;

_Static_assert(sizeof(TernaryWeights) == MINI_TERNARY_BYTES * TERNARY_ROWS,
               "incorrect ternary weights size");

typedef struct {
    __m512i low[2];
    __m512i high[2];
} TernaryLookup;

// Stripe the prefix in block-major order to reuse each lookup across tiles.
static inline size_t output_block_index(size_t tile, int block)
{
    const size_t tiles = MINI_SHORTLIST_VOCAB / TERNARY_ROWS;
    if (block >= SHORTLIST_PREFIX) {
        return (tiles + tile) * SHORTLIST_PREFIX + (block - SHORTLIST_PREFIX);
    }
    const size_t begin = tile / OUTPUT_STRIPE_TILES * OUTPUT_STRIPE_TILES;
    const size_t remaining = tiles - begin;
    const size_t width = remaining < OUTPUT_STRIPE_TILES ? remaining : OUTPUT_STRIPE_TILES;
    return begin * SHORTLIST_PREFIX + block * width + (tile - begin);
}

bool mini_ternary_supported(void)
{
    return __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") &&
           __builtin_cpu_supports("bmi2");
}

bool mini_ternary_can_pack(const struct ggml_tensor *tensor)
{
    if (tensor->type != GGML_TYPE_PQ2_0 || !tensor->data ||
        tensor->ne[1] <= 0 || tensor->ne[1] % TERNARY_ROWS ||
        tensor->ne[2] != 1 || tensor->ne[3] != 1 || tensor->ne[0] <= 0 ||
        tensor->ne[0] > MAX_TERNARY_COLUMNS || tensor->ne[0] % MINI_TERNARY_BLOCK ||
        !mini_ternary_supported()) {
        return false;
    }
    // PQ2_0 permits a fourth code. The compact format requires ternary data.
    const block_pq2_0 *blocks = tensor->data;
    const size_t count = ggml_nbytes(tensor) / sizeof(*blocks);
    for (size_t i = 0; i < count; ++i) {
        for (size_t b = 0; b < sizeof(blocks[i].qs); ++b) {
            const unsigned q = blocks[i].qs[b];
            if (q & (q >> 1) & 0x55u) {
                return false;
            }
        }
    }
    return true;
}

void mini_ternary_pack(const struct ggml_tensor *source, struct ggml_tensor *packed)
{
    const size_t blocks = (size_t)source->ne[0] / MINI_TERNARY_BLOCK;
    const size_t tiles = (size_t)source->ne[1] / TERNARY_ROWS;
    const block_pq2_0 *input = source->data;
    TernaryWeights *output = packed->data;
    uint8_t encode[1 << ENCODE_BITS];
    for (unsigned bits = 0; bits < sizeof(encode); ++bits) {
        int code = 0;
        for (int shift = ENCODE_BITS - 2; shift >= 0; shift -= 2) {
            code = 3 * code + (int)((bits >> shift) & 3u) - 1;
        }
        // Permutes use the seven low bits. Bit 7 negates the dot product.
        encode[bits] = (uint8_t)(code < 0 ? 128 - code : code);
    }
    for (size_t tile = 0; tile < tiles; ++tile) {
        for (size_t ib = 0; ib < blocks; ++ib) {
            const size_t index = packed->op_params[MINI_OUTPUT_LAYOUT_PARAM] ?
                output_block_index(tile, (int)ib) : tile * blocks + ib;
            TernaryWeights *dst = &output[index];
            for (size_t row = 0; row < TERNARY_ROWS; ++row) {
                const block_pq2_0 *src = &input[(tile * TERNARY_ROWS + row) * blocks + ib];
                dst->scales[row] = src->d;
                // Five 2-bit codes always fit in two source bytes.
                for (int g = 0; g < TERNARY_GROUPS - 1; ++g) {
                    const int bit = ENCODE_BITS * g;
                    const uint8_t *bytes = src->qs + bit / 8;
                    const unsigned bits = bytes[0] | ((unsigned)bytes[1] << 8);
                    dst->codes[g][row] = encode[(bits >> (bit % 8)) & (sizeof(encode) - 1)];
                }
                // Pad the last three codes with two neutral codes (weight 0).
                const unsigned tail = (src->qs[sizeof(src->qs) - 1] >> 2) | (1u << 6) | (1u << 8);
                dst->codes[TERNARY_GROUPS - 1][row] = encode[tail];
            }
        }
    }
}

static TERNARY_SIMD void prepare_lookup(const block_q8_K128 *activation, TernaryLookup *tables)
{
    // Each positive code splits into a low three-trit code in [-13, 13]
    // and a multiple of 27. These lane masks select coefficients -1 and +1.
    static const __mmask32 low_digit[3][2] = {
        {0x49249249u, 0x24924924u},
        {0x381c0e07u, 0x070381c0u},
        {0xf80001ffu, 0x07fc0000u},
    };
    static const __mmask32 high_digit[4][2][2] = {
        {{0x00000000u, 0xffffc000u}, {0x00000000u, 0x00000000u}},
        {{0xfffffe00u, 0x000001ffu}, {0x00000000u, 0xfffffe00u}},
        {{0x0000000fu, 0x80000000u}, {0x00000000u, 0xffffffffu}},
        {{0xfc000000u, 0x03ffffffu}, {0xfc000000u, 0x03ffffffu}}
    };
    // Each lane selects (code + 13) % 27 from the low sums.
    static const uint16_t indices[4][32] = {
        {13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17},
        {18, 19, 20, 21, 22, 23, 24, 25, 26, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22},
        {23, 24, 25, 26, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 0},
        {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 0, 1, 2, 3, 4, 5}
    };
    const __m512i zero = _mm512_setzero_si512();
    for (int group = 0; group < TERNARY_GROUPS; ++group) {
        const int8_t *values = activation->qs + group * TRITS_PER_CODE;
        __m512i low_sums = zero;
        for (int dig = 0; dig < 3; ++dig) {
            const __m512i v = _mm512_set1_epi16(values[dig]);
            low_sums = _mm512_mask_sub_epi16(low_sums, low_digit[dig][0], low_sums, v);
            low_sums = _mm512_mask_add_epi16(low_sums, low_digit[dig][1], low_sums, v);
        }
        // The final group has three trits and needs no high-digit inputs.
        const __m512i a = group == TERNARY_GROUPS - 1 ? zero : _mm512_set1_epi16(values[3]);
        const __m512i b = group == TERNARY_GROUPS - 1 ? zero : _mm512_set1_epi16(values[4]);
        __m256i lo[4], hi[4];
        for (int part = 0; part < 4; ++part) {
            __m512i sum = _mm512_permutexvar_epi16(_mm512_loadu_si512(indices[part]), low_sums);
            sum = _mm512_mask_sub_epi16(sum, high_digit[part][0][0], sum, a);
            sum = _mm512_mask_add_epi16(sum, high_digit[part][0][1], sum, a);
            sum = _mm512_mask_sub_epi16(sum, high_digit[part][1][0], sum, b);
            sum = _mm512_mask_add_epi16(sum, high_digit[part][1][1], sum, b);
            lo[part] = _mm512_cvtepi16_epi8(sum);
            hi[part] = _mm512_cvtepi16_epi8(_mm512_srli_epi16(sum, 8));
        }
        for (int i = 0; i < 2; ++i) {
            tables[group].low[i] = _mm512_inserti64x4(_mm512_castsi256_si512(lo[2*i]), lo[2*i+1], 1);
            tables[group].high[i] = _mm512_inserti64x4(_mm512_castsi256_si512(hi[2*i]), hi[2*i+1], 1);
        }
    }
}

// The callers supply a constant batch size so the compiler can specialize
// the single-token path and reuse each weight load in the multi-token path.
static TERNARY_SIMD inline __attribute__((always_inline))
void block_dot(const TernaryWeights *weights, const uint8_t *read_ahead,
               int count, TernaryLookup tables[][TERNARY_GROUPS], __m512i sums[][2])
{
    const __m512i zero = _mm512_setzero_si512();
    const uint64_t low_lanes = UINT64_C(0x00ff00ff00ff00ff);
    for (int token = 0; token < count; ++token) {
        sums[token][0] = zero;
        sums[token][1] = zero;
    }
    // An exact sum of 128 int8 activations weighted by trits fits in int16.
    for (int group = 0; group < TERNARY_GROUPS; ++group) {
        _mm_prefetch((const char *)(read_ahead + group * TERNARY_ROWS), _MM_HINT_T2);
        const __m512i code = _mm512_loadu_si512(weights->codes[group]);
        const uint64_t negative = _mm512_movepi8_mask(code);
        const __mmask32 negative_a = _pext_u64(negative, low_lanes);
        const __mmask32 negative_b = _pext_u64(negative, ~low_lanes);
        for (int token = 0; token < count; ++token) {
            const TernaryLookup *table = &tables[token][group];
            const __m512i low = _mm512_permutex2var_epi8(table->low[0], code, table->low[1]);
            const __m512i high = _mm512_permutex2var_epi8(table->high[0], code, table->high[1]);
            const __m512i a = _mm512_unpacklo_epi8(low, high);
            const __m512i b = _mm512_unpackhi_epi8(low, high);
            const __m512i signed_a = _mm512_mask_sub_epi16(a, negative_a, zero, a);
            const __m512i signed_b = _mm512_mask_sub_epi16(b, negative_b, zero, b);
            sums[token][0] = _mm512_add_epi16(sums[token][0], signed_a);
            sums[token][1] = _mm512_add_epi16(sums[token][1], signed_b);
        }
    }
}

static TERNARY_SIMD inline __attribute__((always_inline))
void matmul_tile(const struct ggml_tensor *weights, const block_q8_K128 *const activation[],
                 char *output, size_t output_stride, size_t tile, size_t prefetch_end,
                 int blocks, int count, TernaryLookup lookup[blocks][count][TERNARY_GROUPS],
                 int first_block, int end_block, bool striped_output)
{
    const TernaryWeights *packed = weights->data;
    __m512 out[TERNARY_MAX_BATCH][4];
    for (int token = 0; token < count; ++token) {
        for (int i = 0; i < 4; ++i) {
            out[token][i] = first_block ? _mm512_loadu_ps(
                (float *)(output + token * output_stride) + tile * TERNARY_ROWS + 16 * i) :
                _mm512_setzero_ps();
        }
    }
    for (int ib = first_block; ib < end_block; ++ib) {
        const size_t index = striped_output ? output_block_index(tile, ib) : tile * blocks + ib;
        const TernaryWeights *block = &packed[index];
        // Stream eight cache lines ahead without prefetching past the range.
        const size_t offset = index * sizeof(*packed) + offsetof(TernaryWeights, codes);
        const bool last_block = striped_output && ib < SHORTLIST_PREFIX
            ? end_block - first_block != 1 || tile + 1 == prefetch_end
            : (tile + 1 == prefetch_end || end_block < blocks) && ib + 1 == end_block;
        const uint8_t *read_ahead = (const uint8_t *)packed + offset + (last_block ? 0 : 8 * TERNARY_ROWS);
        __m512i sums[TERNARY_MAX_BATCH][2];
        block_dot(block, read_ahead, count, lookup[ib], sums);

        for (int token = 0; token < count; ++token) {
            // Undo the lane interleave from unpacklo/unpackhi.
            const __m512i low = sums[token][0], high = sums[token][1];
            const __m512i dot01 = _mm512_permutex2var_epi64(low, _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11), high);
            const __m512i dot23 = _mm512_permutex2var_epi64(low, _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15), high);
            const __m512i dot[4] = {
                _mm512_cvtepi16_epi32(_mm512_castsi512_si256(dot01)),
                _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(dot01, 1)),
                _mm512_cvtepi16_epi32(_mm512_castsi512_si256(dot23)),
                _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(dot23, 1))
            };
            // Match IK's accumulation order and one rounded FMA per block.
            const __m512 scale_y = _mm512_set1_ps(activation[token][ib].d);
            for (int i = 0; i < 4; ++i) {
                const __m256i scale_half = _mm256_loadu_si256((const __m256i *)(block->scales + 16 * i));
                const __m512 scale = _mm512_mul_ps(_mm512_cvtph_ps(scale_half), scale_y);
                out[token][i] = _mm512_fmadd_ps(scale, _mm512_cvtepi32_ps(dot[i]), out[token][i]);
            }
        }
    }
    for (int token = 0; token < count; ++token) {
        float *row = (float *)(output + token * output_stride);
        for (int i = 0; i < 4; ++i) {
            _mm512_storeu_ps(row + tile * TERNARY_ROWS + 16 * i, out[token][i]);
        }
    }
}

static TERNARY_SIMD inline __attribute__((always_inline))
void matmul_tile_range(const struct ggml_tensor *weights, const char *input, size_t input_stride,
                       char *output, size_t output_stride, size_t begin, size_t end, int count)
{
    const int blocks = (int)weights->ne[0] / MINI_TERNARY_BLOCK;
    const block_q8_K128 *activation[TERNARY_MAX_BATCH];
    TernaryLookup lookup[blocks][count][TERNARY_GROUPS];
    for (int token = 0; token < count; ++token) {
        activation[token] = (const block_q8_K128 *)(input + token * input_stride);
    }
    for (int ib = 0; ib < blocks; ++ib) {
        for (int token = 0; token < count; ++token) {
            prepare_lookup(&activation[token][ib], lookup[ib][token]);
        }
    }

    if (weights->op_params[MINI_OUTPUT_LAYOUT_PARAM]) {
        // Reuse each prefix block's lookups across adjacent tiles. Eight
        // tiles keep the partial logits small enough for five output rows.
        for (size_t stripe = begin; stripe < end;) {
            const size_t next = (stripe / FULL_OUTPUT_STRIPE_TILES + 1) * FULL_OUTPUT_STRIPE_TILES;
            const size_t stripe_end = next < end ? next : end;
            for (int ib = 0; ib < SHORTLIST_PREFIX; ++ib) {
                for (size_t tile = stripe; tile < stripe_end; ++tile) {
                    matmul_tile(weights, activation, output, output_stride, tile, stripe_end,
                                blocks, count, lookup, ib, ib + 1, true);
                }
            }
            // The suffix is stored tile by tile. Resume each row's FMA order.
            for (size_t tile = stripe; tile < stripe_end; ++tile) {
                matmul_tile(weights, activation, output, output_stride, tile, end,
                            blocks, count, lookup, SHORTLIST_PREFIX, blocks, true);
            }
            stripe = stripe_end;
        }
    } else {
        for (size_t tile = begin; tile < end; ++tile) {
            matmul_tile(weights, activation, output, output_stride, tile, end,
                        blocks, count, lookup, 0, blocks, false);
        }
    }
}

#ifdef MINI_TERNARY_WORK_SHARING
TERNARY_SIMD void mini_ternary_matvec_shared(const struct ggml_tensor *weights, const void *input,
                                           float *output, atomic_int *next_tile)
{
    const int blocks = (int)weights->ne[0] / MINI_TERNARY_BLOCK;
    const int tiles = (int)(weights->ne[1] / TERNARY_ROWS);
    const block_q8_K128 *activation[] = {input};
    TernaryLookup lookup[blocks][1][TERNARY_GROUPS];
    for (int ib = 0; ib < blocks; ++ib) {
        prepare_lookup(&activation[0][ib], lookup[ib][0]);
    }

    // Each worker claims a tile only when it is ready to compute it.
    for (int tile = atomic_fetch_add_explicit(next_tile, 1, memory_order_relaxed);
         tile < tiles;
         tile = atomic_fetch_add_explicit(next_tile, 1, memory_order_relaxed)) {
        matmul_tile(weights, activation, (char *)output, 0, (size_t)tile, (size_t)tiles,
                    blocks, 1, lookup, 0, blocks, false);
    }
}
#endif

// Keep the decode kernel separate from the larger paired prefill kernel.
static TERNARY_SIMD __attribute__((noinline))
void matvec_tile_range(const struct ggml_tensor *weights, const char *input, char *output,
                       size_t begin, size_t end)
{
    matmul_tile_range(weights, input, 0, output, 0, begin, end, 1);
}

typedef struct {
    float score;
    size_t tile;
} CandidateTile;

// A bounded min-heap keeps the best partial tile scores for each worker.
static void offer_tile(CandidateTile heap[], size_t *count, size_t capacity, CandidateTile next)
{
    size_t index = 0;
    if (*count < capacity) {
        index = (*count)++;
        while (index && next.score < heap[(index - 1) / 2].score) {
            heap[index] = heap[(index - 1) / 2];
            index = (index - 1) / 2;
        }
    } else {
        if (next.score <= heap[0].score) {
            return;
        }
        while (2 * index + 1 < *count) {
            size_t child = 2 * index + 1;
            if (child + 1 < *count && heap[child + 1].score < heap[child].score) {
                ++child;
            }
            if (next.score <= heap[child].score) {
                break;
            }
            heap[index] = heap[child];
            index = child;
        }
    }
    heap[index] = next;
}

static TERNARY_SIMD inline float tile_score(const float *output, size_t tile)
{
    const float *proxy = output + tile * TERNARY_ROWS;
    const __m512 a = _mm512_max_ps(_mm512_loadu_ps(proxy), _mm512_loadu_ps(proxy + 16));
    const __m512 b = _mm512_max_ps(_mm512_loadu_ps(proxy + 32), _mm512_loadu_ps(proxy + 48));
    return _mm512_reduce_max_ps(_mm512_max_ps(a, b));
}

static TERNARY_SIMD __attribute__((noinline))
void matvec_shortlist(const struct ggml_tensor *weights, const void *input, float *output,
                      size_t begin, size_t end)
{
    const block_q8_K128 *activation[] = {input};
    TernaryLookup lookup[SHORTLIST_BLOCKS][1][TERNARY_GROUPS];
    for (int ib = 0; ib < SHORTLIST_BLOCKS; ++ib) {
        prepare_lookup(&activation[0][ib], lookup[ib][0]);
    }

    const size_t special_begin = MINI_SHORTLIST_VOCAB / TERNARY_ROWS - SHORTLIST_SPECIAL_TILES;
    const size_t capacity = (end - begin + SHORTLIST_DIVISOR - 1) / SHORTLIST_DIVISOR;
    CandidateTile heap[capacity];
    size_t count = 0;
    // A stripe's partial logits and the lookup for one block fit in L1 on Tiger Lake.
    const size_t ordinary_end = end < special_begin ? end : special_begin;
    for (size_t begin_stripe = begin; begin_stripe < ordinary_end;) {
        size_t end_stripe = (begin_stripe / OUTPUT_STRIPE_TILES + 1) * OUTPUT_STRIPE_TILES;
        if (end_stripe > ordinary_end) {
            end_stripe = ordinary_end;
        }
        for (int ib = 0; ib < SHORTLIST_PREFIX; ++ib) {
            for (size_t tile = begin_stripe; tile < end_stripe; ++tile) {
                matmul_tile(weights, activation, (char *)output, 0, tile, end_stripe,
                            SHORTLIST_BLOCKS, 1, lookup, ib, ib + 1, true);
            }
        }
        for (size_t tile = begin_stripe; tile < end_stripe; ++tile) {
            offer_tile(heap, &count, capacity, (CandidateTile){tile_score(output, tile), tile});
        }
        begin_stripe = end_stripe;
    }

    bool keep[end - begin];
    memset(keep, 0, sizeof(keep));
    for (size_t i = 0; i < count; ++i) {
        keep[heap[i].tile - begin] = true;
    }
    // Resume the original FMA sequence on retained tiles. Score the reserved
    // final tiles in full so an end-of-generation token can always compete.
    const __m512 omitted = _mm512_set1_ps(-INFINITY);
    for (size_t tile = begin; tile < end; ++tile) {
        if (tile >= special_begin) {
            matmul_tile(weights, activation, (char *)output, 0, tile, end,
                        SHORTLIST_BLOCKS, 1, lookup, 0, SHORTLIST_BLOCKS, true);
        } else if (keep[tile - begin]) {
            matmul_tile(weights, activation, (char *)output, 0, tile, tile + 1,
                        SHORTLIST_BLOCKS, 1, lookup, SHORTLIST_PREFIX, SHORTLIST_BLOCKS, true);
        } else {
            for (int row = 0; row < TERNARY_ROWS; row += 16) {
                _mm512_storeu_ps(output + tile * TERNARY_ROWS + row, omitted);
            }
        }
    }
}

TERNARY_SIMD void mini_ternary_matmul(const struct ggml_tensor *weights, const void *input,
                                    size_t input_stride, void *output, size_t output_stride,
                                    int64_t tokens, int worker, int workers)
{
    const size_t tiles = (size_t)weights->ne[1] / TERNARY_ROWS;
    const size_t begin = tiles * worker / workers;
    const size_t end = tiles * (worker + 1) / workers;
    if (begin == end) {
        return;
    }

    if (tokens == 1 && weights->op_params[MINI_SHORTLIST_PARAM]) {
        matvec_shortlist(weights, input, output, begin, end);
        return;
    }

    // Prompt verification evaluates five rows. Share each weight load
    // and sign mask across all five rows.
    if (tokens == TERNARY_MAX_BATCH) {
        matmul_tile_range(weights, input, input_stride, output, output_stride,
                          begin, end, TERNARY_MAX_BATCH);
        return;
    }
    int64_t token = 0;
    for (; tokens - token >= TERNARY_BATCH; token += TERNARY_BATCH) {
        matmul_tile_range(weights, (const char *)input + token * input_stride, input_stride,
                          (char *)output + token * output_stride, output_stride, begin, end, TERNARY_BATCH);
    }
    if (token < tokens) {
        matvec_tile_range(weights, (const char *)input + token * input_stride,
                          (char *)output + token * output_stride, begin, end);
    }
}

#else

bool mini_ternary_supported(void)
{
    return false;
}

bool mini_ternary_can_pack(const struct ggml_tensor *tensor)
{
    (void)tensor;
    return false;
}

void mini_ternary_pack(const struct ggml_tensor *source, struct ggml_tensor *packed)
{
    (void)source;
    (void)packed;
    GGML_ABORT("unsupported ternary packing");
}

void mini_ternary_matmul(const struct ggml_tensor *weights, const void *input,
                         size_t input_stride, void *output, size_t output_stride,
                         int64_t tokens, int worker, int workers)
{
    (void)weights;
    (void)input;
    (void)input_stride;
    (void)output;
    (void)output_stride;
    (void)tokens;
    (void)worker;
    (void)workers;
    GGML_ABORT("unsupported ternary kernel");
}

#endif

static void signed_hadamard_block(float *output, const float *input, const float *signs, int width)
{
    int step = 1;
#if defined(__AVX512F__)
    if (width >= 16) {
        // Apply the signs while loading the first four butterfly stages.
        for (int i = 0; i < width; i += 16) {
            __m512 v = _mm512_mul_ps(_mm512_loadu_ps(input + i), _mm512_loadu_ps(signs + i));
            __m512 p = _mm512_permute_ps(v, _MM_SHUFFLE(2, 3, 0, 1));
            v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xaaaa, p, v);
            p = _mm512_permute_ps(v, _MM_SHUFFLE(1, 0, 3, 2));
            v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xcccc, p, v);
            p = _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(2, 3, 0, 1));
            v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xf0f0, p, v);
            p = _mm512_shuffle_f32x4(v, v, _MM_SHUFFLE(1, 0, 3, 2));
            v = _mm512_mask_sub_ps(_mm512_add_ps(v, p), 0xff00, p, v);
            _mm512_storeu_ps(output + i, v);
        }
        step = 16;
    }
#endif
    if (step == 1) {
        for (int i = 0; i < width; ++i) {
            output[i] = input[i] * signs[i];
        }
    }
    for (; step < width; step *= 2) {
        for (int i = 0; i < width; i += 2 * step) {
            for (int j = i; j < i + step; ++j) {
                const float a = output[j], b = output[j + step];
                output[j] = a + b;
                output[j + step] = a - b;
            }
        }
    }

    // Match IK's per-stage rounding of the normalization factor.
    float scale = 1.0f;
    for (int h = 1; h < width; h *= 2) {
        scale *= 0.707106781f;
    }
    for (int i = 0; i < width; ++i) {
        output[i] *= scale;
    }
}

void mini_hadamard_signed(struct ggml_tensor *output, int worker, int workers)
{
    const int width = output->op_params[0];
    const int64_t blocks = ggml_nelements(output) / width;
    const int64_t blocks_per_worker = (blocks + workers - 1) / workers;
    const int64_t begin = blocks_per_worker * worker;
    const int64_t end = begin + blocks_per_worker < blocks ? begin + blocks_per_worker : blocks;
    const struct ggml_tensor *signs = output->src[1];
    const float *input = output->src[0]->data;
    const float *factors = signs->data;
    float *values = output->data;
    for (int64_t block = begin; block < end; ++block) {
        const int64_t offset = block * width;
        signed_hadamard_block(values + offset, input + offset,
                              factors + offset % signs->ne[0], width);
    }
}

bool mini_ternary_repack(struct ggml_tensor *tensor)
{
    const char *name = ggml_get_name(tensor);
    const char *projection = strncmp(name, "blk.", 4) == 0 ? strchr(name + 4, '.') : NULL;
    if (!projection || (strcmp(projection, ".ffn_gate.weight") &&
                        strcmp(projection, ".ffn_up.weight") &&
                        strcmp(projection, ".attn_qkv.weight")) ||
        tensor->extra || !ggml_is_contiguous(tensor) || !mini_ternary_can_pack(tensor)) {
        return false;
    }

    const size_t row_size = ggml_row_size(MINI_TYPE_PQ2_COMPACT, tensor->ne[0]);
    const size_t size = row_size * (size_t)tensor->ne[1];
    // Stage the packed tiles before writing them back to the original allocation.
    void *data = malloc(size);
    if (!data) {
        return false;
    }

    struct ggml_tensor packed = *tensor;
    packed.data = data;
    mini_ternary_pack(tensor, &packed);
    memcpy(tensor->data, data, size);
    free(data);

    tensor->type = MINI_TYPE_PQ2_COMPACT;
    tensor->nb[0] = MINI_TERNARY_BYTES;
    tensor->nb[1] = row_size;
    tensor->nb[2] = size;
    tensor->nb[3] = size;
    return true;
}
