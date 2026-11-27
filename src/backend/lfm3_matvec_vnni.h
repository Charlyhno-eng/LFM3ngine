#pragma once

#if MINI_X86_K_ROWS && defined(__AVX512BW__) && defined(__AVX512VNNI__)
#define MINI_X86_K_VNNI 1

#include <immintrin.h>

static inline __m256i mini_fold_k_sums(__m512i sums) {
    return _mm256_add_epi32(_mm512_castsi512_si256(sums), _mm512_extracti64x4_epi64(sums, 1));
}

// Pair sums fit in int16_t even for Q6_K (2 * 63 * 128). VNNI folds pairs
// with the same scale into int32_t, before the original floating-point math.
static inline __attribute__((always_inline)) __m256i mini_q4_k_scaled_products(
        const uint8_t * weights, const int8_t * activation, __m128i scales) {
    const __m512i low_mask = _mm512_set1_epi8(0x0f);
    const __m512i scale_bytes = _mm512_broadcast_i32x4(scales);
    const __m512i scale_order = _mm512_mask_blend_epi16(0xffff0000, _mm512_set1_epi16(0x0100),
                                                       _mm512_set1_epi16(0x0302));
    __m512i sums = _mm512_setzero_si512();
    for (int group = 0; group < 4; ++group) {
        // The two halves use the low and high nibbles of the same 32 bytes.
        const __m512i packed = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) (weights + group * 32)));
        const __m512i unpacked = _mm512_mask_srli_epi16(packed, 0xffff0000, packed, 4);
        const __m512i values = _mm512_loadu_si512(activation + group * 64);
        const __m512i indices = _mm512_add_epi8(scale_order, _mm512_set1_epi8(group * 4));
        const __m512i scale_pairs = _mm512_shuffle_epi8(scale_bytes, indices);
        const __m512i pairs = _mm512_maddubs_epi16(_mm512_and_si512(unpacked, low_mask), values);
        sums = _mm512_dpwssd_epi32(sums, scale_pairs, pairs);
    }
    return mini_fold_k_sums(sums);
}

static inline __attribute__((always_inline)) __m256i mini_q6_k_scaled_products(
        const uint8_t * low, const uint8_t * high, const int8_t * activation, __m128i scales) {
    const __m512i low_mask = _mm512_set1_epi8(0x0f);
    const __m512i high_mask = _mm512_set1_epi8(0x30);
    const __m512i scale_bytes = _mm512_broadcast_i32x4(scales);
    const __m512i scale_order = _mm512_set_epi64(0x0303030303030303, 0x0303030303030303,
                                                0x0202020202020202, 0x0202020202020202,
                                                0x0101010101010101, 0x0101010101010101,
                                                0x0000000000000000, 0x0000000000000000);
    __m512i sums = _mm512_setzero_si512();
    for (int group = 0; group < 2; ++group) {
        // Each half unpacks a different two-bit field from the same high bytes.
        const __m512i nibbles = _mm512_loadu_si512(low + group * 64);
        const __m512i planes = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i *) (high + group * 32)));
        const __m512i high_first = _mm512_mask_slli_epi16(_mm512_slli_epi16(planes, 4), 0xffff0000, planes, 2);
        const __m512i high_second = _mm512_mask_srli_epi16(planes, 0xffff0000, planes, 2);
        const __m512i first = _mm512_or_si512(_mm512_and_si512(nibbles, low_mask),
                                             _mm512_and_si512(high_first, high_mask));
        const __m512i second = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(nibbles, 4), low_mask),
                                              _mm512_and_si512(high_second, high_mask));
        const __m512i indices = _mm512_add_epi8(scale_order, _mm512_set1_epi8(group * 8));
        const __m512i scale_first = _mm512_srai_epi16(_mm512_shuffle_epi8(scale_bytes, indices), 8);
        const __m512i scale_second = _mm512_srai_epi16(
            _mm512_shuffle_epi8(scale_bytes, _mm512_add_epi8(indices, _mm512_set1_epi8(4))), 8);
        const __m512i values_first = _mm512_loadu_si512(activation + group * 128);
        const __m512i values_second = _mm512_loadu_si512(activation + group * 128 + 64);
        sums = _mm512_dpwssd_epi32(sums, scale_first, _mm512_maddubs_epi16(first, values_first));
        sums = _mm512_dpwssd_epi32(sums, scale_second, _mm512_maddubs_epi16(second, values_second));
    }
    return mini_fold_k_sums(sums);
}

#else
#define MINI_X86_K_VNNI 0
#endif
