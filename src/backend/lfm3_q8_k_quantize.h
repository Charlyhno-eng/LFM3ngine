#pragma once

#if MINI_X86_K_ROWS && defined(__AVX512BW__)
static void mini_quantize_q8_k(const float *x, block_q8_K *blocks, int64_t k)
{
    assert(k % QK_K == 0);
    if (_MM_GET_ROUNDING_MODE() != _MM_ROUND_NEAREST) {
        quantize_row_q8_K_ref(x, blocks, k);
        return;
    }

    const __m512i magnitude_mask = _mm512_set1_epi32(INT32_MAX);
    for (int64_t i = 0; i < k / QK_K; ++i, x += QK_K) {
        __m512i maxima = _mm512_setzero_si512();
        for (int j = 0; j < QK_K; j += 16) {
            const __m512i bits = _mm512_castps_si512(_mm512_loadu_ps(x + j));
            maxima = _mm512_max_epu32(maxima, _mm512_and_si512(bits, magnitude_mask));
        }
        const uint32_t max_bits = _mm512_reduce_max_epu32(maxima);
        // The unsigned magnitude ordering also sends infinities and NaNs to
        // the reference path. A zero block has its own reference handling.
        if (max_bits == 0 || max_bits >= UINT32_C(0x7f800000)) {
            quantize_row_q8_K_ref(x, blocks + i, QK_K);
            continue;
        }

        // The sign of the first maximum determines the sign of the scale.
        const __m512i maximum = _mm512_set1_epi32((int32_t)max_bits);
        int j = 0;
        unsigned matches;
        do {
            const __m512i bits = _mm512_castps_si512(_mm512_loadu_ps(x + j));
            matches = _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, magnitude_mask), maximum);
            j += 16;
        } while (!matches);
        const float scale = -127.0f / x[j - 16 + __builtin_ctz(matches)];
        if (!isfinite(scale)) {
            quantize_row_q8_K_ref(x, blocks + i, QK_K);
            continue;
        }

        const __m512 factor = _mm512_set1_ps(scale);
        for (j = 0; j < QK_K; j += 16) {
            const __m512 scaled = _mm512_mul_ps(_mm512_loadu_ps(x + j), factor);
            const __m512i rounded = _mm512_cvtps_epi32(scaled);
            _mm_storeu_si128((__m128i *)(blocks[i].qs + j), _mm512_cvtsepi32_epi8(rounded));
            blocks[i].bsums[j / 16] = (int16_t)_mm512_reduce_add_epi32(rounded);
        }
        blocks[i].d = 1.0f / scale;
    }
}
#endif
