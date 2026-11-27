#pragma once

enum { MINI_K_PREFETCH_LOOKAHEAD = 2 };

#if defined(MINI_GCC_K_QUANTS) && defined(__AVX2__) && defined(__AVX512F__)
#define MINI_X86_K_ROWS 1

#include <stddef.h>
#include <stdint.h>

void mini_q4_k_rows(int n, float * out, const char * weights, const void * activation,
                    size_t stride, int64_t rows, int64_t prefetch_rows);
void mini_q6_k_rows(int n, float * out, const char * weights, const void * activation,
                    size_t stride, int64_t rows, int64_t prefetch_rows);
#else
#define MINI_X86_K_ROWS 0
#endif
