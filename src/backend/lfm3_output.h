#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ggml_threadpool;

enum { MINI_OUTPUT_VOCAB = 128000, MINI_OUTPUT_MAX_EOG = 64, MINI_OUTPUT_MAX_THREADS = 4 };

void mini_enable_fast_output(struct ggml_threadpool *pool, const int32_t *eog, size_t count);
void mini_reset_decode_cache(struct ggml_threadpool *pool);

typedef bool (*mini_output_check)(const float *logits, void *data,
                                  const int32_t **allowed_rows, size_t *allowed_count);
void mini_set_output_policy(struct ggml_threadpool *pool, bool full_logits,
                            mini_output_check check, void *data);
