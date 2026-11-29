#pragma once

#include <stddef.h>
#include <stdint.h>

struct ggml_threadpool;

enum { MINI_OUTPUT_VOCAB = 128000, MINI_OUTPUT_MAX_EOG = 64 };

void mini_enable_fast_output(struct ggml_threadpool *pool, const int32_t *eog, size_t count);
