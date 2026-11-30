#pragma once

#include <stdbool.h>

struct ggml_threadpool;

#ifdef __cplusplus
extern "C" {
#endif

void mini_cpu_set_short_decode(struct ggml_threadpool *pool, bool enabled);
bool mini_cpu_short_decode(const struct ggml_threadpool *pool);

#ifdef __cplusplus
}
#endif
