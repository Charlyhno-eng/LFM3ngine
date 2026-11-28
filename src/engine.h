#ifndef MINI_ENGINE_H
#define MINI_ENGINE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { MINI_QUESTION_BYTES = 65536 };

typedef struct MiniEngine MiniEngine;

typedef struct {
    const char *model_path;
    int threads; // Zero selects a thread count for the available cores.
    int context;
    int max_tokens;
    uint32_t seed;
    bool greedy;
    bool quiet_backend;
#ifdef MINI_SPECULATIVE_BENCH
    int speculative_width;
    uint32_t skip_ffn;
#endif
} MiniOptions;

typedef struct {
    int tokens;
    double tokens_per_second;
    double first_seconds;
#ifdef MINI_SPECULATIVE_BENCH
    int drafts_proposed;
    int drafts_accepted;
    int verification_batches;
    double draft_seconds;
    double verification_seconds;
#endif
} MiniStats;

typedef enum {
    MINI_DONE,
    MINI_LIMIT,
    MINI_STOPPED,
} MiniStatus;

typedef struct {
    MiniStatus status;
    MiniStats stats;
    bool context_reset;
    const char *error;
} MiniResult;

typedef void (*MiniOutput)(const char *bytes, size_t length, MiniStats stats, void *data);

MiniEngine *mini_open(const MiniOptions *options, atomic_bool *cancel, const char **error);
void mini_close(MiniEngine *engine);
void mini_reset(MiniEngine *engine);
MiniResult mini_generate(MiniEngine *engine, const char *question, atomic_bool *cancel,
                         MiniOutput output, void *data);

#endif
