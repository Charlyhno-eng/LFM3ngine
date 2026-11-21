#ifndef MINI_ENGINE_H
#define MINI_ENGINE_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum { MINI_QUESTION_BYTES = 65536 };
#ifdef MINI_IK
enum { MINI_MAX_AUTO_THREADS = 4 };
#else
enum { MINI_MAX_AUTO_THREADS = 2 };
#endif

typedef struct MiniEngine MiniEngine;

typedef struct {
    const char *model_path;
    int threads; // Zero selects a thread count for the available cores.
    int context;
    int max_tokens;
    uint32_t seed;
    bool greedy;
    bool low_memory;
} MiniOptions;

typedef struct {
    int tokens;
    double tokens_per_second;
    double first_seconds;
} MiniStats;

typedef enum {
    MINI_DONE,
    MINI_LIMIT,
    MINI_STOPPED,
    MINI_ERROR,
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

#ifdef MINI_GUI
int mini_gui(const MiniOptions *options);
#endif

#endif
