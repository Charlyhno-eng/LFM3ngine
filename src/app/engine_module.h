#ifndef MINI_ENGINE_MODULE_H
#define MINI_ENGINE_MODULE_H

#include "engine.h"

typedef struct {
    MiniEngine *(*open)(const MiniOptions *, atomic_bool *, const char **);
    void (*close)(MiniEngine *);
    void (*reset)(MiniEngine *);
    MiniEngineStatus (*status)(const MiniEngine *);
    MiniResult (*generate)(MiniEngine *, const char *, atomic_bool *, MiniOutput, void *);
} MiniEngineApi;

extern const MiniEngineApi mini_engine_api_v3;

#endif
