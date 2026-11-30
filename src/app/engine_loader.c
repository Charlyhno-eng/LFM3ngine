#define _POSIX_C_SOURCE 200809L
#include "engine_module.h"

#include <dlfcn.h>
#include <limits.h>
#include <string.h>
#include <unistd.h>

// The line reader or the interactive worker is the sole caller of this API.
static const MiniEngineApi *api;

static bool load_engine(const char **error)
{
    static const char module[] = "mini-inference-engine.so";
    char path[PATH_MAX];
    const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (length <= 0 || (size_t)length == sizeof(path) - 1) {
        *error = "Cannot locate the inference engine.";
        return false;
    }
    path[length] = '\0';
    char *name = strrchr(path, '/');
    if (!name || (size_t)(name + 1 - path) + sizeof(module) > sizeof(path)) {
        *error = "Cannot locate the inference engine.";
        return false;
    }
    strcpy(name + 1, module);

    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        *error = "Cannot open mini-inference-engine.so beside mini-inference.";
        return false;
    }
    api = dlsym(handle, "mini_engine_api_v3");
    if (!api) {
        dlclose(handle);
        *error = "Incompatible inference engine.";
        return false;
    }
    return true;
}

MiniEngine *mini_open(const MiniOptions *options, atomic_bool *cancel, const char **error)
{
    return (api || load_engine(error)) ? api->open(options, cancel, error) : NULL;
}

void mini_close(MiniEngine *engine)
{
    if (engine) {
        api->close(engine);
    }
}

MiniEngineStatus mini_status(const MiniEngine *engine)
{
    return engine ? api->status(engine) : (MiniEngineStatus){0};
}

void mini_reset(MiniEngine *engine)
{
    api->reset(engine);
}

MiniResult mini_generate(MiniEngine *engine, const char *question, atomic_bool *cancel,
                         MiniOutput output, void *data)
{
    return api->generate(engine, question, cancel, output, data);
}
