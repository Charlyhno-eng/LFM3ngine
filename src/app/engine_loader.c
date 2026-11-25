#include "engine_module.h"

#include <dlfcn.h>
#include <glib.h>

const MiniEngineApi *mini_load_engine(void **module)
{
    GError *error = NULL;
    char *executable = g_file_read_link("/proc/self/exe", &error);
    if (!executable) {
        g_printerr("Cannot locate the inference engine: %s\n", error->message);
        g_error_free(error);
        return NULL;
    }

    char *directory = g_path_get_dirname(executable);
    char *path = g_build_filename(directory, "mini-inference-engine.so", NULL);
    void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    g_free(path);
    g_free(directory);
    g_free(executable);
    if (!handle) {
        g_printerr("Cannot open the inference engine: %s\n", dlerror());
        return NULL;
    }

    dlerror();
    const MiniEngineApi *api = dlsym(handle, "mini_engine_api_v1");
    const char *symbol_error = dlerror();
    if (symbol_error) {
        g_printerr("Incompatible inference engine: %s\n", symbol_error);
        dlclose(handle);
        return NULL;
    }
    *module = handle;
    return api;
}
