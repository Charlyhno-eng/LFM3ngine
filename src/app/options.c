#define _POSIX_C_SOURCE 200809L
#include "options.h"

#include <stdio.h>
#include <string.h>
#include <unistd.h>

static const char default_model[] = "Ternary-Bonsai-2-2B-PQ2_0.gguf";

const char *mini_find_model(void)
{
    static char path[4096];
    char executable[4096];
    const char *directories[] = { "model", "Models", "models" };
    for (size_t i = 0; i < sizeof(directories) / sizeof(*directories); ++i) {
        snprintf(path, sizeof(path), "%s/%s", directories[i], default_model);
        if (access(path, R_OK) == 0) {
            return path;
        }
    }

    const ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (length > 0 && (size_t)length < sizeof(executable) - 1) {
        executable[length] = '\0';
        char *slash = strrchr(executable, '/');
        if (slash) {
            *slash = '\0';
            for (unsigned level = 0; level < 2; ++level) {
                for (size_t i = 0; i < sizeof(directories) / sizeof(*directories); ++i) {
                    int n = snprintf(path, sizeof(path), "%s/%s/%s", executable, directories[i], default_model);
                    if (n > 0 && (size_t)n < sizeof(path) && access(path, R_OK) == 0) {
                        return path;
                    }
                }
                slash = strrchr(executable, '/');
                if (!slash) {
                    break;
                }
                *slash = '\0';
            }
        }
    }
    snprintf(path, sizeof(path), "model/%s", default_model);
    return path;
}
