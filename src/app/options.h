#pragma once

#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

enum { DEFAULT_CONTEXT = 4096, DEFAULT_MAX_TOKENS = 1024 };

static inline const char *mini_default_model(void)
{
    const char *override = getenv("MINI_MODEL");
    if (override && *override) {
        return override;
    }
    static const char path[] = "/home/charly/Documents/Autres/IA-models/LFM3-1.7B-Q4_K_M.gguf";
    struct stat file;
    return stat(path, &file) == 0 && S_ISREG(file.st_mode) && access(path, R_OK) == 0 ?
        path : NULL;
}
