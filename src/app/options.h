#pragma once

#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

enum { MIN_CONTEXT = 128, DEFAULT_CHAT_CONTEXT = 32000, MAX_CONTEXT = 32768, DEFAULT_MAX_TOKENS = 1024 };

static inline int mini_default_context(void)
{
    const char *setting = getenv("MINI_CONTEXT");
    if (setting && *setting >= '0' && *setting <= '9') {
        char *end;
        const long context = strtol(setting, &end, 10);
        if (*end == '\0' && context >= MIN_CONTEXT && context <= MAX_CONTEXT) {
            return (int)context;
        }
    }
    return DEFAULT_CHAT_CONTEXT;
}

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
