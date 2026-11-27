#define _POSIX_C_SOURCE 200809L
#include "engine.h"
#include "options.h"
#include "terminal_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    if (argc != 1) {
        fprintf(stderr, "Usage: %s\n", argv[0]);
        return 2;
    }
    MiniOptions options = {
        .context = mini_default_context(),
        .max_tokens = DEFAULT_MAX_TOKENS,
        .seed = UINT32_MAX,
    };
    char *path = NULL;
    size_t path_capacity = 0;
    const bool interactive = isatty(STDIN_FILENO);
    options.model_path = mini_default_model();
    if (!options.model_path || !*options.model_path) {
        if (interactive) {
            fputs("GGUF model path: ", stderr);
        }
        ssize_t length = getline(&path, &path_capacity, stdin);
        while (length > 0 && (path[length - 1] == '\r' || path[length - 1] == '\n')) {
            path[--length] = '\0';
        }
        if (length <= 0) {
            fputs("Enter a GGUF model path or set MINI_MODEL.\n", stderr);
            free(path);
            return 1;
        }
        options.model_path = path;
    }

    atomic_bool cancel = false;
    const char *error;
    MiniEngine *engine = mini_open(&options, &cancel, &error);
    if (!engine) {
        fprintf(stderr, "%s (%s)\n", error, options.model_path);
        free(path);
        return 1;
    }
    free(path);

    char *question = NULL;
    size_t capacity = 0;
    if (interactive) {
        fputs("> ", stderr);
    }
    while (getline(&question, &capacity, stdin) >= 0) {
        const MiniResult result = mini_generate(engine, question, &cancel, mini_print_output, NULL);
        mini_report_stats(result.stats);
        if (result.error) {
            fprintf(stderr, "%s\n", result.error);
        }
        if (interactive) {
            fputs("> ", stderr);
        }
    }
    const int status = ferror(stdin) ? 1 : 0;
    free(question);
    mini_close(engine);
    return status;
}
