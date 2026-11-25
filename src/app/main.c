#define _POSIX_C_SOURCE 200809L
#include "engine.h"
#include "options.h"

#include <stdio.h>
#ifdef MINI_GUI
#include "gui.h"
#else
#include "terminal_io.h"

#include <stdlib.h>
#include <unistd.h>
#endif

int main(int argc, char **argv)
{
    if (argc != 1) {
        fprintf(stderr, "Usage: %s\n", argv[0]);
        return 2;
    }
    const MiniOptions options = {
        .model_path = mini_find_model(),
        .context = DEFAULT_CONTEXT,
        .max_tokens = DEFAULT_MAX_TOKENS,
        .seed = UINT32_MAX,
    };
#ifdef MINI_GUI
    return mini_gui(&options);
#else
    atomic_bool cancel = false;
    const char *error;
    MiniEngine *engine = mini_open(&options, &cancel, &error);
    if (!engine) {
        fprintf(stderr, "%s (%s)\n", error, options.model_path);
        return 1;
    }

    char *question = NULL;
    size_t capacity = 0;
    const bool interactive = isatty(STDIN_FILENO);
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
#endif
}
