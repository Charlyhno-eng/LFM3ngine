#include "terminal_io.h"

#include <stdio.h>

void mini_print_output(const char *bytes, size_t length, MiniStats stats, void *data)
{
    (void)stats;
    (void)data;
    if (length) {
        fwrite(bytes, 1, length, stdout);
        fflush(stdout);
    }
}

void mini_report_stats(MiniStats stats)
{
    if (stats.tokens) {
        fputc('\n', stdout);
        fflush(stdout);
        fprintf(stderr, "%d tokens | %.2f tok/s | first token %.2f s\n",
                stats.tokens, stats.tokens_per_second, stats.first_seconds);
    }
}
