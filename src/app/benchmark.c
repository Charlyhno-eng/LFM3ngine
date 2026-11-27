#define _POSIX_C_SOURCE 200809L
#include "options.h"
#include "terminal_io.h"

#include <errno.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>

static void usage(FILE *stream, const char *program)
{
    fprintf(stream,
            "Usage: %s [options]\n"
            "  -m, --model FILE      Path to the GGUF file (or set MINI_MODEL)\n"
            "  -t, --threads N       Override automatic CPU thread selection\n"
            "  -c, --context N       Context budget (default: %d tokens)\n"
            "  -n, --max-tokens N    Maximum response length (default: %d tokens)\n"
            "  -s, --seed N          Seed for reproducible runs\n"
            "  -g, --greedy          Select the most likely token for benchmarking\n"
            "  -p, --prompt TEXT     Ask a question in the terminal\n"
#ifdef MINI_SPECULATIVE_BENCH
            "      --spec-width N    Verify up to N positions (2 to 4) per batch\n"
            "      --skip-ffn MASK   Hex bitmask of FFN layers to skip in the draft\n"
#endif
            "  -h, --help            Show this help\n", program,
            DEFAULT_CONTEXT, DEFAULT_MAX_TOKENS);
}

static bool parse_number(const char *text, unsigned long minimum, unsigned long maximum,
                         unsigned long *value)
{
    if (text[0] < '0' || text[0] > '9') {
        return false;
    }
    char *end;
    errno = 0;
    const unsigned long number = strtoul(text, &end, 10);
    if (errno || *end || number < minimum || number > maximum) {
        return false;
    }
    *value = number;
    return true;
}

#ifdef MINI_SPECULATIVE_BENCH
static bool parse_mask(const char *text, uint32_t *mask)
{
    if (!(text[0] >= '0' && text[0] <= '9') &&
        !(text[0] >= 'a' && text[0] <= 'f') &&
        !(text[0] >= 'A' && text[0] <= 'F')) {
        return false;
    }
    char *end;
    errno = 0;
    const unsigned long value = strtoul(text, &end, 16);
    if (errno || *end || value > 0xffffff) {
        return false;
    }
    *mask = (uint32_t)value;
    return true;
}
#endif

int main(int argc, char **argv)
{
    MiniOptions options = {
        .context = DEFAULT_CONTEXT,
        .max_tokens = DEFAULT_MAX_TOKENS,
        .seed = UINT32_MAX,
#ifdef MINI_SPECULATIVE_BENCH
        .skip_ffn = 0x222222, // Skip FFNs in layers 1, 5, 9, 13, 17 and 21.
#endif
    };
    const char *question = NULL;
#ifdef MINI_SPECULATIVE_BENCH
    enum { SPEC_WIDTH = 256, SKIP_FFN };
    bool has_mask = false;
#endif
    const struct option flags[] = {
        { "model", required_argument, NULL, 'm' },
        { "threads", required_argument, NULL, 't' },
        { "context", required_argument, NULL, 'c' },
        { "max-tokens", required_argument, NULL, 'n' },
        { "seed", required_argument, NULL, 's' },
        { "greedy", no_argument, NULL, 'g' },
        { "prompt", required_argument, NULL, 'p' },
#ifdef MINI_SPECULATIVE_BENCH
        { "spec-width", required_argument, NULL, SPEC_WIDTH },
        { "skip-ffn", required_argument, NULL, SKIP_FFN },
#endif
        { "help", no_argument, NULL, 'h' },
        { NULL, 0, NULL, 0 },
    };
    int flag;
    while ((flag = getopt_long(argc, argv, "m:t:c:n:s:gp:h", flags, NULL)) != -1) {
        unsigned long n;
        switch (flag) {
        case 'm': options.model_path = optarg; break;
        case 't':
            if (!parse_number(optarg, 1, 128, &n)) goto invalid;
            options.threads = (int)n;
            break;
        case 'c':
                if (!parse_number(optarg, MIN_CONTEXT, MAX_CONTEXT, &n)) goto invalid;
            options.context = (int)n;
            break;
        case 'n':
            if (!parse_number(optarg, 1, 32768, &n)) goto invalid;
            options.max_tokens = (int)n;
            break;
        case 's':
            if (!parse_number(optarg, 0, UINT32_MAX - 1, &n)) goto invalid;
            options.seed = (uint32_t)n;
            break;
        case 'g': options.greedy = true; break;
        case 'p': question = optarg; break;
#ifdef MINI_SPECULATIVE_BENCH
        case SPEC_WIDTH:
            if (!parse_number(optarg, 2, 4, &n)) goto invalid;
            options.speculative_width = (int)n;
            break;
        case SKIP_FFN:
            if (!parse_mask(optarg, &options.skip_ffn)) goto invalid;
            has_mask = true;
            break;
#endif
        case 'h': usage(stdout, argv[0]); return 0;
        default: goto invalid;
        }
    }
    if (optind < argc) {
        goto invalid;
    }
#ifdef MINI_SPECULATIVE_BENCH
    if (has_mask && !options.speculative_width) {
        goto invalid;
    }
#endif
    if (!question) {
        fputs("Pass a benchmark question with --prompt.\n", stderr);
        goto invalid;
    }
    if (!options.model_path) {
        options.model_path = getenv("MINI_MODEL");
    }
    if (!options.model_path || !*options.model_path) {
        fputs("Pass a GGUF model with --model or set MINI_MODEL.\n", stderr);
        goto invalid;
    }

    atomic_bool cancel = false;
    const char *error;
    MiniEngine *engine = mini_open(&options, &cancel, &error);
    if (!engine) {
        fprintf(stderr, "%s (%s)\n", error, options.model_path);
        return 1;
    }
    const MiniResult result = mini_generate(engine, question, &cancel, mini_print_output, NULL);
    mini_close(engine);
    mini_report_stats(result.stats);
#ifdef MINI_SPECULATIVE_BENCH
    if (options.speculative_width) {
        fprintf(stderr,
                "Speculation: %d/%d drafts accepted across %d batches"
                " | draft %.3f s | verify %.3f s\n",
                result.stats.drafts_accepted, result.stats.drafts_proposed,
                result.stats.verification_batches, result.stats.draft_seconds,
                result.stats.verification_seconds);
    }
#endif
    if (result.error) {
        fprintf(stderr, "%s\n", result.error);
        return 1;
    }
    return 0;

invalid:
    usage(stderr, argv[0]);
    return 2;
}
