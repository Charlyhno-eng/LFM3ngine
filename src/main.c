#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <errno.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char default_model[] = "Ternary-Bonsai-2-2B-PQ2_0.gguf";
enum { DEFAULT_MAX_TOKENS = 192 };

static const char *find_model(void)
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
    return "model/Ternary-Bonsai-2-2B-PQ2_0.gguf";
}

static void usage(FILE *stream, const char *program)
{
    fprintf(stream,
            "Usage : %s [options]\n"
            "  -m, --model FICHIER    Chemin vers le GGUF\n"
            "  -t, --threads N       Threads CPU (jusqu’à %d par défaut)\n"
            "  -c, --context N       Budget de contexte (défaut 1024 tokens)\n"
            "  -n, --max-tokens N    Taille maximale d’une réponse (défaut %d)\n"
            "  -s, --seed N          Graine pour reproduire un essai\n"
            "  -g, --greedy          Choisit le token le plus probable, pour les comparatifs\n"
            "  -l, --low-memory      Réduit les buffers de calcul et évite le repacking\n"
            "  -p, --prompt TEXTE    Pose une question dans le terminal\n"
            "  -h, --help            Affiche cette aide\n", program, MINI_DEFAULT_THREADS,
            DEFAULT_MAX_TOKENS);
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

static void print_output(const char *bytes, size_t length, MiniStats stats, void *data)
{
    (void)stats;
    (void)data;
    if (length) {
        fwrite(bytes, 1, length, stdout);
        fflush(stdout);
    }
}

int main(int argc, char **argv)
{
    MiniOptions options = { .threads = MINI_DEFAULT_THREADS, .context = 1024,
                            .max_tokens = DEFAULT_MAX_TOKENS,
                            .seed = UINT32_MAX };
    const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 0 && cpus < options.threads) {
        options.threads = (int)cpus;
    }
    const char *question = NULL;
    const struct option flags[] = {
        { "model", required_argument, NULL, 'm' },
        { "threads", required_argument, NULL, 't' },
        { "context", required_argument, NULL, 'c' },
        { "max-tokens", required_argument, NULL, 'n' },
        { "seed", required_argument, NULL, 's' },
        { "greedy", no_argument, NULL, 'g' },
        { "low-memory", no_argument, NULL, 'l' },
        { "prompt", required_argument, NULL, 'p' },
        { "help", no_argument, NULL, 'h' },
        { NULL, 0, NULL, 0 },
    };
    int flag;
    while ((flag = getopt_long(argc, argv, "m:t:c:n:s:glp:h", flags, NULL)) != -1) {
        unsigned long n;
        switch (flag) {
        case 'm': options.model_path = optarg; break;
        case 't':
            if (!parse_number(optarg, 1, 128, &n)) goto invalid;
            options.threads = (int)n;
            break;
        case 'c':
            if (!parse_number(optarg, 128, 32768, &n)) goto invalid;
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
        case 'l': options.low_memory = true; break;
        case 'p': question = optarg; break;
        case 'h': usage(stdout, argv[0]); return 0;
        default: goto invalid;
        }
    }
    if (optind < argc || (options.model_path && !*options.model_path)) {
        goto invalid;
    }
    if (!options.model_path) {
        options.model_path = find_model();
    }
    if (!question) {
#ifdef MINI_GUI
        return mini_gui(&options);
#else
        fputs("Cette compilation utilise le terminal. Indiquez une question avec --prompt.\n", stderr);
        goto invalid;
#endif
    }

    atomic_bool cancel = false;
    const char *error;
    MiniEngine *engine = mini_open(&options, &cancel, &error);
    if (!engine) {
        fprintf(stderr, "%s (%s)\n", error, options.model_path);
        return 1;
    }
    const MiniResult result = mini_generate(engine, question, &cancel, print_output, NULL);
    mini_close(engine);
    if (result.stats.tokens) {
        fputc('\n', stdout);
        fprintf(stderr, "%d tokens | %.2f tok/s | premier token %.2f s\n",
                result.stats.tokens, result.stats.tokens_per_second, result.stats.first_seconds);
    }
    if (result.error) {
        fprintf(stderr, "%s\n", result.error);
        return 1;
    }
    return 0;

invalid:
    usage(stderr, argv[0]);
    return 2;
}
