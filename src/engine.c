#define _GNU_SOURCE
#include "engine.h"

#ifndef MINI_IK
#include <ggml-cpu.h>
#else
#include "ik/ik_ternary.h"
#endif
#include <llama.h>
#include <ctype.h>
#include <math.h>
#ifdef MINI_IK
#include <sched.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/random.h>
#include <time.h>
#ifndef MINI_IK
#include <unistd.h>
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define MINI_AVX2_LOGITS
#endif

enum { VERIFY_WIDTH = 5, MATCH_LENGTH = 5, BATCH_SIZE = 64, FRAME_SIZE = 32, SYSTEM_SIZE = 64,
       TOP_K = 20, PENALTY_WINDOW = 64 };

#ifdef MINI_IK
enum { MAX_AUTO_THREADS = 4 };
#else
enum { MAX_AUTO_THREADS = 2 };
#endif

static const char system_message[] =
    "<|im_start|>system\n"
    "Reply in the language of the latest user message "
    "unless another language is requested. Give complete, accurate answers. "
    "Develop the explanation when the question calls for it. Follow the requested length. "
    "Read typos in context. Acknowledge receipt briefly when asked.<|im_end|>\n";

#ifdef MINI_IK
#define tokenize llama_vocab_tokenize
#define token_to_piece llama_token_to_piece_vocab
#define model_vocab llama_get_model_vocab
#define model_free llama_free_model
#else
#define tokenize llama_tokenize
#define token_to_piece llama_token_to_piece
#define model_vocab llama_model_get_vocab
#define model_free llama_model_free
#endif

struct MiniEngine {
    struct llama_model *model;
    struct llama_context *context;
    const struct llama_vocab *vocab;
#ifndef MINI_IK
    struct ggml_threadpool *pool;
#endif
    llama_token *prompt;
#ifdef MINI_IK
    llama_token *history;
#endif
    llama_token system[SYSTEM_SIZE];
    llama_token start[FRAME_SIZE];
    llama_token turn[FRAME_SIZE];
    llama_token french_turn[FRAME_SIZE];
    llama_token receipt_turn[FRAME_SIZE];
    llama_token end[FRAME_SIZE];
    llama_token hidden_tokens[3];
    int system_count;
    int start_count;
    int turn_count;
    int french_turn_count;
    int receipt_turn_count;
    int end_count;
    int capacity;
    int position;
    int max_tokens;
    uint32_t seed;
    int vocab_size;
    uint8_t *recent_counts;
    bool greedy;
    llama_token pending;
};

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1000000000.0;
}

static void log_error(enum ggml_log_level level, const char *text, void *data)
{
    (void)data;
    if (level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
    }
}

static bool continue_loading(float progress, void *data)
{
    (void)progress;
    return !atomic_load_explicit((atomic_bool *)data, memory_order_relaxed);
}

#ifdef MINI_IK
static int cpu_order(int32_t order[CPU_SETSIZE], int *physical)
{
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
        return 0;
    }

    cpu_set_t cores;
    CPU_ZERO(&cores);
    const int count = CPU_COUNT(&allowed);
    int primary = 0;
    int siblings = count;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (!CPU_ISSET(cpu, &allowed)) {
            continue;
        }
        // The first CPU in a sibling list identifies the physical core,
        // even when that CPU is outside the process's allowed set.
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        int core = cpu;
        FILE *topology = fopen(path, "r");
        if (topology) {
            int sibling;
            if (fscanf(topology, "%d", &sibling) == 1 && sibling >= 0 && sibling < CPU_SETSIZE) {
                core = sibling;
            }
            fclose(topology);
        }
        if (CPU_ISSET(core, &cores)) {
            order[--siblings] = cpu;
        } else {
            CPU_SET(core, &cores);
            order[primary++] = cpu;
        }
    }
    *physical = primary;
    return count;
}
#endif

MiniEngine *mini_open(const MiniOptions *options, atomic_bool *cancel, const char **error)
{
    MiniEngine *engine = calloc(1, sizeof(*engine));
    if (!engine) {
        *error = "Insufficient memory to start.";
        return NULL;
    }

    llama_log_set(log_error, NULL);
    llama_backend_init();
    struct llama_model_params model = llama_model_default_params();
    model.n_gpu_layers = 0;
#ifdef MINI_IK
    model.repack_tensors = true;
    model.flash_attn = true;
#else
    model.load_mode = LLAMA_LOAD_MODE_MMAP;
    // Keep the mapped weights instead of allocating a repacked copy.
    model.use_extra_bufts = false;
#endif
    model.progress_callback = continue_loading;
    model.progress_callback_user_data = cancel;
    engine->model = llama_model_load_from_file(options->model_path, model);
    *error = "Could not load the GGUF file.";
    if (!engine->model) {
        goto failed;
    }

    char arch[32] = {0};
    llama_model_meta_val_str(engine->model, "general.architecture", arch, sizeof(arch));
    const char *chat = llama_model_chat_template(engine->model, NULL);
    *error = "A Bonsai 2 / Qwen 3.5 model with a ChatML template is required.";
    if (strcmp(arch, "qwen35") || !chat || !strstr(chat, "enable_thinking") ||
        !strstr(chat, "<|im_start|>")) {
        goto failed;
    }

#ifdef MINI_IK
    mini_ternary_enable_shortlist(engine->model);
#endif

    engine->vocab = model_vocab(engine->model);
    // Text-only ChatML from the Bonsai 2 GGUF, with enable_thinking=false.
    const char start[] = "<|im_start|>user\n";
    const char turn[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    // Keep these model hints in French to preserve French response behavior.
    const char french_turn[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                               "Le message est écrit en français.\n"
                               "</think>\n\n";
    const char receipt_turn[] = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                                "Je confirme en français que j’ai bien reçu le message.\n"
                                "</think>\n\n";
    const char end[] = "<|im_end|>\n";
    engine->system_count = tokenize(engine->vocab, system_message, sizeof(system_message) - 1,
                                    engine->system, SYSTEM_SIZE, false, true);
    engine->start_count = tokenize(engine->vocab, start, sizeof(start) - 1,
                                   engine->start, FRAME_SIZE, false, true);
    engine->turn_count = tokenize(engine->vocab, turn, sizeof(turn) - 1,
                                  engine->turn, FRAME_SIZE, false, true);
    engine->french_turn_count = tokenize(engine->vocab, french_turn, sizeof(french_turn) - 1,
                                         engine->french_turn, FRAME_SIZE, false, true);
    engine->receipt_turn_count = tokenize(engine->vocab, receipt_turn, sizeof(receipt_turn) - 1,
                                          engine->receipt_turn, FRAME_SIZE, false, true);
    engine->end_count = tokenize(engine->vocab, end, sizeof(end) - 1,
                                 engine->end, FRAME_SIZE, false, true);
    if (engine->system_count <= 0 || engine->start_count <= 0 ||
        engine->turn_count <= 0 || engine->french_turn_count <= 0 ||
        engine->receipt_turn_count <= 0 || engine->end_count <= 0) {
        goto failed;
    }
    // The assistant prefix already closes the reasoning block.
    const char *const hidden_markers[] = { "<think>", "</think>", "<|im_start|>" };
    for (size_t i = 0; i < sizeof(hidden_markers) / sizeof(*hidden_markers); ++i) {
        const int count = tokenize(engine->vocab, hidden_markers[i], (int)strlen(hidden_markers[i]),
                                   &engine->hidden_tokens[i], 1, false, true);
        if (count != 1) {
            engine->hidden_tokens[i] = LLAMA_TOKEN_NULL;
        }
    }

    struct llama_context_params context = llama_context_default_params();
    context.n_ctx = (uint32_t)options->context;
    context.n_batch = BATCH_SIZE;
    context.n_ubatch = context.n_batch;
    context.n_seq_max = 1;
    int threads = options->threads;
#ifdef MINI_IK
    context.flash_attn = true;
    context.worst_case_tokens = VERIFY_WIDTH;
    int32_t cpus[CPU_SETSIZE];
    int physical = 0;
    const int count = cpu_order(cpus, &physical);
    if (!threads) {
        threads = MINI_REFERENCE_WORKERS;
        if (physical >= MAX_AUTO_THREADS && mini_ternary_supported()) {
            threads = MAX_AUTO_THREADS;
        }
        if (physical > 0 && physical < threads) {
            threads = physical;
        }
    }
    if (count > 0) {
        if (threads > count) {
            threads = count;
        }
        context.cpu_affinity = cpus;
        context.n_cpu_affinity = threads;
    }
#else
    if (!threads) {
        const long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        threads = cpus > 0 && cpus < MAX_AUTO_THREADS ? (int)cpus : MAX_AUTO_THREADS;
    }
    context.n_outputs_max = 1;
    context.no_perf = true;
#endif
    context.n_threads = threads;
    context.n_threads_batch = threads;
    engine->context = llama_init_from_model(engine->model, context);
    *error = "Could not allocate the model context.";
    if (!engine->context) {
        goto failed;
    }

#ifndef MINI_IK
    struct ggml_threadpool_params pool = ggml_threadpool_params_default(threads);
    pool.poll = 0; // Put workers to sleep between graph executions.
    engine->pool = ggml_threadpool_new(&pool);
    if (!engine->pool) {
        goto failed;
    }
    llama_attach_threadpool(engine->context, engine->pool, NULL);
    const uint32_t allocated_context = llama_n_ctx_seq(engine->context);
#else
    const uint32_t allocated_context = llama_n_ctx(engine->context);
#endif

    // The backend can round its allocation up. Keep the requested user budget.
    engine->capacity = options->context;
    if (allocated_context < (uint32_t)engine->capacity) {
        engine->capacity = (int)allocated_context;
    }
    engine->prompt = malloc(sizeof(*engine->prompt) * (size_t)engine->capacity);
    if (!engine->prompt) {
        goto failed;
    }
#ifdef MINI_IK
    engine->history = malloc(sizeof(*engine->history) * (size_t)engine->capacity);
    if (!engine->history) goto failed;
#endif
    engine->vocab_size = llama_vocab_n_tokens(engine->vocab);
    engine->greedy = options->greedy;
    if (!engine->greedy) {
        engine->recent_counts = calloc((size_t)engine->vocab_size, sizeof(*engine->recent_counts));
        if (!engine->recent_counts) {
            goto failed;
        }
    }
    engine->max_tokens = options->max_tokens;
    engine->seed = options->seed;
    engine->pending = LLAMA_TOKEN_NULL;
    return engine;

failed:
    mini_close(engine);
    return NULL;
}

void mini_close(MiniEngine *engine)
{
    if (!engine) {
        return;
    }
    free(engine->recent_counts);
#ifdef MINI_IK
    free(engine->history);
#endif
    free(engine->prompt);
    llama_free(engine->context);
#ifndef MINI_IK
    if (engine->pool) {
        ggml_threadpool_free(engine->pool);
    }
#endif
    model_free(engine->model);
    llama_backend_free();
    free(engine);
}

void mini_reset(MiniEngine *engine)
{
#ifdef MINI_IK
    llama_kv_cache_clear(engine->context);
#else
    llama_memory_clear(llama_get_memory(engine->context), false);
#endif
    engine->position = 0;
    engine->pending = LLAMA_TOKEN_NULL;
}

enum LogitRows { NO_LOGITS, LAST_LOGITS, ALL_LOGITS };

static bool decode(MiniEngine *engine, llama_token *tokens, int count, enum LogitRows output)
{
#ifdef MINI_IK
    // IK consumes the four Qwen 3.5 M-RoPE sections directly. Prism expands
    // scalar text positions in its batch allocator.
    llama_pos positions[4 * BATCH_SIZE];
#else
    llama_pos positions[BATCH_SIZE];
#endif
    int32_t seq_counts[BATCH_SIZE];
    llama_seq_id sequence = 0;
    llama_seq_id *sequences[BATCH_SIZE];
    int8_t logits[BATCH_SIZE] = {0};
    struct llama_batch batch = {
        .n_tokens = count, .token = tokens, .pos = positions,
        .n_seq_id = seq_counts, .seq_id = sequences, .logits = logits,
    };
    for (int i = 0; i < count; ++i) {
        positions[i] = engine->position + i;
#ifdef MINI_IK
        positions[count + i] = positions[i];
        positions[2 * count + i] = positions[i];
        positions[3 * count + i] = 0;
#endif
        seq_counts[i] = 1;
        sequences[i] = &sequence;
    }
    if (output == ALL_LOGITS) memset(logits, 1, (size_t)count);
    logits[count - 1] = output != NO_LOGITS;
    if (llama_decode(engine->context, batch) != 0) {
        return false;
    }
#ifdef MINI_IK
    memcpy(engine->history + engine->position, tokens, sizeof(*tokens) * (size_t)count);
#endif
    engine->position += count;
    return true;
}

#ifdef MINI_IK
typedef struct {
    llama_token input[VERIFY_WIDTH];
    int base;
    int count;
    int consumed;
} VerifyWindow;

static bool begin_window(MiniEngine *engine, VerifyWindow *window)
{
    const int pos = engine->position;
    if (pos < MATCH_LENGTH) return true;
    // Only the committed prefix and its pending token belong to this turn.
    // A previous rejected window may have left stale IDs beyond pos.
    llama_token *history = engine->history;
    history[pos] = engine->pending;
    const int suffix = pos + 1 - MATCH_LENGTH;
    // A match is usable when all four proposed successors are already known.
    for (int i = suffix - (VERIFY_WIDTH - 1); i >= 0; --i) {
        if (history[i] != history[suffix] ||
            memcmp(history + i, history + suffix, MATCH_LENGTH * sizeof(*history)) != 0) {
            continue;
        }
        window->input[0] = engine->pending;
        memcpy(window->input + 1, history + i + MATCH_LENGTH,
               (VERIFY_WIDTH - 1) * sizeof(*history));
        // IK's backend-local shadow can copy recurrent tensors directly on CPU.
        int mode = llama_spec_ckpt_init(engine->context, LLAMA_SPEC_CKPT_GPU_FALLBACK, VERIFY_WIDTH);
        if (mode == LLAMA_SPEC_CKPT_NONE) {
            mode = llama_spec_ckpt_init(engine->context, LLAMA_SPEC_CKPT_CPU, VERIFY_WIDTH);
        }
        if ((mode != LLAMA_SPEC_CKPT_GPU_FALLBACK && mode != LLAMA_SPEC_CKPT_CPU) ||
            !llama_spec_ckpt_save(engine->context, 0)) {
            llama_spec_ckpt_discard(engine->context);
            return true;
        }
        window->base = pos;
        window->count = VERIFY_WIDTH;
        window->consumed = 0;
        return decode(engine, window->input, window->count, ALL_LOGITS);
    }
    return true;
}

// Keep precisely the inputs whose output rows have already been sampled.
static bool finish_window(MiniEngine *engine, VerifyWindow *window)
{
    if (!window->count) return true;
    const bool rewind = window->consumed < window->count;
    bool ok = true;
    if (rewind) {
        ok = llama_spec_ckpt_restore_ex(engine->context, 0, window->base, 0)
                == LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED;
        engine->position = window->base;
    }
    llama_spec_ckpt_discard(engine->context);
    window->count = 0;
    if (ok && rewind && window->consumed > 0) {
        return decode(engine, window->input, window->consumed, NO_LOGITS);
    }
    return ok;
}
#endif

static uint64_t random_seed(uint32_t seed)
{
    if (seed != UINT32_MAX) {
        return seed;
    }
    uint64_t entropy;
    if (getrandom(&entropy, sizeof(entropy), GRND_NONBLOCK) == sizeof(entropy)) {
        return entropy;
    }
    return (uint64_t)(now() * 1000000000.0);
}

static float uniform(uint64_t *state)
{
    // SplitMix64. Use the high 24 bits to return a float in [0, 1).
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return (float)((z ^ (z >> 31)) >> 40) * 0x1p-24f;
}

static llama_token next_logit(const float *logits, llama_token i, llama_token end, float cutoff)
{
    while (i < end && !(logits[i] > cutoff)) {
        ++i;
    }
    return i;
}

#ifdef MINI_AVX2_LOGITS
__attribute__((target("avx2")))
static llama_token next_logit_avx2(const float *logits, llama_token i, llama_token end, float cutoff)
{
    const __m256 minimum = _mm256_set1_ps(cutoff);
    for (; i <= end - 8; i += 8) {
        const __m256 scores = _mm256_loadu_ps(logits + i);
        const unsigned mask = (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(scores, minimum, _CMP_GT_OQ));
        if (mask) {
            return i + __builtin_ctz(mask);
        }
    }
    return next_logit(logits, i, end, cutoff);
}
#endif

static llama_token sample(MiniEngine *engine, uint64_t *rng, int row)
{
    float *logits = llama_get_logits_ith(engine->context, row);
    if (!logits) {
        return LLAMA_TOKEN_NULL;
    }
    for (size_t i = 0; i < sizeof(engine->hidden_tokens) / sizeof(*engine->hidden_tokens); ++i) {
        const llama_token token = engine->hidden_tokens[i];
        if (token >= 0 && token < engine->vocab_size) {
            logits[token] = -INFINITY;
        }
    }
    llama_token (*next)(const float *, llama_token, llama_token, float) = next_logit;
#ifdef MINI_AVX2_LOGITS
    if (__builtin_cpu_supports("avx2")) {
        next = next_logit_avx2;
    }
#endif
    if (engine->greedy) {
        llama_token best = 0;
        for (llama_token i = next(logits, 1, engine->vocab_size, logits[best]);
             i < engine->vocab_size;
             i = next(logits, i + 1, engine->vocab_size, logits[best])) {
            best = i;
        }
        return best;
    }

    // Maintain only the 20 best logits, with presence penalty over the last 64 tokens.
    llama_token_data top[TOP_K];
    int count = 0;
    float cutoff = -INFINITY;
    for (llama_token i = next(logits, 0, engine->vocab_size, cutoff);
         i < engine->vocab_size;
         i = next(logits, i + 1, engine->vocab_size, cutoff)) {
        const float logit = logits[i] - (engine->recent_counts[i] ? 1.5f : 0.0f);
        if (logit > cutoff) {
            int position = count < TOP_K ? count++ : TOP_K - 1;
            while (position > 0 && logit > top[position - 1].logit) {
                top[position] = top[position - 1];
                --position;
            }
            top[position] = (llama_token_data){ .id = i, .logit = logit };
            if (count == TOP_K) {
                cutoff = top[TOP_K - 1].logit;
            }
        }
    }
    if (count == 0) {
        return LLAMA_TOKEN_NULL;
    }
    if (count == 1) {
        return top[0].id;
    }

    float total = 0.0f;
    for (int i = 0; i < count; ++i) {
        top[i].p = expf(top[i].logit - top[0].logit);
        total += top[i].p;
    }
    const float threshold = 0.80f * total;
    int kept = 0;
    float mass = 0.0f;
    do {
        mass += top[kept++].p;
    } while (kept < count && mass < threshold);

    total = 0.0f;
    for (int i = 0; i < kept; ++i) {
        top[i].p = expf((top[i].logit - top[0].logit) / 0.70f);
        total += top[i].p;
    }
    float draw = uniform(rng) * total;
    for (int i = 0; i < kept - 1; ++i) {
        draw -= top[i].p;
        if (draw < 0.0f) {
            return top[i].id;
        }
    }
    return top[kept - 1].id;
}

static bool french_receipt_question(const char *text, size_t length)
{
    static const char *const verbs[] = {
        "reçois-tu ", "reçois tu ", "recois-tu ", "recois tu ",
        "as-tu reçu ", "as tu reçu ", "as-tu bien reçu ", "as tu bien reçu ",
        "avez-vous reçu ", "avez-vous bien reçu ",
    };
    static const char *const objects[] = { "ce message", "mon message", "le message" };
    while (length && (text[length - 1] == '?' || isspace((unsigned char)text[length - 1]))) {
        --length;
    }
    for (size_t i = 0; i < sizeof(verbs) / sizeof(*verbs); ++i) {
        const size_t verb_length = strlen(verbs[i]);
        if (length <= verb_length || strncasecmp(text, verbs[i], verb_length)) {
            continue;
        }
        for (size_t j = 0; j < sizeof(objects) / sizeof(*objects); ++j) {
            const size_t object_length = length - verb_length;
            if (object_length == strlen(objects[j]) &&
                !strncasecmp(text + verb_length, objects[j], object_length)) {
                return true;
            }
        }
    }
    return false;
}

static bool french_question(const char *text, size_t length)
{
    // Short French questions with foreign technical terms can confuse the model.
    // Require independent French cues before adding a language hint.
    static const char *const cues[] = {
        "ce", "des", "du", "le", "pour", "sur", "tu", "une",
        "avec", "bonjour", "cette", "chez", "dans", "depuis",
        "est-ce", "fais", "faut", "merci", "nous", "penses", "peux",
        "pourquoi", "puis", "quel", "quelle", "quelles", "quels",
        "quoi", "recois", "reçois", "sont", "vous", "votre",
    };
    // These common words also occur in other languages.
    const uint64_t shared = (UINT64_C(1) << 8) - 1;
    uint64_t seen = 0;
    const char *end = text + length;
    const char *word = text;
    for (const char *p = text; p <= end; ++p) {
        if (p != end && (isalpha((unsigned char)*p) || (unsigned char)*p >= 0x80 || *p == '-')) {
            continue;
        }
        const size_t size = (size_t)(p - word);
        if (size >= 2 && size <= 8) {
            for (size_t i = 0; i < sizeof(cues) / sizeof(*cues); ++i) {
                const uint64_t bit = UINT64_C(1) << i;
                if (!(seen & bit) && size == strlen(cues[i]) && !strncasecmp(word, cues[i], size)) {
                    if (seen && ((seen | bit) & ~shared)) {
                        return true;
                    }
                    seen = bit;
                    break;
                }
            }
        }
        if (p == end) {
            break;
        }
        word = p + 1;
    }
    return false;
}

MiniResult mini_generate(MiniEngine *engine, const char *question, atomic_bool *cancel,
                         MiniOutput output, void *data)
{
    MiniResult result = {0};
#ifdef MINI_IK
    VerifyWindow window = {0};
#endif
    const double started = now();
    if (atomic_load_explicit(cancel, memory_order_relaxed)) {
        result.status = MINI_STOPPED;
        return result;
    }
    size_t length = strlen(question);
    // The same space holds the system message on a fresh turn or the
    // previous assistant's closing tokens when continuing a conversation.
    const int prefix_room = 1 + engine->end_count;
    const int user_start = prefix_room + engine->system_count;
    const int start = user_start + engine->start_count;
    llama_token *prompt = engine->prompt;

    result.error = "The question is too long for this context.";
    if (length > MINI_QUESTION_BYTES) {
        return result;
    }
    while (length && isspace((unsigned char)*question)) {
        ++question;
        --length;
    }
    while (length && isspace((unsigned char)question[length - 1])) {
        --length;
    }
    if (!length) {
        result.error = "Enter a question before sending.";
        return result;
    }
    const llama_token *turn = engine->turn;
    int turn_count = engine->turn_count;
    if (french_receipt_question(question, length)) {
        turn = engine->receipt_turn;
        turn_count = engine->receipt_turn_count;
    } else if (french_question(question, length)) {
        turn = engine->french_turn;
        turn_count = engine->french_turn_count;
    }
    const int room = engine->capacity - start - turn_count;
    if (room <= 0) {
        return result;
    }
    const int question_count = tokenize(engine->vocab, question, (int)length,
                                        prompt + start, room, false, false);
    if (question_count <= 0) {
        return result;
    }
    const int prompt_end = start + question_count + turn_count;
    const int new_turn = engine->start_count + question_count + turn_count;
    const int reserve = engine->end_count;

    result.error = NULL;
    if (atomic_load_explicit(cancel, memory_order_relaxed)) {
        result.status = MINI_STOPPED;
        return result;
    }
    int offset = prefix_room;
    if (engine->position) {
        const int pending_count = engine->pending != LLAMA_TOKEN_NULL;
        const int history_prefix = pending_count + engine->end_count;
        // The tokenization budget leaves one token for a fresh reply.
        const int fresh_reply_room = room - question_count + 1;
        // Keep the conversation when there is room for a useful reply.
        int reply_budget = engine->capacity / 8;
        if (reply_budget > engine->max_tokens) {
            reply_budget = engine->max_tokens;
        }
        if (reply_budget > fresh_reply_room) {
            reply_budget = fresh_reply_room;
        }
        if (engine->position + history_prefix + new_turn + reserve + reply_budget > engine->capacity) {
            mini_reset(engine);
            result.context_reset = true;
        } else {
            offset = user_start - history_prefix;
            if (pending_count) {
                prompt[offset] = engine->pending;
            }
            memcpy(prompt + offset + pending_count, engine->end,
                   sizeof(*prompt) * (size_t)engine->end_count);
        }
    }
    if (!engine->position) {
        memcpy(prompt + offset, engine->system, sizeof(*prompt) * (size_t)engine->system_count);
    }
    memcpy(prompt + user_start, engine->start, sizeof(*prompt) * (size_t)engine->start_count);
    memcpy(prompt + start + question_count, turn, sizeof(*prompt) * (size_t)turn_count);

    // Feed only the new turn. The hybrid attention state stays in the context.
    for (int i = offset; i < prompt_end; i += BATCH_SIZE) {
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            result.status = MINI_STOPPED;
            if (i != offset) {
                mini_reset(engine);
                result.context_reset = true;
            }
            return result;
        }
        const int left = prompt_end - i;
        const bool last = left <= BATCH_SIZE;
        if (!decode(engine, prompt + i, last ? left : BATCH_SIZE, last ? LAST_LOGITS : NO_LOGITS)) {
            goto decoding_failed;
        }
    }
    engine->pending = LLAMA_TOKEN_NULL;

    uint64_t rng = engine->greedy ? 0 : random_seed(engine->seed);
    llama_token recent[PENALTY_WINDOW];
    if (!engine->greedy) {
        memset(engine->recent_counts, 0, (size_t)engine->vocab_size);
    }

    int limit = engine->capacity - engine->position - reserve;
    if (limit > engine->max_tokens) {
        limit = engine->max_tokens;
    }
    double first_token = 0.0;
    while (result.stats.tokens < limit) {
        if (atomic_load_explicit(cancel, memory_order_relaxed)) goto stopped;
        int row = -1;
#ifdef MINI_IK
        if (!window.count && engine->pending != LLAMA_TOKEN_NULL &&
            limit - result.stats.tokens >= VERIFY_WIDTH && !begin_window(engine, &window)) {
            goto decoding_failed;
        }
        if (window.count) row = window.consumed;
#endif
        if (row < 0 && engine->pending != LLAMA_TOKEN_NULL) {
            if (!decode(engine, &engine->pending, 1, LAST_LOGITS)) goto decoding_failed;
            engine->pending = LLAMA_TOKEN_NULL;
        }
        if (atomic_load_explicit(cancel, memory_order_relaxed)) goto stopped;
        const llama_token token = sample(engine, &rng, row);
        if (token == LLAMA_TOKEN_NULL) goto decoding_failed;
#ifdef MINI_IK
        if (window.count) {
            ++window.consumed;
            if (window.consumed == window.count || token != window.input[window.consumed] ||
                llama_vocab_is_eog(engine->vocab, token)) {
                if (!finish_window(engine, &window)) goto decoding_failed;
            }
        }
#endif
        engine->pending = LLAMA_TOKEN_NULL;
        if (llama_vocab_is_eog(engine->vocab, token)) {
            return result;
        }
        // The final sampled token can be decoded with the next user turn.
        engine->pending = token;
        if (!engine->greedy) {
            const int slot = result.stats.tokens % PENALTY_WINDOW;
            if (result.stats.tokens >= PENALTY_WINDOW) {
                --engine->recent_counts[recent[slot]];
            }
            recent[slot] = token;
            ++engine->recent_counts[token];
        }
        const double sampled = now();
        if (++result.stats.tokens == 1) {
            first_token = sampled;
            result.stats.first_seconds = sampled - started;
        } else if (sampled > first_token) {
            result.stats.tokens_per_second = (result.stats.tokens - 1) / (sampled - first_token);
        }

        char small[256];
        char *piece = small;
        int bytes = token_to_piece(engine->vocab, token, piece, sizeof(small), 0, false);
        if (bytes < 0) {
            piece = malloc((size_t)-bytes);
            if (!piece) {
#ifdef MINI_IK
                if (!finish_window(engine, &window)) goto decoding_failed;
#endif
                result.error = "Insufficient memory to display the response.";
                return result;
            }
            bytes = token_to_piece(engine->vocab, token, piece, -bytes, 0, false);
        }
        output(piece, bytes > 0 ? (size_t)bytes : 0, result.stats, data);
        if (piece != small) {
            free(piece);
        }
    }
    result.status = MINI_LIMIT;
    return result;

stopped:
#ifdef MINI_IK
    if (!finish_window(engine, &window)) goto decoding_failed;
#endif
    result.status = MINI_STOPPED;
    return result;

decoding_failed:
#ifdef MINI_IK
    if (window.count) llama_spec_ckpt_discard(engine->context);
#endif
    mini_reset(engine);
    result.context_reset = true;
    result.error = "The model failed while generating the response.";
    return result;
}
