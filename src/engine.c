#ifdef __linux__
#define _GNU_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include "engine.h"
#include "backend/lfm_chat_sampler.h"

#include <ggml-cpu.h>
#include <llama.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifdef __linux__
#include <limits.h>
#include <sched.h>
#endif

enum {
    BATCH_SIZE = 64, FRAME_SIZE = 32, SYSTEM_SIZE = 96, MAX_AUTO_THREADS = 4,
    THINK_LIMIT = 256,
    CHAT_SEQUENCE = 0, GENERATION_SEQUENCE = 1,
};

#ifdef MINI_SPECULATIVE_BENCH
enum { DRAFT_SEQUENCE = 2, MAX_VERIFICATION_WIDTH = 4, LFM3_LAYERS = 24 };

void mini_lfm3_set_draft_mask(struct llama_context *context, uint32_t mask);

struct Verification {
    llama_token tokens[MAX_VERIFICATION_WIDTH];
    int count;
    int index;
    bool rollback_pending;
};
#endif

static const char system_message[] =
    "<|im_start|>system\n"
    "Respond in the language of the latest user message, even if it contains foreign terms. "
    "French questions get French answers, Spanish questions get Spanish answers, and so on. "
    "Follow explicit requests for a different language. "
    "Give complete, accurate answers. "
    "Develop the explanation when the question calls for it. Follow the requested length. "
    "Read typos in context. Acknowledge receipt briefly when asked.<|im_end|>\n";

struct MiniEngine {
    struct llama_model *model;
    struct llama_context *context;
    const struct llama_vocab *vocab;
    struct llama_sampler *sampler;
    struct ggml_threadpool *pool;
    llama_token *prompt;
    llama_token *answer;
    llama_token system[SYSTEM_SIZE];
    llama_token start[FRAME_SIZE];
    llama_token turn[FRAME_SIZE];
    llama_token end[FRAME_SIZE];
    llama_token recent[PENALTY_WINDOW];
    llama_token think_start;
    llama_token think_end;
    int system_count;
    int start_count;
    int turn_count;
    int end_count;
    int answer_prefix;
    int pending_answer_count;
    int capacity;
    int position;
    int max_tokens;
#ifdef MINI_SPECULATIVE_BENCH
    int speculative_width;
    uint32_t skip_ffn;
    int pending_replay_count;
#endif
};

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1000000000.0;
}

#ifdef __linux__
static int quota_threads(int limit)
{
    if (limit == 1) {
        return limit;
    }
    FILE *groups = fopen("/proc/thread-self/cgroup", "r");
    if (!groups) {
        return limit;
    }
    char line[PATH_MAX];
    char *group = NULL;
    while (fgets(line, sizeof(line), groups)) {
        if (strncmp(line, "0::/", 4) == 0) {
            char *end = strchr(line, '\n');
            if (end) {
                *end = '\0';
                group = line + 3;
            }
            break;
        }
    }
    fclose(groups);
    if (!group || (strncmp(group, "/..", 3) == 0 && (group[3] == '/' || group[3] == '\0'))) {
        return limit;
    }
    if (group[1] == '\0') {
        group[0] = '\0';
    }

    // An ancestor's bandwidth limit applies even when the leaf has no cpu.max.
    for (;;) {
        char path[PATH_MAX];
        const int length = snprintf(path, sizeof(path), "/sys/fs/cgroup%s/cpu.max", group);
        if (length > 0 && (size_t)length < sizeof(path)) {
            FILE *cpu = fopen(path, "r");
            if (cpu) {
                unsigned long long quota, period;
                if (fscanf(cpu, "%llu %llu", &quota, &period) == 2 && period) {
                    // Prefer whole cores to workers that spend part of each period throttled.
                    const unsigned long long cores = quota / period;
                    if (cores < (unsigned)limit) {
                        limit = cores ? (int)cores : 1;
                    }
                }
                fclose(cpu);
            }
        }
        char *parent = strrchr(group, '/');
        if (!parent || limit == 1) {
            return limit;
        }
        *parent = '\0';
    }
}
#endif

static int auto_threads(void)
{
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
#ifdef __linux__
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        cpus = CPU_COUNT(&allowed);
    }
#endif
    if (cpus <= 0) {
        return 1;
    }
    const int limit = cpus < MAX_AUTO_THREADS ? (int)cpus : MAX_AUTO_THREADS;
#ifdef __linux__
    return quota_threads(limit);
#else
    return limit;
#endif
}

static void log_error(enum ggml_log_level level, const char *text, void *data)
{
    if (data && level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, data);
    }
}

static bool continue_loading(float progress, void *data)
{
    (void)progress;
    return !atomic_load_explicit((atomic_bool *)data, memory_order_relaxed);
}

#ifdef MINI_CPU_Q8_ATTENTION
bool mini_cpu_supports_q8_attention(void);

static bool supports_q8_cache(const struct llama_model *model)
{
    char key_length[8], value_length[8], file_type[8];
    if (llama_model_n_layer(model) != 24 || llama_model_n_embd(model) != 2048 ||
        llama_model_meta_val_str(model, "lfm3.attention.key_length", key_length, sizeof(key_length)) < 0 ||
        llama_model_meta_val_str(model, "lfm3.attention.value_length", value_length, sizeof(value_length)) < 0 ||
        llama_model_meta_val_str(model, "general.file_type", file_type, sizeof(file_type)) < 0) {
        return false;
    }
    return strcmp(key_length, "128") == 0 && strcmp(value_length, "128") == 0 &&
           strtol(file_type, NULL, 10) == LLAMA_FTYPE_MOSTLY_Q4_K_M;
}
#endif

static bool init_chatml(MiniEngine *engine, bool lfm3)
{
    const char *chat = llama_model_chat_template(engine->model, NULL);
    if (!chat || !strstr(chat, "bos_token") || !strstr(chat, "<|im_start|>") ||
        (lfm3 && !strstr(chat, "<think></think>"))) {
        return false;
    }

    const char start[] = "<|im_start|>user\n";
    const char turn[] = "<|im_end|>\n<|im_start|>assistant\n";
    const char end[] = "<|im_end|>\n";
    const struct llama_vocab *vocab = engine->vocab;
    // The template emits BOS explicitly, independent of tokenizer settings.
    engine->system[0] = llama_vocab_bos(vocab);
    engine->system_count = llama_tokenize(vocab, system_message, sizeof(system_message) - 1,
                                          engine->system + 1, SYSTEM_SIZE - 1, false, true);
    engine->start_count = llama_tokenize(vocab, start, sizeof(start) - 1,
                                         engine->start, FRAME_SIZE, false, true);
    engine->turn_count = llama_tokenize(vocab, turn, sizeof(turn) - 1,
                                        engine->turn, FRAME_SIZE, false, true);
    engine->end_count = llama_tokenize(vocab, end, sizeof(end) - 1,
                                       engine->end, FRAME_SIZE, false, true);
    if (engine->system[0] == LLAMA_TOKEN_NULL || engine->system_count <= 0 ||
        engine->start_count <= 0 || engine->turn_count <= 0 || engine->end_count <= 0 ||
        !llama_vocab_is_eog(vocab, engine->end[0])) {
        return false;
    }
    if (llama_tokenize(vocab, "<think>", 7, &engine->think_start, 1, false, true) != 1 ||
        llama_tokenize(vocab, "</think>", 8, &engine->think_end, 1, false, true) != 1) {
        engine->think_start = engine->think_end = LLAMA_TOKEN_NULL;
        if (lfm3) {
            return false;
        }
    }
    engine->answer_prefix = lfm3 ? 2 : 0;
    ++engine->system_count;
    return true;
}

MiniEngine *mini_open(const MiniOptions *options, atomic_bool *cancel, const char **error)
{
    MiniEngine *engine = calloc(1, sizeof(*engine));
    if (!engine) {
        *error = "Insufficient memory to start.";
        return NULL;
    }

    llama_log_set(log_error, options->quiet_backend ? NULL : stderr);
    llama_backend_init();
    struct llama_model_params model = llama_model_default_params();
    model.n_gpu_layers = 0;
    model.load_mode = LLAMA_LOAD_MODE_MMAP;
    model.use_extra_bufts = false;
    model.progress_callback = continue_loading;
    model.progress_callback_user_data = cancel;
    engine->model = llama_model_load_from_file(options->model_path, model);
    *error = "Could not load the GGUF file.";
    if (!engine->model) {
        goto failed;
    }

    char arch[32] = {0};
    llama_model_meta_val_str(engine->model, "general.architecture", arch, sizeof(arch));
    engine->vocab = llama_model_get_vocab(engine->model);
    const bool lfm3 = strcmp(arch, "lfm3") == 0;
    *error = "A Liquid AI LFM text GGUF with a compatible chat template is required.";
    if ((!lfm3 && strcmp(arch, "lfm2") && strcmp(arch, "lfm2moe")) ||
        !init_chatml(engine, lfm3)) {
        goto failed;
    }

    const int threads = options->threads ? options->threads : auto_threads();
    struct llama_context_params context = llama_context_default_params();
    context.n_ctx = (uint32_t)options->context;
    context.n_batch = BATCH_SIZE;
    context.n_ubatch = BATCH_SIZE;
    // Share the prompt between the chat and its temporary generation sequence.
    context.n_seq_max = 2;
    context.kv_unified = true;
    context.n_outputs_max_per_seq = 1;
    context.n_outputs_max = context.n_seq_max;
    context.no_perf = true;
    context.n_threads = threads;
    context.n_threads_batch = threads;
#ifdef MINI_SPECULATIVE_BENCH
    engine->speculative_width = options->speculative_width;
    engine->skip_ffn = options->skip_ffn;
    if (engine->speculative_width) {
        if (!lfm3 || llama_model_n_layer(engine->model) != LFM3_LAYERS ||
            engine->speculative_width < 2 || engine->speculative_width > MAX_VERIFICATION_WIDTH ||
            engine->skip_ffn >= (1u << LFM3_LAYERS)) {
            *error = "Speculative benchmarking requires LFM3 with 24 layers and a width of 2 to 4.";
            goto failed;
        }
        context.n_seq_max = DRAFT_SEQUENCE + 1;
        context.n_outputs_max_per_seq = (uint32_t)engine->speculative_width;
        context.n_outputs_max = context.n_outputs_max_per_seq > context.n_seq_max ?
            context.n_outputs_max_per_seq : context.n_seq_max;
        context.n_rs_seq = (uint32_t)engine->speculative_width - 1;
    }
#endif
#ifdef MINI_CPU_Q8_ATTENTION
    // Select the format once per conversation context. The default 4K budget
    // keeps F16, including short conversations.
    if (lfm3 && options->context >= 8192 && threads == 4 &&
        mini_cpu_supports_q8_attention() && supports_q8_cache(engine->model)
#ifdef MINI_SPECULATIVE_BENCH
        && !engine->speculative_width
#endif
    ) {
        struct llama_context_params quantized = context;
        quantized.type_k = quantized.type_v = GGML_TYPE_Q8_0;
        engine->context = llama_init_from_model(engine->model, quantized);
    }
#endif
    if (!engine->context) {
        engine->context = llama_init_from_model(engine->model, context);
    }
    *error = "Could not allocate the model context.";
    if (!engine->context) {
        goto failed;
    }
#ifdef MINI_SPECULATIVE_BENCH
    if (engine->speculative_width &&
        llama_n_rs_seq(engine->context) < (uint32_t)engine->speculative_width - 1) {
        *error = "The model context does not support the requested rollback window.";
        goto failed;
    }
#endif
    struct ggml_threadpool_params pool = ggml_threadpool_params_default(threads);
    pool.poll = 0;
    engine->pool = ggml_threadpool_new(&pool);
    if (!engine->pool) {
        goto failed;
    }
    llama_attach_threadpool(engine->context, engine->pool, NULL);

    // The backend can round its allocation up. Keep the requested user budget.
    engine->capacity = options->context;
    const uint32_t allocated = llama_n_ctx_seq(engine->context);
    if (allocated < (uint32_t)engine->capacity) {
        engine->capacity = (int)allocated;
    }
    engine->max_tokens = options->max_tokens < engine->capacity ? options->max_tokens : engine->capacity;
    engine->prompt = malloc(sizeof(*engine->prompt) * (size_t)engine->capacity);
    engine->answer = malloc(sizeof(*engine->answer) * (size_t)(engine->max_tokens + 1));
    if (!engine->prompt || !engine->answer) {
        goto failed;
    }
    engine->sampler = mini_chat_sampler_init(engine->vocab, options->seed, options->greedy);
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
    free(engine->answer);
    free(engine->prompt);
    llama_sampler_free(engine->sampler);
    llama_free(engine->context);
    if (engine->pool) {
        ggml_threadpool_free(engine->pool);
    }
    llama_model_free(engine->model);
    llama_backend_free();
    free(engine);
#ifdef __GLIBC__
    // Return unused heap pages before this process opens another model.
    malloc_trim(0);
#endif
}

void mini_reset(MiniEngine *engine)
{
    llama_synchronize(engine->context);
    llama_memory_clear(llama_get_memory(engine->context), true);
    engine->position = 0;
    engine->pending_answer_count = 0;
#ifdef MINI_SPECULATIVE_BENCH
    engine->pending_replay_count = 0;
#endif
}

static bool decode(MiniEngine *engine, llama_token *tokens, int count,
                   llama_seq_id sequence, int position, int output_count)
{
    llama_pos positions[BATCH_SIZE];
    int32_t seq_counts[BATCH_SIZE];
    llama_seq_id *sequences[BATCH_SIZE];
    int8_t logits[BATCH_SIZE] = {0};
    struct llama_batch batch = {
        .n_tokens = count, .token = tokens, .pos = positions,
        .n_seq_id = seq_counts, .seq_id = sequences, .logits = logits,
    };
    for (int i = 0; i < count; ++i) {
        positions[i] = position + i;
        seq_counts[i] = 1;
        sequences[i] = &sequence;
    }
    memset(logits + count - output_count, 1, (size_t)output_count);
    return llama_decode(engine->context, batch) == 0;
}

#ifdef MINI_SPECULATIVE_BENCH
static int propose(MiniEngine *engine, llama_memory_t memory, llama_token *tokens, int width,
                   int position, atomic_bool *cancel, MiniStats *stats)
{
    const double started = now();
    // The draft starts from the verified attention and convolution state.
    llama_memory_seq_cp(memory, GENERATION_SEQUENCE, DRAFT_SEQUENCE, -1, -1);
    mini_lfm3_set_draft_mask(engine->context, engine->skip_ffn);
    int count = 1;
    while (count < width && !atomic_load_explicit(cancel, memory_order_relaxed)) {
        if (!decode(engine, tokens + count - 1, 1, DRAFT_SEQUENCE, position + count - 1, 1)) {
            count = 1;
            break;
        }
        const float *logits = llama_get_logits_ith(engine->context, -1);
        if (!logits) {
            count = 1;
            break;
        }
        llama_token token = 0;
        const int n_vocab = llama_vocab_n_tokens(engine->vocab);
        for (llama_token i = 1; i < n_vocab; ++i) {
            if (logits[i] > logits[token]) {
                token = i;
            }
        }
        if (token == engine->think_start || token == engine->think_end ||
            llama_vocab_is_eog(engine->vocab, token)) {
            break;
        }
        tokens[count++] = token;
    }
    llama_synchronize(engine->context);
    mini_lfm3_set_draft_mask(engine->context, 0);
    if (!llama_memory_seq_rm(memory, DRAFT_SEQUENCE, -1, -1)) {
        return 0;
    }
    stats->draft_seconds += now() - started;
    return count;
}
#endif

enum PrefillStatus { PREFILL_OK, PREFILL_STOPPED, PREFILL_FAILED };

static void remember(MiniEngine *engine, const llama_token *tokens, int count)
{
    const int start = count > PENALTY_WINDOW ? count - PENALTY_WINDOW : 0;
    for (int i = start; i < count; ++i) {
        engine->recent[(engine->position + i) % PENALTY_WINDOW] = tokens[i];
    }
    engine->position += count;
}

static enum PrefillStatus commit(MiniEngine *engine, llama_token *tokens, int count,
                                 atomic_bool *cancel)
{
    for (int offset = 0; offset < count;) {
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            return PREFILL_STOPPED;
        }
        const int left = count - offset;
        int batch_size = left < BATCH_SIZE ? left : BATCH_SIZE;
#ifdef MINI_SPECULATIVE_BENCH
        // Reproduce the normal decode boundaries before appending the next turn.
        if (offset < engine->pending_replay_count) {
            batch_size = 1;
        }
#endif
        const bool logits = left == batch_size;
        if (!decode(engine, tokens + offset, batch_size, CHAT_SEQUENCE, engine->position, logits)) {
            return PREFILL_FAILED;
        }
        remember(engine, tokens + offset, batch_size);
        offset += batch_size;
    }
#ifdef MINI_SPECULATIVE_BENCH
    engine->pending_replay_count = 0;
#endif
    return PREFILL_OK;
}

static bool emit_token(MiniEngine *engine, llama_token token, MiniStats stats, MiniOutput output, void *data)
{
    char small[256];
    char *piece = small;
    int bytes = llama_token_to_piece(engine->vocab, token, piece, sizeof(small), 0, false);
    if (bytes < 0) {
        piece = malloc((size_t)-bytes);
        if (!piece) {
            return false;
        }
        bytes = llama_token_to_piece(engine->vocab, token, piece, -bytes, 0, false);
    }
    output(piece, bytes > 0 ? (size_t)bytes : 0, stats, data);
    if (piece != small) {
        free(piece);
    }
    return true;
}

MiniResult mini_generate(MiniEngine *engine, const char *question, atomic_bool *cancel,
                         MiniOutput output, void *data)
{
    MiniResult result = {0};
    const double started = now();
    if (atomic_load_explicit(cancel, memory_order_relaxed)) {
        result.status = MINI_STOPPED;
        return result;
    }
    size_t length = strlen(question);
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

    const int user_start = engine->system_count;
    const int question_start = user_start + engine->start_count;
    const int room = engine->capacity - question_start - engine->turn_count -
                     engine->answer_prefix - engine->end_count;
    if (room <= 0) {
        return result;
    }
    llama_token *prompt = engine->prompt;
    const int question_count = llama_tokenize(engine->vocab, question, (int)length,
                                              prompt + question_start, room, false, false);
    if (question_count <= 0) {
        return result;
    }
    const int turn_count = engine->start_count + question_count + engine->turn_count + engine->answer_prefix;
    const int previous_answer = engine->pending_answer_count + engine->end_count;
    const int reply_budget = engine->capacity / 8 < engine->max_tokens ?
        engine->capacity / 8 : engine->max_tokens;
    const int fresh_room = room - question_count + 1;
    const int reserve = reply_budget < fresh_room ? reply_budget : fresh_room;
    const int continued_position = engine->position + previous_answer + turn_count;
    const int continued_room = engine->capacity - continued_position - engine->end_count + 1;
    if (engine->position && continued_room < reserve) {
        mini_reset(engine);
        result.context_reset = true;
    }

    result.error = NULL;
    const int previous_position = engine->position;
    const int prefix_count = previous_position ? previous_answer : user_start;
    memmove(prompt + prefix_count + engine->start_count, prompt + question_start,
            sizeof(*prompt) * (size_t)question_count);
    if (previous_position) {
        memcpy(prompt, engine->answer, sizeof(*prompt) * (size_t)engine->pending_answer_count);
        memcpy(prompt + engine->pending_answer_count, engine->end, sizeof(*prompt) * (size_t)engine->end_count);
    } else {
        memcpy(prompt, engine->system, sizeof(*prompt) * (size_t)user_start);
    }
    memcpy(prompt + prefix_count, engine->start, sizeof(*prompt) * (size_t)engine->start_count);
    const int turn_start = prefix_count + engine->start_count + question_count;
    memcpy(prompt + turn_start, engine->turn, sizeof(*prompt) * (size_t)engine->turn_count);
    const int prompt_count = prefix_count + turn_count;
    // LFM3's empty reasoning block belongs to the prompt for the first sample.
    if (engine->answer_prefix) {
        prompt[prompt_count - 2] = engine->think_start;
        prompt[prompt_count - 1] = engine->think_end;
    }
    const enum PrefillStatus prefill = commit(engine, prompt, prompt_count, cancel);
    if (prefill == PREFILL_FAILED) {
        goto decoding_failed;
    }
    if (prefill == PREFILL_STOPPED) {
        result.status = MINI_STOPPED;
        if (engine->position != previous_position) {
            mini_reset(engine);
            result.context_reset = true;
        }
        return result;
    }

    int answer_count = 0;
    llama_sampler_reset(engine->sampler);
    const int recent_start = engine->position > PENALTY_WINDOW ? engine->position - PENALTY_WINDOW : 0;
    for (int i = recent_start; i < engine->position; ++i) {
        llama_sampler_accept(engine->sampler, engine->recent[i % PENALTY_WINDOW]);
    }

    // Keep the prefill state available in case generation produces hidden reasoning.
    llama_synchronize(engine->context);
    llama_memory_t memory = llama_get_memory(engine->context);
    llama_memory_seq_cp(memory, CHAT_SEQUENCE, GENERATION_SEQUENCE, -1, -1);
    int position = engine->position;
    llama_token input = LLAMA_TOKEN_NULL;
    bool thinking = false;
    bool has_reasoning = false;
    int limit = engine->capacity - position - engine->end_count + 1;
    if (limit > engine->max_tokens) {
        limit = engine->max_tokens;
    }
    const int think_budget = limit / 2 < THINK_LIMIT ? limit / 2 : THINK_LIMIT;

    double first_token = 0.0;
#ifdef MINI_SPECULATIVE_BENCH
    struct Verification verification = {0};
#endif
    result.status = MINI_LIMIT;
    while (result.stats.tokens < limit) {
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            result.status = MINI_STOPPED;
            break;
        }
        int logit_index = -1;
        if (input != LLAMA_TOKEN_NULL) {
#ifdef MINI_SPECULATIVE_BENCH
            if (verification.index == verification.count) {
                const int left = limit - result.stats.tokens;
                const int width = left < engine->speculative_width ? left : engine->speculative_width;
                // Each batch starts with the previously emitted token and verifies its proposed successors.
                verification.tokens[0] = input;
                int count = 1;
                if (width > 1 && !has_reasoning && !verification.rollback_pending) {
                    count = propose(engine, memory, verification.tokens, width, position,
                                    cancel, &result.stats);
                    if (!count) {
                        goto decoding_failed;
                    }
                    if (atomic_load_explicit(cancel, memory_order_relaxed)) {
                        result.status = MINI_STOPPED;
                        break;
                    }
                }
                const double started_verification = count > 1 ? now() : 0.0;
                if (!decode(engine, verification.tokens, count, GENERATION_SEQUENCE, position, count)) {
                    goto decoding_failed;
                }
                if (count > 1) {
                    llama_synchronize(engine->context);
                    result.stats.drafts_proposed += count - 1;
                    ++result.stats.verification_batches;
                    result.stats.verification_seconds += now() - started_verification;
                }
                verification.count = count > 1 ? count : 0;
                verification.index = 0;
                verification.rollback_pending = false;
            }
            if (verification.count > 0) {
                logit_index = verification.index++;
            }
#else
            if (!decode(engine, &input, 1, GENERATION_SEQUENCE, position, 1)) {
                goto decoding_failed;
            }
#endif
            ++position;
        }
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            result.status = MINI_STOPPED;
            break;
        }

        if (thinking && result.stats.tokens >= think_budget) {
            // A forced closing token also takes a slot in the generation sequence.
            if (result.stats.tokens + 1 >= limit) {
                break;
            }
            --limit;
            input = engine->think_end;
            llama_sampler_accept(engine->sampler, input);
            thinking = false;
            continue;
        }
        const llama_token token = mini_chat_sampler_sample(engine->sampler, engine->context, logit_index);
#ifdef MINI_SPECULATIVE_BENCH
        if (verification.index < verification.count) {
            if (token == verification.tokens[verification.index]) {
                ++result.stats.drafts_accepted;
            } else {
                if (!llama_memory_seq_rm(memory, GENERATION_SEQUENCE, position, -1)) {
                    goto decoding_failed;
                }
                verification.index = verification.count;
                // The next exact decode applies the pending convolution snapshot.
                verification.rollback_pending = true;
            }
        }
#endif
        if (llama_vocab_is_eog(engine->vocab, token)) {
            result.status = MINI_DONE;
            break;
        }
        input = token;

        const double sampled = now();
        if (++result.stats.tokens == 1) {
            first_token = sampled;
            result.stats.first_seconds = sampled - started;
        } else if (sampled > first_token) {
            result.stats.tokens_per_second = (result.stats.tokens - 1) / (sampled - first_token);
        }

        if (token == engine->think_start) {
            has_reasoning = true;
            thinking = true;
        } else if (token == engine->think_end) {
            has_reasoning = true;
            thinking = false;
        }
        if (thinking || token == engine->think_end) {
            output("", 0, result.stats, data);
        } else {
            engine->answer[answer_count++] = token;
            if (!emit_token(engine, token, result.stats, output, data)) {
                result.error = "Insufficient memory to display the response.";
                break;
            }
        }
    }
    llama_synchronize(engine->context);
    const int decoded_reply = !has_reasoning ? position - engine->position : 0;
    bool reuse_reply = decoded_reply > 0;
#ifdef MINI_SPECULATIVE_BENCH
    // An unfinished block cannot be copied to the chat sequence. Replay the
    // decoded reply prefix from the saved prefill at the start of the next turn.
    reuse_reply = reuse_reply && verification.index == verification.count &&
        !verification.rollback_pending;
    engine->pending_replay_count = reuse_reply ? 0 : decoded_reply;
#endif
    if (reuse_reply) {
        // Reuse decoded reply tokens. The last sampled token may still need decoding.
        if (!llama_memory_seq_rm(memory, CHAT_SEQUENCE, -1, -1)) {
            goto decoding_failed;
        }
        llama_memory_seq_cp(memory, GENERATION_SEQUENCE, CHAT_SEQUENCE, -1, -1);
        remember(engine, engine->answer, decoded_reply);
        answer_count -= decoded_reply;
        memmove(engine->answer, engine->answer + decoded_reply,
                sizeof(*engine->answer) * (size_t)answer_count);
    }
    if (!llama_memory_seq_rm(memory, GENERATION_SEQUENCE, -1, -1)) {
        goto decoding_failed;
    }
    engine->pending_answer_count = answer_count;
    return result;

decoding_failed:
    mini_reset(engine);
    result.context_reset = true;
    result.error = "The model failed while generating the response.";
    return result;
}
