#ifdef __linux__
#define _GNU_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include "engine.h"

#include <ggml-cpu.h>
#include <llama.h>
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <sched.h>
#endif

enum {
    BATCH_SIZE = 64, FRAME_SIZE = 32, SYSTEM_SIZE = 96, MAX_AUTO_THREADS = 4,
    TOP_K = 50, PENALTY_WINDOW = 64, THINK_LIMIT = 256,
    CHAT_SEQUENCE = 0, GENERATION_SEQUENCE = 1,
};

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
    int answer_count;
    int capacity;
    int position;
    int max_tokens;
};

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec / 1000000000.0;
}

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
    return cpus < MAX_AUTO_THREADS ? (int)cpus : MAX_AUTO_THREADS;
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

    llama_log_set(log_error, NULL);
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
    engine->context = llama_init_from_model(engine->model, context);
    *error = "Could not allocate the model context.";
    if (!engine->context) {
        goto failed;
    }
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
    engine->answer = malloc(sizeof(*engine->answer) * (size_t)(engine->max_tokens + 2 + engine->end_count));
    if (!engine->prompt || !engine->answer) {
        goto failed;
    }
    if (engine->answer_prefix) {
        engine->answer[0] = engine->think_start;
        engine->answer[1] = engine->think_end;
    }

    struct llama_sampler_chain_params sampling = llama_sampler_chain_default_params();
    sampling.no_perf = true;
    engine->sampler = llama_sampler_chain_init(sampling);
    if (options->greedy) {
        llama_sampler_chain_add(engine->sampler, llama_sampler_init_greedy());
    } else {
        // LiquidAI's general chat defaults for LFM3.
        const int vocab_size = llama_vocab_n_tokens(engine->vocab);
        llama_sampler_chain_add(engine->sampler, llama_sampler_init_penalties(vocab_size, PENALTY_WINDOW, 1.1f, 0.0f, 0.0f));
        llama_sampler_chain_add(engine->sampler, llama_sampler_init_top_k(TOP_K));
        llama_sampler_chain_add(engine->sampler, llama_sampler_init_temp(0.1f));
        llama_sampler_chain_add(engine->sampler, llama_sampler_init_dist(options->seed));
    }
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
}

void mini_reset(MiniEngine *engine)
{
    llama_synchronize(engine->context);
    llama_memory_clear(llama_get_memory(engine->context), false);
    engine->position = 0;
    engine->answer_count = 0;
}

static bool decode(MiniEngine *engine, llama_token *tokens, int count,
                   llama_seq_id sequence, int position, bool output_last)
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
    logits[count - 1] = output_last;
    return llama_decode(engine->context, batch) == 0;
}

enum PrefillStatus { PREFILL_OK, PREFILL_STOPPED, PREFILL_FAILED };

static enum PrefillStatus commit(MiniEngine *engine, llama_token *tokens, int count,
                                 bool output_last, atomic_bool *cancel)
{
    for (int offset = 0; offset < count; offset += BATCH_SIZE) {
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            return PREFILL_STOPPED;
        }
        const int left = count - offset;
        const int batch_size = left < BATCH_SIZE ? left : BATCH_SIZE;
        const bool logits = output_last && left == batch_size;
        if (!decode(engine, tokens + offset, batch_size, CHAT_SEQUENCE, engine->position, logits)) {
            return PREFILL_FAILED;
        }
        for (int i = 0; i < batch_size; ++i) {
            engine->recent[(engine->position + i) % PENALTY_WINDOW] = tokens[offset + i];
        }
        engine->position += batch_size;
    }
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
    const int answer_frame = engine->answer_prefix + engine->end_count;
    const int room = engine->capacity - question_start - engine->turn_count - answer_frame;
    if (room <= 0) {
        return result;
    }
    llama_token *prompt = engine->prompt;
    const int question_count = llama_tokenize(engine->vocab, question, (int)length,
                                              prompt + question_start, room, false, false);
    if (question_count <= 0) {
        return result;
    }
    const int turn_start = question_start + question_count;
    const int prompt_count = turn_start + engine->turn_count;
    memcpy(prompt + user_start, engine->start, sizeof(*prompt) * (size_t)engine->start_count);
    memcpy(prompt + turn_start, engine->turn, sizeof(*prompt) * (size_t)engine->turn_count);

    const int previous_answer = answer_frame + engine->answer_count;
    const int reply_budget = engine->capacity / 8 < engine->max_tokens ?
        engine->capacity / 8 : engine->max_tokens;
    const int fresh_room = room - question_count + 1;
    const int reserve = reply_budget < fresh_room ? reply_budget : fresh_room;
    const int continued_position = engine->position + previous_answer + prompt_count - user_start;
    const int continued_room = engine->capacity - continued_position - answer_frame + 1;
    if (engine->position && continued_room < reserve) {
        mini_reset(engine);
        result.context_reset = true;
    }

    result.error = NULL;
    const int previous_position = engine->position;
    enum PrefillStatus prefill = PREFILL_OK;
    if (engine->position) {
        memcpy(engine->answer + engine->answer_prefix + engine->answer_count, engine->end,
               sizeof(*engine->answer) * (size_t)engine->end_count);
        prefill = commit(engine, engine->answer, previous_answer, false, cancel);
    } else {
        memcpy(prompt, engine->system, sizeof(*prompt) * (size_t)user_start);
    }
    const int offset = previous_position ? user_start : 0;
    if (prefill == PREFILL_OK) {
        prefill = commit(engine, prompt + offset, prompt_count - offset, !engine->answer_prefix, cancel);
    }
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

    engine->answer_count = 0;
    llama_sampler_reset(engine->sampler);
    const int recent_start = engine->position > PENALTY_WINDOW ? engine->position - PENALTY_WINDOW : 0;
    for (int i = recent_start; i < engine->position; ++i) {
        llama_sampler_accept(engine->sampler, engine->recent[i % PENALTY_WINDOW]);
    }

    // The next turn drops previous reasoning. Generate on a temporary
    // sequence so the committed attention and convolution state stays clean.
    llama_synchronize(engine->context);
    llama_memory_t memory = llama_get_memory(engine->context);
    llama_memory_seq_cp(memory, CHAT_SEQUENCE, GENERATION_SEQUENCE, -1, -1);
    int position = engine->position;
    // LFM3 starts with an empty reasoning block. LFM2 starts from the prompt logits.
    llama_token input[] = { engine->think_start, engine->think_end };
    int input_count = engine->answer_prefix;
    for (int i = 0; i < input_count; ++i) {
        llama_sampler_accept(engine->sampler, input[i]);
    }
    bool thinking = false;
    int limit = engine->capacity - position - answer_frame + 1;
    if (limit > engine->max_tokens) {
        limit = engine->max_tokens;
    }
    const int think_budget = limit / 2 < THINK_LIMIT ? limit / 2 : THINK_LIMIT;

    double first_token = 0.0;
    result.status = MINI_LIMIT;
    while (result.stats.tokens < limit) {
        if (atomic_load_explicit(cancel, memory_order_relaxed)) {
            result.status = MINI_STOPPED;
            break;
        }
        if (input_count && !decode(engine, input, input_count, GENERATION_SEQUENCE, position, true)) {
            goto decoding_failed;
        }
        position += input_count;
        input_count = 1;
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
            input[0] = engine->think_end;
            llama_sampler_accept(engine->sampler, input[0]);
            thinking = false;
            continue;
        }
        const llama_token token = llama_sampler_sample(engine->sampler, engine->context, -1);
        if (llama_vocab_is_eog(engine->vocab, token)) {
            result.status = MINI_DONE;
            break;
        }
        input[0] = token;

        const double sampled = now();
        if (++result.stats.tokens == 1) {
            first_token = sampled;
            result.stats.first_seconds = sampled - started;
        } else if (sampled > first_token) {
            result.stats.tokens_per_second = (result.stats.tokens - 1) / (sampled - first_token);
        }

        if (token == engine->think_start) {
            thinking = true;
        } else if (token == engine->think_end) {
            thinking = false;
        }
        if (thinking || token == engine->think_end) {
            output("", 0, result.stats, data);
        } else {
            engine->answer[engine->answer_prefix + engine->answer_count++] = token;
            if (!emit_token(engine, token, result.stats, output, data)) {
                result.error = "Insufficient memory to display the response.";
                break;
            }
        }
    }
    llama_synchronize(engine->context);
    if (!llama_memory_seq_rm(memory, GENERATION_SEQUENCE, -1, -1)) {
        goto decoding_failed;
    }
    return result;

decoding_failed:
    mini_reset(engine);
    result.context_reset = true;
    result.error = "The model failed while generating the response.";
    return result;
}
