#define _POSIX_C_SOURCE 200809L
#include "gui.h"
#include "engine_module.h"
#include "markdown.h"
#include "options.h"

#include <dlfcn.h>
#include <gtk/gtk.h>
#ifdef MINI_X11_WELCOME
#include <gdk/gdkx.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#endif
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { TRANSCRIPT_CHARS = 65536, PROMPT_HISTORY_LIMIT = 100, RATE_WINDOW = 32 };

static const char chat_css[] =
    "window.mini-chat {"
    "  background-color: #101010;"
    "  background-image: none;"
    "}"
    "window.mini-chat.translucent {"
    "  background-color: rgba(0, 0, 0, 0.80);"
    "}"
    ".mini-chat .model-bar {"
    "  padding-bottom: 8px;"
    "  color: #f1f2f4;"
    "  border: none;"
    "  border-bottom: 1px solid rgba(255, 255, 255, 0.12);"
    "}"
    ".mini-chat .welcome {"
    "  padding: 28px 32px;"
    "  background-color: #1b1d20;"
    "  border: 1px solid #373b42;"
    "  border-radius: 14px;"
    "}"
    ".mini-chat .welcome-title { color: #f1f2f4; font-size: 1.75em; font-weight: 600; }"
    ".mini-chat .welcome-detail { color: #c0c2c6; }"
    ".mini-chat scrolledwindow, .mini-chat textview, .mini-chat textview text {"
    "  background: transparent;"
    "  color: #f1f2f4;"
    "}"
    ".mini-chat textview { font-size: 1.12em; }"
    ".mini-chat .composer {"
    "  padding: 5px;"
    "  background: rgba(255, 255, 255, 0.08);"
    "  border: 1px solid rgba(255, 255, 255, 0.16);"
    "  border-radius: 12px;"
    "}"
    ".mini-chat .composer entry {"
    "  min-height: 34px;"
    "  padding: 0 10px;"
    "  background: transparent;"
    "  color: #f1f2f4;"
    "  caret-color: #f1f2f4;"
    "  border: 1px solid transparent;"
    "  border-radius: 7px;"
    "  box-shadow: none;"
    "}"
    ".mini-chat .composer entry:focus { border-color: rgba(255, 255, 255, 0.28); }"
    ".mini-chat .composer entry placeholder { color: #c0c2c6; }"
    ".mini-chat entry selection, .mini-chat textview text selection {"
    "  background-color: #d5e1ee;"
    "  color: #12151a;"
    "}"
    ".mini-chat button.chat-action {"
    "  min-height: 34px;"
    "  padding: 0 12px;"
    "  background: transparent;"
    "  color: #f1f2f4;"
    "  border: none;"
    "  border-radius: 7px;"
    "  box-shadow: none;"
    "  text-shadow: none;"
    "}"
    ".mini-chat button.chat-action:hover { background-color: rgba(255, 255, 255, 0.12); }"
    ".mini-chat button.chat-action:active { background-color: rgba(255, 255, 255, 0.20); }"
    ".mini-chat button.chat-action:focus { outline: 1px solid #a7b7c9; outline-offset: -3px; }"
    ".mini-chat button.chat-action:disabled { color: #a3a5a9; }"
    ".mini-chat button.chat-action.send { background-color: #e9edf2; color: #12151a; font-weight: 600; }"
    ".mini-chat button.chat-action.send:hover { background-color: #ffffff; }"
    ".mini-chat button.chat-action.send:active { background-color: #c7cfd9; }"
    ".mini-chat button.chat-action.send:disabled { background-color: rgba(255, 255, 255, 0.10); color: #a3a5a9; }"
    ".mini-chat button.chat-action.choose-model {"
    "  min-height: 44px;"
    "  padding: 0 22px;"
    "  background-color: #234778;"
    "  color: #ffffff;"
    "  border: 1px solid #577eb4;"
    "  font-weight: 600;"
    "}"
    ".mini-chat button.chat-action.choose-model:hover { background-color: #2c548b; }"
    ".mini-chat button.chat-action.choose-model:active { background-color: #1d3b62; }"
    ".mini-chat .chat-footer { color: #c0c2c6; font-size: 0.9em; }";

typedef enum { NO_MODEL, LOADING, READY, GENERATING, LOAD_ERROR } Phase;

typedef struct {
    const MiniOptions *options;
    GtkWidget *body;
    GtkWidget *welcome;
    GtkLabel *welcome_title;
    GtkLabel *welcome_detail;
    GtkWidget *choose_model;
    GtkNativeDialog *chooser;
    GtkWidget *model_bar;
    GtkLabel *model_name;
    GtkWidget *open_model;
    char *model_path;
    const char *default_model;
    GtkWidget *scroller;
    GtkTextView *transcript;
    GtkTextBuffer *buffer;
    GtkTextMark *bottom;
    GtkTextMark *reply_start;
    GtkTextBuffer *reply_scratch;
    GString *reply;
    GtkAdjustment *scroll;
    GtkWidget *composer;
    GtkEntry *entry;
    GtkWidget *send;
    GtkWidget *stop;
    GtkWidget *clear;
    GtkLabel *status;
    GtkLabel *rate;
    GtkLabel *ttft;
    GtkLabel *ram;
    GtkLabel *cpu;
    Phase phase;
    bool stopping;
    char *queued_question;
    GPtrArray *prompt_history;
    guint history_position;
    char *history_draft;
    long page_size;
    gint64 last_wall;
    gint64 last_cpu;

    GThread *worker;
    GMutex lock;
    GCond request;
    atomic_bool cancel;
    atomic_bool closing;
    char *requested_model;
    char *question;
    bool reset_requested;
    guint update_id;
    Phase worker_phase;
    MiniResult result;
    double recent_rate;
    GString *incoming;
} Gui;

static const char *skip_whitespace(const char *text)
{
    while (*text && g_unichar_isspace(g_utf8_get_char(text))) {
        text = g_utf8_next_char(text);
    }
    return text;
}

static bool can_open_model(Phase phase)
{
    return phase == NO_MODEL || phase == READY || phase == LOAD_ERROR;
}

static void show_model_state(Gui *gui, const char *error)
{
    const bool loading = gui->phase == LOADING;
    const bool loaded = gui->phase == READY || gui->phase == GENERATING;

    gtk_widget_set_visible(gui->welcome, !loaded);
    if (!loaded) {
        gtk_label_set_text(gui->welcome_title, loading ? "Loading model…" :
                           error ? "Could not load the model" : "No model loaded");
        gtk_label_set_text(gui->welcome_detail, loading ?
                           "You can send your first question while the model loads." :
                           error ? error : "Load a local model to start a conversation.");
        gtk_button_set_label(GTK_BUTTON(gui->choose_model),
                             gui->phase == NO_MODEL && gui->default_model ?
                             "Open default model" : "Choose a GGUF model…");
        gtk_widget_set_visible(gui->choose_model, !loading);
    }
    gtk_widget_set_visible(GTK_WIDGET(gui->rate), loaded);
    gtk_widget_set_visible(GTK_WIDGET(gui->ttft), loaded);
    if (gui->composer) {
        gtk_widget_set_visible(gui->model_bar, loaded);
        gtk_widget_set_visible(gui->scroller, loaded);
        gtk_widget_set_visible(gui->composer, loading || loaded);
    }
}

static void refresh_controls(Gui *gui)
{
    const bool ready = gui->phase == READY;
    const bool running = gui->phase == GENERATING;
    gtk_widget_set_sensitive(gui->open_model, can_open_model(gui->phase));
    gtk_widget_set_sensitive(gui->clear, ready && gtk_text_buffer_get_char_count(gui->buffer) > 0);
    const char *draft = skip_whitespace(gtk_entry_get_text(gui->entry));
    gtk_widget_set_sensitive(gui->send, (ready || running || gui->phase == LOADING) &&
                             !gui->queued_question && *draft);
    gtk_widget_set_visible(gui->stop, running);
    gtk_widget_set_sensitive(gui->stop, running && !gui->stopping);
}

static void append(Gui *gui, const char *text, const char *tag)
{
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(gui->buffer, &end);
    if (tag) {
        gtk_text_buffer_insert_with_tags_by_name(gui->buffer, &end, text, -1, tag, NULL);
    } else {
        gtk_text_buffer_insert(gui->buffer, &end, text, -1);
    }
}

static void show_stats(Gui *gui, MiniStats stats, double recent_rate)
{
    char label[80];
    if (stats.tokens > 0) {
        g_snprintf(label, sizeof(label), "TTFT %.2f s", stats.first_seconds);
        gtk_label_set_text(gui->ttft, label);
    } else {
        gtk_label_set_text(gui->ttft, "TTFT —");
    }
    if (stats.tokens < 2) {
        gtk_label_set_text(gui->rate, "— tok/s");
        return;
    }
    if (recent_rate > 0.0) {
        g_snprintf(label, sizeof(label), "%.1f tok/s  ·  %d tokens", recent_rate, stats.tokens);
    } else {
        g_snprintf(label, sizeof(label), "%.1f tok/s avg  ·  %d tokens", stats.tokens_per_second, stats.tokens);
    }
    gtk_label_set_text(gui->rate, label);
}

static gboolean show_resources(gpointer data)
{
    Gui *gui = data;
    char label[48];
    FILE *statm = fopen("/proc/self/statm", "r");
    if (statm) {
        unsigned long resident_pages;
        if (gui->page_size > 0 && fscanf(statm, "%*s %lu", &resident_pages) == 1) {
            const double mib = (double)resident_pages * (double)gui->page_size / (1024.0 * 1024.0);
            g_snprintf(label, sizeof(label), "RAM %.0f MiB", mib);
            gtk_label_set_text(gui->ram, label);
        }
        fclose(statm);
    }

    struct timespec t;
    if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) == 0) {
        const gint64 wall = g_get_monotonic_time();
        const gint64 cpu = (gint64)t.tv_sec * G_USEC_PER_SEC + t.tv_nsec / 1000;
        if (gui->last_wall && wall > gui->last_wall) {
            const double percent = 100.0 * (double)(cpu - gui->last_cpu) / (double)(wall - gui->last_wall);
            g_snprintf(label, sizeof(label), "CPU %.0f %%", percent);
            gtk_label_set_text(gui->cpu, label);
        }
        gui->last_cpu = cpu;
        gui->last_wall = wall;
    }
    return G_SOURCE_CONTINUE;
}

static void start_question(Gui *gui, char *question)
{
    int excess = gtk_text_buffer_get_char_count(gui->buffer) - TRANSCRIPT_CHARS;
    if (excess > 0) {
        GtkTextIter first, cut;
        gtk_text_buffer_get_start_iter(gui->buffer, &first);
        gtk_text_buffer_get_iter_at_offset(gui->buffer, &cut, excess);
        gtk_text_buffer_delete(gui->buffer, &first, &cut);
    }
    if (gtk_text_buffer_get_char_count(gui->buffer)) {
        append(gui, "\n\n", NULL);
    }
    append(gui, "You\n", "speaker");
    append(gui, question, NULL);
    append(gui, "\n\nAssistant\n", "speaker");
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(gui->buffer, &end);
    gtk_text_buffer_move_mark(gui->buffer, gui->reply_start, &end);
    g_string_truncate(gui->reply, 0);
    gtk_text_view_scroll_mark_onscreen(gui->transcript, gui->bottom);

    gui->phase = GENERATING;
    g_mutex_lock(&gui->lock);
    atomic_store_explicit(&gui->cancel, false, memory_order_relaxed);
    gui->worker_phase = GENERATING;
    gui->question = question;
    gui->result = (MiniResult){0};
    g_cond_signal(&gui->request);
    g_mutex_unlock(&gui->lock);

    gtk_label_set_text(gui->status, "Generating…");
    show_stats(gui, (MiniStats){0}, 0.0);
    refresh_controls(gui);
}

static gboolean apply_update(gpointer data)
{
    Gui *gui = data;
    g_mutex_lock(&gui->lock);
    gui->update_id = 0;
    const Phase phase = gui->worker_phase;
    const MiniResult result = gui->result;
    const double recent_rate = gui->recent_rate;
    char *text = NULL;
    if (gui->incoming->len) {
        text = g_strdup(gui->incoming->str);
        g_string_truncate(gui->incoming, 0);
    }
    g_mutex_unlock(&gui->lock);

    if (text) {
        const double end = gtk_adjustment_get_upper(gui->scroll) - gtk_adjustment_get_page_size(gui->scroll);
        const bool follow = gtk_adjustment_get_value(gui->scroll) >= end - 32.0;
        g_string_append(gui->reply, text);
        g_free(text);

        mini_markdown_update(gui->buffer, gui->reply_start, gui->reply_scratch, gui->reply->str, gui->reply->len);
        if (follow) {
            gtk_text_view_scroll_mark_onscreen(gui->transcript, gui->bottom);
        }
    }
    show_stats(gui, result.stats, phase == GENERATING ? recent_rate : 0.0);

    if (phase == gui->phase) {
        return G_SOURCE_REMOVE;
    }
    gui->phase = phase;
    gui->stopping = false;
    show_model_state(gui, phase == LOAD_ERROR ? result.error : NULL);
    if (phase == READY) {
        const char *status = "Ready";
        if (result.error) {
            status = result.error;
        } else if (result.context_reset) {
            status = result.status == MINI_STOPPED ? "Stopped · Context reset" : "Context reset";
        } else if (result.status == MINI_STOPPED) {
            status = "Generation stopped";
        } else if (result.status == MINI_LIMIT) {
            status = "Response limit reached";
        }
        gtk_label_set_text(gui->status, status);
        if (gui->queued_question) {
            if (result.error) {
                append(gui, result.error, NULL);
            }
            start_question(gui, g_steal_pointer(&gui->queued_question));
        }
    } else if (phase == LOAD_ERROR) {
        gtk_label_set_text(gui->status, "");
        if (gui->queued_question) {
            if (!*gtk_entry_get_text(gui->entry)) {
                gtk_entry_set_text(gui->entry, gui->queued_question);
            }
            g_clear_pointer(&gui->queued_question, g_free);
        }
        gtk_widget_grab_focus(gui->choose_model);
    }
    refresh_controls(gui);
    return G_SOURCE_REMOVE;
}

// Producers hold lock so there is at most one queued GTK wakeup.
static void queue_update(Gui *gui)
{
    if (!atomic_load_explicit(&gui->closing, memory_order_relaxed) && !gui->update_id) {
        gui->update_id = g_idle_add_full(G_PRIORITY_DEFAULT, apply_update, gui, NULL);
    }
}

typedef struct {
    Gui *gui;
    GString *bytes;
    gint64 last_update;
    bool sent_text;
    double token_times[RATE_WINDOW];
    double recent_rate;
} Stream;

static void flush_output(Stream *stream, MiniStats stats, bool final)
{
    GString *bytes = stream->bytes;
    gsize length = bytes->len;
    if (!final && length) {
        // A token may contain only the beginning of a UTF-8 character.
        gsize last = length - 1;
        while (last > 0 && length - last < 4 && ((unsigned char)bytes->str[last] & 0xc0) == 0x80) {
            --last;
        }
        if (g_utf8_get_char_validated(bytes->str + last, (gssize)(length - last)) == (gunichar)-2) {
            length = last;
        }
    }
    Gui *gui = stream->gui;
    g_mutex_lock(&gui->lock);
    if (length) {
        stream->sent_text = true;
        if (g_utf8_validate(bytes->str, (gssize)length, NULL)) {
            g_string_append_len(gui->incoming, bytes->str, (gssize)length);
        } else {
            char *valid = g_utf8_make_valid(bytes->str, (gssize)length);
            g_string_append(gui->incoming, valid);
            g_free(valid);
        }
        g_string_erase(bytes, 0, (gssize)length);
    }
    gui->result.stats = stats;
    gui->recent_rate = stream->recent_rate;
    queue_update(gui);
    g_mutex_unlock(&gui->lock);
}

static void receive_output(const char *bytes, size_t length, MiniStats stats, void *data)
{
    Stream *stream = data;
    const int intervals = stats.tokens - 1;
    const int slot = intervals % RATE_WINDOW;
    if (intervals == 0) {
        stream->token_times[slot] = 0.0;
    } else if (stats.tokens_per_second > 0.0) {
        // Recover the engine's elapsed decode time, excluding the first token.
        const double elapsed = intervals / stats.tokens_per_second;
        const double window = elapsed - stream->token_times[intervals < RATE_WINDOW ? 0 : slot];
        if (window > 0.0) {
            stream->recent_rate = MIN(intervals, RATE_WINDOW) / window;
        }
        stream->token_times[slot] = elapsed;
    }
    g_string_append_len(stream->bytes, bytes, (gssize)length);
    const gint64 now = g_get_monotonic_time();
    if ((length && !stream->sent_text) || now - stream->last_update >= 100000) {
        stream->last_update = now;
        flush_output(stream, stats, false);
    }
}

static gpointer run_worker(gpointer data)
{
    Gui *gui = data;
    void *module = NULL;
    const MiniEngineApi *api = NULL;
    MiniEngine *engine = NULL;
    Stream stream = { .gui = gui, .bytes = g_string_new(NULL) };
    g_mutex_lock(&gui->lock);
    while (!atomic_load_explicit(&gui->closing, memory_order_relaxed)) {
        if (gui->requested_model) {
            char *path = g_steal_pointer(&gui->requested_model);
            g_mutex_unlock(&gui->lock);
            if (!api) {
                api = mini_load_engine(&module);
            }
            const char *error = "The inference engine is unavailable.";
            MiniOptions options = *gui->options;
            options.model_path = path;
            if (api) {
                api->close(engine);
                engine = api->open(&options, &gui->closing, &error);
            }
            g_free(path);
            g_mutex_lock(&gui->lock);
            gui->worker_phase = engine ? READY : LOAD_ERROR;
            gui->result = (MiniResult){ .error = engine ? NULL : error };
            queue_update(gui);
            continue;
        }
        if (engine && gui->reset_requested) {
            gui->reset_requested = false;
            g_mutex_unlock(&gui->lock);
            api->reset(engine);
            g_mutex_lock(&gui->lock);
            continue;
        }
        if (!engine || !gui->question) {
            g_cond_wait(&gui->request, &gui->lock);
            continue;
        }
        char *question = gui->question;
        gui->question = NULL;
        g_mutex_unlock(&gui->lock);

        stream.last_update = 0;
        stream.sent_text = false;
        stream.recent_rate = 0.0;
        const MiniResult result = api->generate(engine, question, &gui->cancel, receive_output, &stream);
        flush_output(&stream, result.stats, true);
        g_free(question);

        g_mutex_lock(&gui->lock);
        gui->worker_phase = READY;
        gui->result = result;
        queue_update(gui);
    }
    g_mutex_unlock(&gui->lock);
    g_string_free(stream.bytes, true);
    if (api) {
        api->close(engine);
        dlclose(module);
    }
    return NULL;
}

static void send_question(GtkWidget *widget, gpointer data)
{
    (void)widget;
    Gui *gui = data;
    if (gui->phase == NO_MODEL || gui->phase == LOAD_ERROR || gui->queued_question) {
        return;
    }
    const char *draft = skip_whitespace(gtk_entry_get_text(gui->entry));
    if (!*draft) {
        return;
    }
    if (strlen(draft) > MINI_QUESTION_BYTES) {
        gtk_label_set_text(gui->status, "The question is too long for this context.");
        return;
    }
    char *question = g_strchomp(g_strdup(draft));
    if (gui->prompt_history->len == PROMPT_HISTORY_LIMIT) {
        g_ptr_array_remove_index(gui->prompt_history, 0);
    }
    g_ptr_array_add(gui->prompt_history, g_strdup(question));
    gui->history_position = gui->prompt_history->len;
    g_clear_pointer(&gui->history_draft, g_free);
    if (gui->phase == READY) {
        start_question(gui, question);
    } else {
        gui->queued_question = question;
        gtk_label_set_text(gui->status, gui->phase == LOADING ? "Question queued while the model loads…" :
                           "Next question queued…");
    }
    gtk_entry_set_text(gui->entry, "");
    refresh_controls(gui);
    gtk_widget_grab_focus(GTK_WIDGET(gui->entry));
}

static void create_chat(Gui *gui);

static void close_chooser(Gui *gui)
{
    if (gui->chooser) {
        gtk_native_dialog_destroy(gui->chooser);
        g_clear_object(&gui->chooser);
    }
}

static void load_model(Gui *gui, char *path)
{
    if (!gui->composer) {
        create_chat(gui);
    }
    g_free(gui->model_path);
    gui->model_path = path;
    char *name = g_filename_display_basename(path);
    gtk_label_set_text(gui->model_name, name);
    g_free(name);
    char *display_path = g_filename_display_name(path);
    gtk_widget_set_tooltip_text(gui->open_model, display_path);
    g_free(display_path);

    gui->phase = LOADING;
    gtk_text_buffer_set_text(gui->buffer, "", 0);
    gtk_label_set_text(gui->status, "");
    show_stats(gui, (MiniStats){0}, 0.0);
    show_model_state(gui, NULL);
    refresh_controls(gui);
    gtk_widget_grab_focus(GTK_WIDGET(gui->entry));

    g_mutex_lock(&gui->lock);
    gui->reset_requested = false;
    gui->requested_model = g_strdup(path);
    if (gui->worker) {
        g_cond_signal(&gui->request);
    } else {
        gui->worker = g_thread_new("inference", run_worker, gui);
    }
    g_mutex_unlock(&gui->lock);
}

static void model_chosen(GtkNativeDialog *dialog, gint response, gpointer data)
{
    Gui *gui = data;
    char *path = response == GTK_RESPONSE_ACCEPT ?
                 gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dialog)) : NULL;
    close_chooser(gui);
    if (path) {
        load_model(gui, path);
    }
}

static void add_model_filters(GtkFileChooser *chooser)
{
    GtkFileFilter *gguf = gtk_file_filter_new();
    gtk_file_filter_set_name(gguf, "GGUF models");
    gtk_file_filter_add_pattern(gguf, "*.[gG][gG][uU][fF]");
    gtk_file_chooser_add_filter(chooser, gguf);
    GtkFileFilter *all = gtk_file_filter_new();
    gtk_file_filter_set_name(all, "All files");
    gtk_file_filter_add_pattern(all, "*");
    gtk_file_chooser_add_filter(chooser, all);
}

static void choose_model(GtkButton *button, gpointer data)
{
    Gui *gui = data;
    if (!can_open_model(gui->phase) || gui->chooser) {
        return;
    }
    GtkWindow *window = GTK_WINDOW(gtk_widget_get_toplevel(GTK_WIDGET(button)));
    GtkFileChooserNative *dialog = gtk_file_chooser_native_new("Open GGUF model", window,
        GTK_FILE_CHOOSER_ACTION_OPEN, "_Open", "_Cancel");
    gui->chooser = GTK_NATIVE_DIALOG(dialog);
    gtk_native_dialog_set_modal(gui->chooser, true);
    GtkFileChooser *chooser = GTK_FILE_CHOOSER(dialog);
    add_model_filters(chooser);
    if (gui->model_path) {
        char *directory = g_path_get_dirname(gui->model_path);
        gtk_file_chooser_set_current_folder(chooser, directory);
        g_free(directory);
    }
    g_signal_connect(dialog, "response", G_CALLBACK(model_chosen), gui);
    gtk_native_dialog_show(gui->chooser);
}

static void open_welcome_model(GtkButton *button, gpointer data)
{
    Gui *gui = data;
    if (gui->phase == NO_MODEL && gui->default_model) {
        load_model(gui, g_strdup(gui->default_model));
    } else {
        choose_model(button, data);
    }
}

#ifdef MINI_X11_WELCOME
int mini_pick_model(unsigned long parent, int result_fd)
{
    if (fcntl(result_fd, F_SETFD, FD_CLOEXEC) == -1) {
        return 1;
    }
    gdk_set_allowed_backends("x11");
    if (!gtk_init_check(NULL, NULL)) {
        fputs("Cannot open the X11 model chooser.\n", stderr);
        return 1;
    }

    GdkWindow *owner = gdk_x11_window_foreign_new_for_display(gdk_display_get_default(), parent);
    if (!owner) {
        return 1;
    }
    g_object_set(gtk_settings_get_default(), "gtk-application-prefer-dark-theme", TRUE, NULL);
    GtkWidget *dialog = gtk_file_chooser_dialog_new("Open GGUF model", NULL,
        GTK_FILE_CHOOSER_ACTION_OPEN, "_Cancel", GTK_RESPONSE_CANCEL,
        "_Open", GTK_RESPONSE_ACCEPT, NULL);
    add_model_filters(GTK_FILE_CHOOSER(dialog));
    gtk_dialog_set_default_response(GTK_DIALOG(dialog), GTK_RESPONSE_ACCEPT);
    gtk_window_set_modal(GTK_WINDOW(dialog), true);
    gtk_window_set_skip_taskbar_hint(GTK_WINDOW(dialog), true);
    gtk_widget_realize(dialog);
    gdk_window_set_transient_for(gtk_widget_get_window(dialog), owner);

    const int response = gtk_dialog_run(GTK_DIALOG(dialog));
    char *path = response == GTK_RESPONSE_ACCEPT ?
                 gtk_file_chooser_get_filename(GTK_FILE_CHOOSER(dialog)) : NULL;
    gtk_widget_destroy(dialog);
    g_object_unref(owner);

    // Write the whole path atomically so the launcher can reap before reading.
    const size_t length = path ? strlen(path) : 0;
    ssize_t written = 0;
    if (length && length < PATH_MAX && length <= PIPE_BUF) {
        do {
            written = write(result_fd, path, length);
        } while (written == -1 && errno == EINTR);
    }
    close(result_fd);
    g_free(path);
    return written == (ssize_t)length ? 0 : 1;
}
#endif

static gboolean navigate_prompt_history(GtkWidget *widget, GdkEventKey *event, gpointer data)
{
    Gui *gui = data;
    if (event->state & gtk_accelerator_get_default_mod_mask()) {
        return FALSE;
    }

    const guint end = gui->prompt_history->len;
    if (event->keyval == GDK_KEY_Up || event->keyval == GDK_KEY_KP_Up) {
        if (gui->history_position == 0) {
            return end > 0;
        }
        if (gui->history_position == end) {
            gui->history_draft = g_strdup(gtk_entry_get_text(gui->entry));
        }
        --gui->history_position;
    } else if (event->keyval == GDK_KEY_Down || event->keyval == GDK_KEY_KP_Down) {
        if (gui->history_position == end) {
            return end > 0;
        }
        ++gui->history_position;
    } else {
        return FALSE;
    }

    const char *prompt = gui->history_position == end ? gui->history_draft :
                         g_ptr_array_index(gui->prompt_history, gui->history_position);
    gtk_entry_set_text(gui->entry, prompt);
    gtk_editable_set_position(GTK_EDITABLE(widget), -1);
    if (gui->history_position == end) {
        g_clear_pointer(&gui->history_draft, g_free);
    }
    return TRUE;
}

static void stop_generation(GtkButton *button, gpointer data)
{
    (void)button;
    Gui *gui = data;
    if (gui->phase != GENERATING || gui->stopping) {
        return;
    }
    gui->stopping = true;
    atomic_store_explicit(&gui->cancel, true, memory_order_relaxed);
    gtk_label_set_text(gui->status, "Stopping…");
    refresh_controls(gui);
}

static void entry_changed(GtkEditable *entry, gpointer data)
{
    (void)entry;
    refresh_controls(data);
}

static void new_chat(GtkButton *button, gpointer data)
{
    (void)button;
    Gui *gui = data;
    g_mutex_lock(&gui->lock);
    gui->reset_requested = true;
    g_cond_signal(&gui->request);
    g_mutex_unlock(&gui->lock);
    gtk_text_buffer_set_text(gui->buffer, "", 0);
    gtk_label_set_text(gui->status, "Ready");
    show_stats(gui, (MiniStats){0}, 0.0);
    refresh_controls(gui);
    gtk_widget_grab_focus(GTK_WIDGET(gui->entry));
}

static void close_window(GtkWidget *window, gpointer data)
{
    (void)window;
    Gui *gui = data;
    close_chooser(gui);
    g_mutex_lock(&gui->lock);
    atomic_store_explicit(&gui->closing, true, memory_order_relaxed);
    atomic_store_explicit(&gui->cancel, true, memory_order_relaxed);
    g_cond_signal(&gui->request);
    g_mutex_unlock(&gui->lock);
    gtk_main_quit();
}

static void update_translucency(GdkScreen *screen, GtkWidget *window)
{
    GtkStyleContext *style = gtk_widget_get_style_context(window);
    if (gdk_screen_get_rgba_visual(screen) && gdk_screen_is_composited(screen)) {
        gtk_style_context_add_class(style, "translucent");
    } else {
        gtk_style_context_remove_class(style, "translucent");
    }
}

static void create_chat(Gui *gui)
{
    gui->model_bar = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_style_context_add_class(gtk_widget_get_style_context(gui->model_bar), "model-bar");
    gtk_box_pack_start(GTK_BOX(gui->body), gui->model_bar, false, false, 0);
    gtk_box_reorder_child(GTK_BOX(gui->body), gui->model_bar, 0);

    gui->model_name = GTK_LABEL(gtk_label_new(NULL));
    gtk_label_set_ellipsize(gui->model_name, PANGO_ELLIPSIZE_END);
    gtk_label_set_xalign(gui->model_name, 0);
    gtk_box_pack_start(GTK_BOX(gui->model_bar), GTK_WIDGET(gui->model_name), true, true, 0);
    gui->clear = gtk_button_new_with_label("New chat");
    gtk_style_context_add_class(gtk_widget_get_style_context(gui->clear), "chat-action");
    gtk_box_pack_end(GTK_BOX(gui->model_bar), gui->clear, false, false, 0);
    gui->open_model = gtk_button_new_with_label("Change model…");
    gtk_style_context_add_class(gtk_widget_get_style_context(gui->open_model), "chat-action");
    gtk_box_pack_end(GTK_BOX(gui->model_bar), gui->open_model, false, false, 0);

    gui->scroller = gtk_scrolled_window_new(NULL, NULL);
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(gui->scroller), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gui->scroll = gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(gui->scroller));
    gtk_box_pack_start(GTK_BOX(gui->body), gui->scroller, true, true, 0);

    gui->transcript = GTK_TEXT_VIEW(gtk_text_view_new());
    gtk_text_view_set_editable(gui->transcript, false);
    gtk_text_view_set_cursor_visible(gui->transcript, false);
    gtk_text_view_set_wrap_mode(gui->transcript, GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_left_margin(gui->transcript, 12);
    gtk_text_view_set_right_margin(gui->transcript, 12);
    gtk_text_view_set_top_margin(gui->transcript, 8);
    gtk_text_view_set_bottom_margin(gui->transcript, 8);
    gtk_text_view_set_pixels_inside_wrap(gui->transcript, 3);
    gtk_text_view_set_pixels_below_lines(gui->transcript, 3);
    gtk_container_add(GTK_CONTAINER(gui->scroller), GTK_WIDGET(gui->transcript));
    gui->buffer = gtk_text_view_get_buffer(gui->transcript);
    gtk_text_buffer_create_tag(gui->buffer, "speaker", "weight", PANGO_WEIGHT_SEMIBOLD,
                               "scale", 0.88, "foreground", "#c3d1e2", NULL);
    mini_markdown_create_tags(gui->buffer);
    gui->reply_scratch = gtk_text_buffer_new(gtk_text_buffer_get_tag_table(gui->buffer));
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(gui->buffer, &end);
    gui->bottom = gtk_text_buffer_create_mark(gui->buffer, NULL, &end, false);
    gui->reply_start = gtk_text_buffer_create_mark(gui->buffer, NULL, &end, true);

    gui->composer = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 5);
    gtk_style_context_add_class(gtk_widget_get_style_context(gui->composer), "composer");
    gtk_box_pack_end(GTK_BOX(gui->body), gui->composer, false, false, 0);
    gui->entry = GTK_ENTRY(gtk_entry_new());
    gtk_entry_set_placeholder_text(gui->entry, "Enter your question…");
    atk_object_set_name(gtk_widget_get_accessible(GTK_WIDGET(gui->entry)), "Your question");
    gtk_box_pack_start(GTK_BOX(gui->composer), GTK_WIDGET(gui->entry), true, true, 0);
    gui->send = gtk_button_new_with_label("Send");
    gtk_style_context_add_class(gtk_widget_get_style_context(gui->send), "chat-action");
    gtk_style_context_add_class(gtk_widget_get_style_context(gui->send), "send");
    gui->stop = gtk_button_new_with_label("Stop");
    gtk_style_context_add_class(gtk_widget_get_style_context(gui->stop), "chat-action");
    gtk_widget_set_no_show_all(gui->stop, true);
    gtk_box_pack_end(GTK_BOX(gui->composer), gui->send, false, false, 0);
    gtk_box_pack_end(GTK_BOX(gui->composer), gui->stop, false, false, 0);

    g_signal_connect(gui->entry, "changed", G_CALLBACK(entry_changed), gui);
    g_signal_connect(gui->entry, "key-press-event", G_CALLBACK(navigate_prompt_history), gui);
    g_signal_connect(gui->entry, "activate", G_CALLBACK(send_question), gui);
    g_signal_connect(gui->send, "clicked", G_CALLBACK(send_question), gui);
    g_signal_connect(gui->stop, "clicked", G_CALLBACK(stop_generation), gui);
    g_signal_connect(gui->clear, "clicked", G_CALLBACK(new_chat), gui);
    g_signal_connect(gui->open_model, "clicked", G_CALLBACK(choose_model), gui);
    gtk_widget_show_all(gui->model_bar);
    gtk_widget_show_all(gui->scroller);
    gtk_widget_show_all(gui->composer);
}

static void create_welcome(Gui *gui)
{
    gui->welcome = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_widget_set_halign(gui->welcome, GTK_ALIGN_CENTER);
    gtk_widget_set_valign(gui->welcome, GTK_ALIGN_CENTER);
    gtk_style_context_add_class(gtk_widget_get_style_context(gui->welcome), "welcome");
    gtk_box_pack_start(GTK_BOX(gui->body), gui->welcome, true, true, 0);

    gui->welcome_title = GTK_LABEL(gtk_label_new(NULL));
    gtk_label_set_line_wrap(gui->welcome_title, true);
    gtk_label_set_justify(gui->welcome_title, GTK_JUSTIFY_CENTER);
    gtk_style_context_add_class(gtk_widget_get_style_context(GTK_WIDGET(gui->welcome_title)), "welcome-title");
    gtk_box_pack_start(GTK_BOX(gui->welcome), GTK_WIDGET(gui->welcome_title), false, false, 0);

    gui->welcome_detail = GTK_LABEL(gtk_label_new(NULL));
    gtk_label_set_line_wrap(gui->welcome_detail, true);
    gtk_label_set_max_width_chars(gui->welcome_detail, 52);
    gtk_label_set_justify(gui->welcome_detail, GTK_JUSTIFY_CENTER);
    gtk_style_context_add_class(gtk_widget_get_style_context(GTK_WIDGET(gui->welcome_detail)), "welcome-detail");
    gtk_box_pack_start(GTK_BOX(gui->welcome), GTK_WIDGET(gui->welcome_detail), false, false, 0);

    gui->choose_model = gtk_button_new_with_label("Choose a GGUF model…");
    GtkStyleContext *style = gtk_widget_get_style_context(gui->choose_model);
    gtk_style_context_add_class(style, "chat-action");
    gtk_style_context_add_class(style, "choose-model");
    gtk_widget_set_halign(gui->choose_model, GTK_ALIGN_CENTER);
    gtk_widget_set_margin_top(gui->choose_model, 6);
    gtk_box_pack_start(GTK_BOX(gui->welcome), gui->choose_model, false, false, 0);
    g_signal_connect(gui->choose_model, "clicked", G_CALLBACK(open_welcome_model), gui);
}

int mini_gui(const MiniOptions *options, const char *initial_model)
{
    if (!gtk_init_check(NULL, NULL)) {
        fputs("Display unavailable. Build with MINI_GUI=OFF for terminal mode.\n", stderr);
        return 1;
    }

    Gui gui = {
        .options = options,
        .default_model = mini_default_model(),
        .incoming = g_string_new(NULL),
        .reply = g_string_new(NULL),
        .page_size = sysconf(_SC_PAGESIZE),
    };
    gui.prompt_history = g_ptr_array_new_with_free_func(g_free);
    g_mutex_init(&gui.lock);
    g_cond_init(&gui.request);
    atomic_init(&gui.cancel, false);
    atomic_init(&gui.closing, false);

    g_object_set(gtk_settings_get_default(), "gtk-application-prefer-dark-theme", TRUE, NULL);
    GtkWidget *window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(window), "Mini Inference");
    gtk_window_set_default_size(GTK_WINDOW(window), 800, 560);
    g_signal_connect(window, "destroy", G_CALLBACK(close_window), &gui);

    GdkScreen *screen = gtk_widget_get_screen(window);
    GtkCssProvider *css = gtk_css_provider_new();
    gtk_css_provider_load_from_data(css, chat_css, -1, NULL);
    gtk_style_context_add_provider_for_screen(screen, GTK_STYLE_PROVIDER(css), GTK_STYLE_PROVIDER_PRIORITY_APPLICATION);
    gtk_style_context_add_class(gtk_widget_get_style_context(window), "mini-chat");
    gtk_widget_set_visual(window, gdk_screen_get_rgba_visual(screen));
    update_translucency(screen, window);
    g_signal_connect_object(screen, "composited-changed", G_CALLBACK(update_translucency), window, 0);

    gui.body = gtk_box_new(GTK_ORIENTATION_VERTICAL, 12);
    gtk_container_set_border_width(GTK_CONTAINER(gui.body), 16);
    gtk_container_add(GTK_CONTAINER(window), gui.body);
    create_welcome(&gui);

    GtkWidget *footer = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 14);
    gtk_style_context_add_class(gtk_widget_get_style_context(footer), "chat-footer");
    gtk_box_pack_end(GTK_BOX(gui.body), footer, false, false, 0);
    gui.status = GTK_LABEL(gtk_label_new(NULL));
    gtk_label_set_xalign(gui.status, 0);
    gtk_label_set_ellipsize(gui.status, PANGO_ELLIPSIZE_END);
    gtk_box_pack_start(GTK_BOX(footer), GTK_WIDGET(gui.status), true, true, 0);
    gui.rate = GTK_LABEL(gtk_label_new("— tok/s"));
    gtk_widget_set_tooltip_text(GTK_WIDGET(gui.rate),
        "Speed over the last 32 token intervals during generation, and the average afterward.");
    gtk_box_pack_end(GTK_BOX(footer), GTK_WIDGET(gui.rate), false, false, 0);
    gui.ttft = GTK_LABEL(gtk_label_new("TTFT —"));
    gtk_widget_set_tooltip_text(GTK_WIDGET(gui.ttft), "Time from the start of inference to the first generated token.");
    gtk_box_pack_end(GTK_BOX(footer), GTK_WIDGET(gui.ttft), false, false, 0);
    gui.cpu = GTK_LABEL(gtk_label_new("CPU —"));
    gtk_widget_set_tooltip_text(GTK_WIDGET(gui.cpu), "Process CPU usage. 100% equals one fully utilized logical CPU.");
    gtk_box_pack_end(GTK_BOX(footer), GTK_WIDGET(gui.cpu), false, false, 0);
    gui.ram = GTK_LABEL(gtk_label_new("RAM —"));
    gtk_widget_set_tooltip_text(GTK_WIDGET(gui.ram), "Resident memory used by the process (RSS).");
    gtk_box_pack_end(GTK_BOX(footer), GTK_WIDGET(gui.ram), false, false, 0);

    gtk_widget_show_all(window);
    if (initial_model) {
        load_model(&gui, g_strdup(initial_model));
    } else {
        show_model_state(&gui, NULL);
        gtk_widget_grab_focus(gui.choose_model);
    }
    show_resources(&gui);
    const guint resource_timer = g_timeout_add_seconds(1, show_resources, &gui);

    gtk_main();
    g_source_remove(resource_timer);
    if (gui.worker) {
        g_thread_join(gui.worker);
    }
    if (gui.update_id) {
        g_source_remove(gui.update_id);
    }
    g_free(gui.model_path);
    g_free(gui.requested_model);
    g_free(gui.question);
    g_free(gui.queued_question);
    g_free(gui.history_draft);
    g_ptr_array_unref(gui.prompt_history);
    g_clear_object(&gui.reply_scratch);
    g_string_free(gui.reply, true);
    g_string_free(gui.incoming, true);
    g_cond_clear(&gui.request);
    g_mutex_clear(&gui.lock);
    gtk_style_context_remove_provider_for_screen(screen, GTK_STYLE_PROVIDER(css));
    g_object_unref(css);
    return 0;
}
