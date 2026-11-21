#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <gtk/gtk.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { TRANSCRIPT_CHARS = 65536 };

typedef enum { LOADING, READY, GENERATING, LOAD_ERROR } Phase;

typedef struct {
    const MiniOptions *options;
    GtkTextView *transcript;
    GtkTextBuffer *buffer;
    GtkTextMark *bottom;
    GtkAdjustment *scroll;
    GtkEntry *entry;
    GtkWidget *send;
    GtkWidget *stop;
    GtkWidget *clear;
    GtkLabel *status;
    GtkLabel *rate;
    GtkLabel *ram;
    GtkLabel *cpu;
    Phase phase;
    bool reset_next;
    bool stopping;
    char *queued_question;
    long page_size;
    gint64 last_wall;
    gint64 last_cpu;

    GMutex lock;
    GCond request;
    atomic_bool cancel;
    atomic_bool shutdown;
    bool closing;
    char *question;
    bool reset_requested;
    guint update_id;
    Phase worker_phase;
    MiniResult result;
    GString *incoming;
} Gui;

static const char *skip_whitespace(const char *text)
{
    while (*text && g_unichar_isspace(g_utf8_get_char(text))) {
        text = g_utf8_next_char(text);
    }
    return text;
}

static void refresh_controls(Gui *gui)
{
    const bool ready = gui->phase == READY;
    const bool running = gui->phase == GENERATING;
    gtk_widget_set_sensitive(gui->clear, ready && gtk_text_buffer_get_char_count(gui->buffer) > 0);
    const char *draft = skip_whitespace(gtk_entry_get_text(gui->entry));
    gtk_widget_set_sensitive(gui->send, gui->phase != LOAD_ERROR && !gui->queued_question && *draft);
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

static void show_rate(Gui *gui, MiniStats stats)
{
    if (stats.tokens < 2) {
        gtk_label_set_text(gui->rate, "— tok/s");
        return;
    }
    char label[80];
    g_snprintf(label, sizeof(label), "%.1f tok/s  ·  %d tokens", stats.tokens_per_second, stats.tokens);
    gtk_label_set_text(gui->rate, label);
}

static gboolean show_resources(gpointer data)
{
    Gui *gui = data;
    char label[48];
    FILE *statm = fopen("/proc/self/statm", "r");
    if (statm) {
        unsigned long mapped_pages, resident_pages;
        if (gui->page_size > 0 && fscanf(statm, "%lu %lu", &mapped_pages, &resident_pages) == 2) {
            const double mib = (double)resident_pages * (double)gui->page_size / (1024.0 * 1024.0);
            g_snprintf(label, sizeof(label), "RAM %.0f Mio", mib);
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
    append(gui, "Vous\n", "speaker");
    append(gui, question, NULL);
    append(gui, "\n\nBonsai\n", "speaker");
    gtk_text_view_scroll_mark_onscreen(gui->transcript, gui->bottom);

    gui->phase = GENERATING;
    g_mutex_lock(&gui->lock);
    atomic_store_explicit(&gui->cancel, false, memory_order_relaxed);
    gui->worker_phase = GENERATING;
    gui->question = question;
    gui->result = (MiniResult){0};
    gui->reset_requested = gui->reset_next;
    gui->reset_next = false;
    g_cond_signal(&gui->request);
    g_mutex_unlock(&gui->lock);

    gtk_label_set_text(gui->status, "Génération…");
    show_rate(gui, (MiniStats){0});
    refresh_controls(gui);
}

static gboolean apply_update(gpointer data)
{
    Gui *gui = data;
    g_mutex_lock(&gui->lock);
    gui->update_id = 0;
    const Phase phase = gui->worker_phase;
    const MiniResult result = gui->result;
    char *text = NULL;
    if (gui->incoming->len) {
        text = g_strdup(gui->incoming->str);
        g_string_truncate(gui->incoming, 0);
    }
    g_mutex_unlock(&gui->lock);

    if (text) {
        const double end = gtk_adjustment_get_upper(gui->scroll) - gtk_adjustment_get_page_size(gui->scroll);
        const bool follow = gtk_adjustment_get_value(gui->scroll) >= end - 32.0;
        append(gui, text, NULL);
        g_free(text);
        if (follow) {
            gtk_text_view_scroll_mark_onscreen(gui->transcript, gui->bottom);
        }
    }
    show_rate(gui, result.stats);

    if (phase == gui->phase) {
        return G_SOURCE_REMOVE;
    }
    gui->phase = phase;
    gui->stopping = false;
    if (phase == READY) {
        const char *status = "Prêt";
        if (result.error) {
            status = result.error;
        } else if (result.context_reset) {
            status = result.status == MINI_STOPPED ? "Arrêté · Contexte réinitialisé" : "Contexte réinitialisé";
        } else if (result.status == MINI_STOPPED) {
            status = "Génération arrêtée";
        } else if (result.status == MINI_LIMIT) {
            status = "Limite de réponse atteinte";
        }
        gtk_label_set_text(gui->status, status);
        if (gui->queued_question) {
            if (result.error) {
                append(gui, result.error, NULL);
            }
            start_question(gui, g_steal_pointer(&gui->queued_question));
        }
    } else if (phase == LOAD_ERROR) {
        gtk_label_set_text(gui->status, result.error);
        if (gui->queued_question) {
            if (*gtk_entry_get_text(gui->entry)) {
                append(gui, "Vous\n", "speaker");
                append(gui, gui->queued_question, NULL);
                append(gui, "\n\n", NULL);
            } else {
                gtk_entry_set_text(gui->entry, gui->queued_question);
            }
            g_clear_pointer(&gui->queued_question, g_free);
        }
        char *path = g_filename_display_name(gui->options->model_path);
        append(gui, path, NULL);
        g_free(path);
    }
    refresh_controls(gui);
    return G_SOURCE_REMOVE;
}

// Producers hold lock so there is at most one queued GTK wakeup.
static void queue_update(Gui *gui)
{
    if (!gui->closing && !gui->update_id) {
        gui->update_id = g_idle_add_full(G_PRIORITY_DEFAULT, apply_update, gui, NULL);
    }
}

typedef struct {
    Gui *gui;
    GString *bytes;
    gint64 last_update;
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
    queue_update(gui);
    g_mutex_unlock(&gui->lock);
}

static void receive_output(const char *bytes, size_t length, MiniStats stats, void *data)
{
    Stream *stream = data;
    g_string_append_len(stream->bytes, bytes, (gssize)length);
    const gint64 now = g_get_monotonic_time();
    if (now - stream->last_update >= 100000) {
        stream->last_update = now;
        flush_output(stream, stats, false);
    }
}

static gpointer run_worker(gpointer data)
{
    Gui *gui = data;
    const char *error;
    MiniEngine *engine = mini_open(gui->options, &gui->shutdown, &error);
    g_mutex_lock(&gui->lock);
    gui->worker_phase = engine ? READY : LOAD_ERROR;
    gui->result.error = engine ? NULL : error;
    queue_update(gui);
    if (!engine) {
        g_mutex_unlock(&gui->lock);
        return NULL;
    }

    Stream stream = { .gui = gui, .bytes = g_string_new(NULL) };
    while (!gui->closing) {
        if (!gui->question) {
            g_cond_wait(&gui->request, &gui->lock);
            continue;
        }
        char *question = gui->question;
        gui->question = NULL;
        const bool reset = gui->reset_requested;
        g_mutex_unlock(&gui->lock);

        if (reset) {
            mini_reset(engine);
        }
        stream.last_update = 0;
        const MiniResult result = mini_generate(engine, question, &gui->cancel, receive_output, &stream);
        flush_output(&stream, result.stats, true);
        g_free(question);

        g_mutex_lock(&gui->lock);
        gui->worker_phase = READY;
        gui->result = result;
        queue_update(gui);
    }
    g_mutex_unlock(&gui->lock);
    g_string_free(stream.bytes, true);
    mini_close(engine);
    return NULL;
}

static void send_question(GtkWidget *widget, gpointer data)
{
    (void)widget;
    Gui *gui = data;
    if (gui->phase == LOAD_ERROR || gui->queued_question) {
        return;
    }
    const char *draft = skip_whitespace(gtk_entry_get_text(gui->entry));
    if (!*draft) {
        return;
    }
    if (strlen(draft) > MINI_QUESTION_BYTES) {
        gtk_label_set_text(gui->status, "Question trop longue pour ce contexte.");
        return;
    }
    char *question = g_strchomp(g_strdup(draft));
    if (gui->phase == READY) {
        start_question(gui, question);
    } else {
        gui->queued_question = question;
        gtk_label_set_text(gui->status, gui->phase == LOADING ? "Question en attente du modèle…" :
                           "Question suivante en attente…");
    }
    gtk_entry_set_text(gui->entry, "");
    refresh_controls(gui);
    gtk_widget_grab_focus(GTK_WIDGET(gui->entry));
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
    gtk_label_set_text(gui->status, "Arrêt en cours…");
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
    gui->reset_next = true;
    gtk_text_buffer_set_text(gui->buffer, "", 0);
    gtk_label_set_text(gui->status, "Prêt");
    show_rate(gui, (MiniStats){0});
    refresh_controls(gui);
    gtk_widget_grab_focus(GTK_WIDGET(gui->entry));
}

static void close_window(GtkWidget *window, gpointer data)
{
    (void)window;
    Gui *gui = data;
    g_mutex_lock(&gui->lock);
    gui->closing = true;
    atomic_store_explicit(&gui->shutdown, true, memory_order_relaxed);
    atomic_store_explicit(&gui->cancel, true, memory_order_relaxed);
    g_cond_signal(&gui->request);
    g_mutex_unlock(&gui->lock);
    gtk_main_quit();
}

int mini_gui(const MiniOptions *options)
{
    if (!gtk_init_check(NULL, NULL)) {
        fputs("Affichage indisponible. Utilisez --prompt pour le mode terminal.\n", stderr);
        return 1;
    }

    Gui gui = { .options = options, .incoming = g_string_new(NULL), .page_size = sysconf(_SC_PAGESIZE) };
    g_mutex_init(&gui.lock);
    g_cond_init(&gui.request);
    atomic_init(&gui.cancel, false);
    atomic_init(&gui.shutdown, false);

    GtkWidget *window = gtk_window_new(GTK_WINDOW_TOPLEVEL);
    gtk_window_set_title(GTK_WINDOW(window), "Mini Inference");
    gtk_window_set_default_size(GTK_WINDOW(window), 680, 480);
    g_signal_connect(window, "destroy", G_CALLBACK(close_window), &gui);

    GtkWidget *header = gtk_header_bar_new();
    gtk_header_bar_set_title(GTK_HEADER_BAR(header), "Mini Inference");
    gtk_header_bar_set_subtitle(GTK_HEADER_BAR(header), "Bonsai 2 · 2B · Local");
    gtk_header_bar_set_show_close_button(GTK_HEADER_BAR(header), true);
    gui.clear = gtk_button_new_with_label("Nouveau chat");
    gtk_header_bar_pack_start(GTK_HEADER_BAR(header), gui.clear);
    gtk_window_set_titlebar(GTK_WINDOW(window), header);

    GtkWidget *body = gtk_box_new(GTK_ORIENTATION_VERTICAL, 10);
    gtk_container_set_border_width(GTK_CONTAINER(body), 12);
    gtk_container_add(GTK_CONTAINER(window), body);

    GtkWidget *scroller = gtk_scrolled_window_new(NULL, NULL);
    gtk_scrolled_window_set_policy(GTK_SCROLLED_WINDOW(scroller), GTK_POLICY_NEVER, GTK_POLICY_AUTOMATIC);
    gtk_scrolled_window_set_shadow_type(GTK_SCROLLED_WINDOW(scroller), GTK_SHADOW_IN);
    gui.scroll = gtk_scrolled_window_get_vadjustment(GTK_SCROLLED_WINDOW(scroller));
    gtk_box_pack_start(GTK_BOX(body), scroller, true, true, 0);

    gui.transcript = GTK_TEXT_VIEW(gtk_text_view_new());
    gtk_text_view_set_editable(gui.transcript, false);
    gtk_text_view_set_cursor_visible(gui.transcript, false);
    gtk_text_view_set_wrap_mode(gui.transcript, GTK_WRAP_WORD_CHAR);
    gtk_text_view_set_left_margin(gui.transcript, 16);
    gtk_text_view_set_right_margin(gui.transcript, 16);
    gtk_text_view_set_top_margin(gui.transcript, 14);
    gtk_text_view_set_bottom_margin(gui.transcript, 14);
    gtk_text_view_set_pixels_inside_wrap(gui.transcript, 3);
    gtk_container_add(GTK_CONTAINER(scroller), GTK_WIDGET(gui.transcript));
    gui.buffer = gtk_text_view_get_buffer(gui.transcript);
    gtk_text_buffer_create_tag(gui.buffer, "speaker", "weight", PANGO_WEIGHT_BOLD, NULL);
    GtkTextIter end;
    gtk_text_buffer_get_end_iter(gui.buffer, &end);
    gui.bottom = gtk_text_buffer_create_mark(gui.buffer, NULL, &end, false);

    GtkWidget *actions = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 8);
    gtk_box_pack_start(GTK_BOX(body), actions, false, false, 0);
    gui.entry = GTK_ENTRY(gtk_entry_new());
    gtk_entry_set_placeholder_text(gui.entry, "Écrivez votre question…");
    gtk_box_pack_start(GTK_BOX(actions), GTK_WIDGET(gui.entry), true, true, 0);
    gui.send = gtk_button_new_with_label("Envoyer");
    gtk_style_context_add_class(gtk_widget_get_style_context(gui.send), "suggested-action");
    gui.stop = gtk_button_new_with_label("Arrêter");
    gtk_box_pack_end(GTK_BOX(actions), gui.send, false, false, 0);
    gtk_box_pack_end(GTK_BOX(actions), gui.stop, false, false, 0);

    GtkWidget *footer = gtk_box_new(GTK_ORIENTATION_HORIZONTAL, 10);
    gtk_box_pack_start(GTK_BOX(body), footer, false, false, 0);
    gui.status = GTK_LABEL(gtk_label_new("Chargement du modèle…"));
    gtk_label_set_xalign(gui.status, 0);
    gtk_label_set_ellipsize(gui.status, PANGO_ELLIPSIZE_END);
    gtk_box_pack_start(GTK_BOX(footer), GTK_WIDGET(gui.status), true, true, 0);
    gui.rate = GTK_LABEL(gtk_label_new("— tok/s"));
    gtk_box_pack_end(GTK_BOX(footer), GTK_WIDGET(gui.rate), false, false, 0);
    gui.cpu = GTK_LABEL(gtk_label_new("CPU —"));
    gtk_widget_set_tooltip_text(GTK_WIDGET(gui.cpu), "Activité du processus, 100 % équivaut à un processeur logique occupé.");
    gtk_box_pack_end(GTK_BOX(footer), GTK_WIDGET(gui.cpu), false, false, 0);
    gui.ram = GTK_LABEL(gtk_label_new("RAM —"));
    gtk_widget_set_tooltip_text(GTK_WIDGET(gui.ram), "Mémoire résidente du processus (RSS).");
    gtk_box_pack_end(GTK_BOX(footer), GTK_WIDGET(gui.ram), false, false, 0);

    g_signal_connect(gui.entry, "changed", G_CALLBACK(entry_changed), &gui);
    g_signal_connect(gui.entry, "activate", G_CALLBACK(send_question), &gui);
    g_signal_connect(gui.send, "clicked", G_CALLBACK(send_question), &gui);
    g_signal_connect(gui.stop, "clicked", G_CALLBACK(stop_generation), &gui);
    g_signal_connect(gui.clear, "clicked", G_CALLBACK(new_chat), &gui);
    refresh_controls(&gui);
    gtk_window_set_focus(GTK_WINDOW(window), GTK_WIDGET(gui.entry));
    gtk_widget_show_all(window);
    show_resources(&gui);
    const guint resource_timer = g_timeout_add_seconds(1, show_resources, &gui);

    GThread *worker = g_thread_new("inference", run_worker, &gui);
    gtk_main();
    g_source_remove(resource_timer);
    g_thread_join(worker);
    if (gui.update_id) {
        g_source_remove(gui.update_id);
    }
    g_free(gui.question);
    g_free(gui.queued_question);
    g_string_free(gui.incoming, true);
    g_cond_clear(&gui.request);
    g_mutex_clear(&gui.lock);
    return gui.phase == LOAD_ERROR ? 1 : 0;
}
