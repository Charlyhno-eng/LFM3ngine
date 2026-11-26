#define _GNU_SOURCE
#include "options.h"

#include <X11/keysym.h>
#include <xcb/xcb.h>

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum { BUTTON_WIDTH = 224, BUTTON_HEIGHT = 44 };
enum Color { BACKGROUND, CARD, BORDER, TEXT, MUTED, BUTTON, HOVER, FOCUS, ERROR };

typedef struct {
    xcb_font_t id;
    int16_t widths[128];
} Font;

typedef struct {
    xcb_connection_t *connection;
    xcb_window_t window;
    xcb_gcontext_t gc;
    xcb_atom_t protocols, close_window;
    Font title, text;
    uint32_t colors[ERROR + 1];
    int width, height;
    int button_x, button_y;
    bool focused, hover, pressed, picker_failed;
    const char *default_model;
    pid_t picker;
    int result_fd;
    char resources[64];
} Welcome;

static bool gtk_executable(char path[PATH_MAX])
{
    const char name[] = "mini-inference-gtk";
    const ssize_t length = readlink("/proc/self/exe", path, PATH_MAX - 1);
    if (length <= 0 || length == PATH_MAX - 1) {
        return false;
    }
    path[length] = '\0';
    char *filename = strrchr(path, '/');
    if (!filename || (size_t)(filename + 1 - path) + sizeof(name) > PATH_MAX) {
        return false;
    }
    memcpy(filename + 1, name, sizeof(name));
    return true;
}

static bool prefer_gtk(void)
{
    const char *backend = getenv("GDK_BACKEND");
    const char *session = getenv("XDG_SESSION_TYPE");
    const char *accessibility = getenv("GTK_A11Y");
    const char *scale = getenv("GDK_SCALE");
    const char *portal = getenv("GTK_USE_PORTAL");
    const char *welcome = getenv("MINI_GTK_WELCOME");
    return (welcome && strcmp(welcome, "1") == 0) ||
           (backend && *backend && strcmp(backend, "x11") != 0) ||
           (session && strcmp(session, "wayland") == 0) ||
           getenv("WAYLAND_DISPLAY") || getenv("WAYLAND_SOCKET") ||
           (accessibility && *accessibility && strcmp(accessibility, "none") != 0) ||
           getenv("AT_SPI_BUS_ADDRESS") ||
           (portal && strcmp(portal, "1") == 0) ||
           (scale && strcmp(scale, "1") != 0) || getenv("GDK_DPI_SCALE");
}

static xcb_atom_t intern_atom(xcb_connection_t *connection, const char *name, bool existing)
{
    xcb_intern_atom_reply_t *reply = xcb_intern_atom_reply(connection,
        xcb_intern_atom(connection, existing, strlen(name), name), NULL);
    const xcb_atom_t atom = reply ? reply->atom : XCB_ATOM_NONE;
    free(reply);
    return atom;
}

static bool has_accessibility_bus(xcb_connection_t *connection, xcb_window_t root)
{
    const xcb_atom_t property = intern_atom(connection, "AT_SPI_BUS", true);
    if (property == XCB_ATOM_NONE) {
        return false;
    }
    xcb_get_property_reply_t *reply = xcb_get_property_reply(connection,
        xcb_get_property(connection, false, root, property, XCB_GET_PROPERTY_TYPE_ANY, 0, 0), NULL);
    const bool advertised = reply && reply->bytes_after > 0;
    free(reply);
    return advertised;
}

static bool accessibility_requires_gtk(xcb_connection_t *connection, xcb_window_t root, const char *gtk)
{
    if (!has_accessibility_bus(connection, root)) {
        return false;
    }

    // Keep the session bus libraries in a short-lived child.
    const pid_t child = fork();
    if (child == 0) {
        close(xcb_get_file_descriptor(connection));
        execl(gtk, gtk, "--accessibility-inactive", (char *)NULL);
        _exit(1);
    }
    if (child == -1) {
        return true;
    }
    int status;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited == -1 && errno == EINTR);
    return waited == -1 || !WIFEXITED(status) || WEXITSTATUS(status) != 0;
}

static void fill(Welcome *w, int x, int y, int width, int height, int radius, enum Color color)
{
    xcb_change_gc(w->connection, w->gc, XCB_GC_FOREGROUND, &w->colors[color]);
    xcb_rectangle_t rectangles[2] = { { x, y + radius, width, height - 2 * radius } };
    if (radius) {
        const int diameter = 2 * radius;
        const xcb_arc_t corners[] = {
            { x, y, diameter, diameter, 90 * 64, 90 * 64 },
            { x + width - diameter, y, diameter, diameter, 0, 90 * 64 },
            { x, y + height - diameter, diameter, diameter, 180 * 64, 90 * 64 },
            { x + width - diameter, y + height - diameter, diameter, diameter, 270 * 64, 90 * 64 },
        };
        xcb_poly_fill_arc(w->connection, w->window, w->gc, 4, corners);
        rectangles[1] = (xcb_rectangle_t){ x + radius, y, width - diameter, height };
    }
    xcb_poly_fill_rectangle(w->connection, w->window, w->gc, radius ? 2 : 1, rectangles);
}

static int text_width(const Font *font, const char *value)
{
    int width = 0;
    for (const unsigned char *c = (const unsigned char *)value; *c; ++c) {
        width += font->widths[*c & 0x7f];
    }
    return width;
}

static void label(Welcome *w, const Font *font, int center, int baseline,
                  const char *value, enum Color color)
{
    const size_t length = strlen(value);
    const int x = center - text_width(font, value) / 2;
    const uint32_t values[] = { w->colors[color], font->id };
    xcb_change_gc(w->connection, w->gc, XCB_GC_FOREGROUND | XCB_GC_FONT, values);
    // A PolyText8 item starts with its character count and horizontal offset.
    uint8_t item[2 + 254] = { length, 0 };
    memcpy(item + 2, value, length);
    xcb_poly_text_8(w->connection, w->window, w->gc, x, baseline, length + 2, item);
}

static void draw_footer(Welcome *w)
{
    const int width = text_width(&w->text, w->resources);
    fill(w, 0, w->height - 34, w->width, 34, 0, BACKGROUND);
    label(w, &w->text, w->width - 16 - width / 2, w->height - 16, w->resources, MUTED);
}

static void draw(Welcome *w)
{
    const int center = w->width / 2;
    const int width = w->width > 456 ? 424 : w->width - 32;
    const int x = center - width / 2;
    const int y = (w->height - 202) / 2;
    w->button_x = center - BUTTON_WIDTH / 2;
    w->button_y = y + 105;

    fill(w, 0, 0, w->width, w->height, 0, BACKGROUND);
    fill(w, x, y, width, 184, 14, BORDER);
    fill(w, x + 1, y + 1, width - 2, 182, 13, CARD);
    label(w, &w->title, center, y + 51, "No model loaded", TEXT);
    label(w, &w->text, center, y + 78, "Load a local model to start a conversation.", MUTED);
    fill(w, w->button_x, w->button_y, BUTTON_WIDTH, BUTTON_HEIGHT, 8,
         w->focused && !w->picker ? FOCUS : BORDER);
    fill(w, w->button_x + 1, w->button_y + 1, BUTTON_WIDTH - 2, BUTTON_HEIGHT - 2, 7,
         w->picker ? CARD : w->hover ? HOVER : BUTTON);
    const char *action = w->default_model ? "Open default model" : "Choose a GGUF model";
    label(w, &w->text, center, w->button_y + 27, w->picker ? "Selecting a model..." : action, TEXT);
    if (w->picker_failed) {
        label(w, &w->text, center, y + 170, "Could not open the model chooser. Try again.", ERROR);
    }
    draw_footer(w);
}

static int64_t microseconds(clockid_t clock)
{
    struct timespec t;
    return clock_gettime(clock, &t) == 0 ? (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000 : 0;
}

static unsigned long resident_kib(void)
{
    const int fd = open("/proc/self/smaps_rollup", O_RDONLY | O_CLOEXEC);
    if (fd == -1) {
        return 0;
    }
    char buffer[256];
    const ssize_t length = read(fd, buffer, sizeof(buffer) - 1);
    close(fd);
    if (length <= 0) {
        return 0;
    }
    buffer[length] = '\0';
    const char *line = strchr(buffer, '\n');
    const char field[] = "\nRss:";
    if (!line || strncmp(line, field, sizeof(field) - 1) != 0 ||
        !strchr(line + 1, '\n')) {
        return 0;
    }
    return strtoul(line + sizeof(field) - 1, NULL, 10);
}

static bool update_resources(Welcome *w, int64_t elapsed, int64_t cpu_time)
{
    const unsigned long rss = resident_kib();
    char ram[32] = "RAM --";
    if (rss) {
        const unsigned long tenths = (rss * 10 + 512) / 1024;
        snprintf(ram, sizeof(ram), "RAM %lu.%lu MiB", tenths / 10, tenths % 10);
    }
    char resources[sizeof(w->resources)];
    if (elapsed > 0) {
        const int percent = (int)((100 * cpu_time + elapsed / 2) / elapsed);
        snprintf(resources, sizeof(resources), "%s   CPU %d%%", ram, percent);
    } else {
        snprintf(resources, sizeof(resources), "%s", ram);
    }
    if (strcmp(w->resources, resources) == 0) {
        return false;
    }
    strcpy(w->resources, resources);
    return true;
}

static bool on_button(const Welcome *w, int x, int y)
{
    return x >= w->button_x && x < w->button_x + BUTTON_WIDTH &&
           y >= w->button_y && y < w->button_y + BUTTON_HEIGHT;
}

static void start_picker(Welcome *w, const char *gtk)
{
    int result[2];
    w->picker_failed = true;
    if (pipe2(result, O_CLOEXEC) == -1) {
        perror("Cannot open the model chooser pipe");
        return;
    }
    const pid_t launcher = getpid();
    const pid_t child = fork();
    if (child == 0) {
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) == -1 || getppid() != launcher ||
            fcntl(result[1], F_SETFD, 0) == -1) {
            _exit(1);
        }
        char window[32], fd[16];
        snprintf(window, sizeof(window), "%lu", (unsigned long)w->window);
        snprintf(fd, sizeof(fd), "%d", result[1]);
        execl(gtk, gtk, "--pick-for", window, fd, (char *)NULL);
        perror(gtk);
        _exit(1);
    }
    close(result[1]);
    if (child == -1) {
        perror("Cannot start the model chooser");
        close(result[0]);
        return;
    }
    w->picker = child;
    w->result_fd = result[0];
    w->picker_failed = false;
}

static bool reap_picker(Welcome *w)
{
    int status;
    pid_t waited;
    do {
        waited = waitpid(w->picker, &status, 0);
    } while (waited == -1 && errno == EINTR);
    w->picker = 0;
    return waited > 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static void read_model(Welcome *w, const char *gtk)
{
    char path[PATH_MAX];
    w->picker_failed = !reap_picker(w);
    if (!w->picker_failed) {
        ssize_t length;
        do {
            length = read(w->result_fd, path, sizeof(path) - 1);
        } while (length == -1 && errno == EINTR);
        if (length > 0) {
            path[length] = '\0';
            execl(gtk, gtk, "--model", path, (char *)NULL);
            perror(gtk);
        }
        w->picker_failed = length != 0;
    }
    close(w->result_fd);
    w->result_fd = -1;
    draw(w);
}

static bool activates_button(Welcome *w, const xcb_key_press_event_t *event)
{
    if (event->state & (XCB_MOD_MASK_CONTROL | XCB_MOD_MASK_1 | XCB_MOD_MASK_4)) {
        return false;
    }
    xcb_get_keyboard_mapping_reply_t *reply = xcb_get_keyboard_mapping_reply(w->connection,
        xcb_get_keyboard_mapping(w->connection, event->detail, 1), NULL);
    const xcb_keysym_t key = reply && reply->keysyms_per_keycode ?
                           xcb_get_keyboard_mapping_keysyms(reply)[0] : XCB_NO_SYMBOL;
    free(reply);
    return key == XK_Return || key == XK_KP_Enter || key == XK_space;
}

static bool handle_event(Welcome *w, const xcb_generic_event_t *event, const char *gtk)
{
    bool open = false;
    const uint8_t type = event->response_type & 0x7f;
    switch (type) {
    case XCB_CLIENT_MESSAGE: {
        const xcb_client_message_event_t *message = (const void *)event;
        return message->type != w->protocols || message->format != 32 ||
               message->data.data32[0] != w->close_window;
    }
    case XCB_DESTROY_NOTIFY:
        return false;
    case XCB_CONFIGURE_NOTIFY: {
        const xcb_configure_notify_event_t *configure = (const void *)event;
        w->width = configure->width;
        w->height = configure->height;
        break;
    }
    case XCB_EXPOSE:
        if (((const xcb_expose_event_t *)event)->count) {
            return true;
        }
        break;
    case XCB_FOCUS_IN:
    case XCB_FOCUS_OUT:
        w->focused = type == XCB_FOCUS_IN;
        w->pressed = false;
        break;
    case XCB_MOTION_NOTIFY: {
        const xcb_motion_notify_event_t *motion = (const void *)event;
        const bool hover = on_button(w, motion->event_x, motion->event_y);
        if (hover == w->hover) {
            return true;
        }
        w->hover = hover;
        break;
    }
    case XCB_LEAVE_NOTIFY:
        w->hover = false;
        break;
    case XCB_BUTTON_PRESS: {
        const xcb_button_press_event_t *button = (const void *)event;
        w->pressed = button->detail == XCB_BUTTON_INDEX_1 &&
                     on_button(w, button->event_x, button->event_y);
        return true;
    }
    case XCB_BUTTON_RELEASE: {
        const xcb_button_release_event_t *button = (const void *)event;
        open = w->pressed && button->detail == XCB_BUTTON_INDEX_1 &&
               on_button(w, button->event_x, button->event_y);
        w->pressed = false;
        break;
    }
    case XCB_KEY_PRESS:
        open = activates_button(w, (const void *)event);
        if (!open) {
            return true;
        }
        break;
    default:
        return true;
    }
    if (open && !w->picker) {
        if (w->default_model) {
            execl(gtk, gtk, "--model", w->default_model, (char *)NULL);
            perror(gtk);
            w->default_model = NULL;
        }
        start_picker(w, gtk);
    }
    draw(w);
    return true;
}

static const xcb_charinfo_t *font_glyph(const xcb_query_font_reply_t *font, uint16_t glyph)
{
    const unsigned int row = glyph >> 8;
    const unsigned int column = glyph & 255;
    if (row < font->min_byte1 || row > font->max_byte1 ||
        column < font->min_char_or_byte2 || column > font->max_char_or_byte2) {
        return NULL;
    }
    const size_t columns = font->max_char_or_byte2 - font->min_char_or_byte2 + 1;
    const size_t index = (row - font->min_byte1) * columns + column - font->min_char_or_byte2;
    if (index >= font->char_infos_len) {
        return NULL;
    }
    const xcb_charinfo_t *info = &xcb_query_font_char_infos(font)[index];
    const xcb_charinfo_t missing = { 0 };
    return font->all_chars_exist || memcmp(info, &missing, sizeof(missing)) != 0 ? info : NULL;
}

static bool load_font(xcb_connection_t *connection, Font *font, const char *name)
{
    const xcb_font_t id = xcb_generate_id(connection);
    xcb_generic_error_t *error = xcb_request_check(connection,
        xcb_open_font_checked(connection, id, strlen(name), name));
    if (error) {
        free(error);
        return false;
    }
    xcb_query_font_reply_t *reply = xcb_query_font_reply(connection, xcb_query_font(connection, id), NULL);
    if (!reply) {
        xcb_close_font(connection, id);
        return false;
    }
    const xcb_charinfo_t *fallback = reply->char_infos_len ?
        font_glyph(reply, reply->default_char) : &reply->min_bounds;
    for (size_t i = 0; i < sizeof(font->widths) / sizeof(font->widths[0]); ++i) {
        const xcb_charinfo_t *info = font_glyph(reply, i);
        if (!info) {
            info = fallback;
        }
        font->widths[i] = info ? info->character_width : 0;
    }
    font->id = id;
    free(reply);
    return true;
}

static void allocate_colors(Welcome *w, const xcb_screen_t *screen)
{
    const unsigned int rgb[] = {
        0x101010, 0x1b1d20, 0x373b42, 0xf1f2f4, 0xc0c2c6, 0x234778, 0x2c548b, 0x8db5e9, 0xf0aa9d,
    };
    xcb_alloc_color_cookie_t pending[ERROR + 1];
    for (size_t i = 0; i < sizeof(rgb) / sizeof(rgb[0]); ++i) {
        pending[i] = xcb_alloc_color(w->connection, screen->default_colormap,
            ((rgb[i] >> 16) & 255) * 257, ((rgb[i] >> 8) & 255) * 257, (rgb[i] & 255) * 257);
    }
    for (size_t i = 0; i < sizeof(rgb) / sizeof(rgb[0]); ++i) {
        xcb_alloc_color_reply_t *reply = xcb_alloc_color_reply(w->connection, pending[i], NULL);
        w->colors[i] = reply ? reply->pixel : i < TEXT ? screen->black_pixel : screen->white_pixel;
        free(reply);
    }
}

static bool configure_window(Welcome *w, const xcb_screen_t *screen)
{
    xcb_connection_t *connection = w->connection;
    const uint32_t event_mask = XCB_EVENT_MASK_EXPOSURE | XCB_EVENT_MASK_STRUCTURE_NOTIFY |
        XCB_EVENT_MASK_FOCUS_CHANGE | XCB_EVENT_MASK_KEY_PRESS | XCB_EVENT_MASK_BUTTON_PRESS |
        XCB_EVENT_MASK_BUTTON_RELEASE | XCB_EVENT_MASK_POINTER_MOTION | XCB_EVENT_MASK_LEAVE_WINDOW;
    const uint32_t values[] = { w->colors[BACKGROUND], event_mask };
    w->window = xcb_generate_id(connection);
    xcb_create_window(connection, XCB_COPY_FROM_PARENT, w->window, screen->root,
        0, 0, w->width, w->height, 0, XCB_WINDOW_CLASS_INPUT_OUTPUT, screen->root_visual,
        XCB_CW_BACK_PIXEL | XCB_CW_EVENT_MASK, values);
    w->gc = xcb_generate_id(connection);
    xcb_create_gc(connection, w->gc, w->window, 0, NULL);

    const char title[] = "Mini Inference";
    xcb_change_property(connection, XCB_PROP_MODE_REPLACE, w->window,
        XCB_ATOM_WM_NAME, XCB_ATOM_STRING, 8, sizeof(title) - 1, title);
    const char identity[] = "mini-inference\0Mini-inference";
    xcb_change_property(connection, XCB_PROP_MODE_REPLACE, w->window,
        XCB_ATOM_WM_CLASS, XCB_ATOM_STRING, 8, sizeof(identity), identity);
    const uint32_t pid = getpid();
    const xcb_atom_t pid_atom = intern_atom(connection, "_NET_WM_PID", false);
    w->protocols = intern_atom(connection, "WM_PROTOCOLS", false);
    w->close_window = intern_atom(connection, "WM_DELETE_WINDOW", false);
    if (!pid_atom || !w->protocols || !w->close_window) {
        return false;
    }
    xcb_change_property(connection, XCB_PROP_MODE_REPLACE, w->window,
        pid_atom, XCB_ATOM_CARDINAL, 32, 1, &pid);
    // ICCCM WM_SIZE_HINTS uses 18 words, with flags, minimum width and minimum height at 0, 5 and 6.
    const uint32_t size[18] = { [0] = 1 << 4, [5] = 340, [6] = 256 };
    xcb_change_property(connection, XCB_PROP_MODE_REPLACE, w->window,
        XCB_ATOM_WM_NORMAL_HINTS, XCB_ATOM_WM_SIZE_HINTS, 32, sizeof(size) / sizeof(size[0]), size);
    xcb_change_property(connection, XCB_PROP_MODE_REPLACE, w->window,
        w->protocols, XCB_ATOM_ATOM, 32, 1, &w->close_window);
    xcb_generic_error_t *error = xcb_request_check(connection, xcb_map_window_checked(connection, w->window));
    const bool mapped = !error && !xcb_connection_has_error(connection);
    free(error);
    return mapped;
}

static int show_welcome(xcb_connection_t *connection, const xcb_screen_t *screen, const char *gtk)
{
    Welcome w = {
        .connection = connection, .width = 800, .height = 560, .result_fd = -1,
        .default_model = mini_default_model(),
    };
    if (!load_font(connection, &w.text, "-*-helvetica-medium-r-normal--14-*-*-*-*-*-iso8859-1") &&
        !load_font(connection, &w.text, "fixed")) {
        return 1;
    }
    if (!load_font(connection, &w.title, "-*-helvetica-bold-r-normal--24-*-*-*-*-*-iso8859-1") &&
        !load_font(connection, &w.title, "10x20")) {
        w.title = w.text;
    }

    allocate_colors(&w, screen);
    if (!configure_window(&w, screen)) {
        return 1;
    }
    update_resources(&w, 0, 0);

    int64_t last_wall = microseconds(CLOCK_MONOTONIC);
    int64_t last_cpu = microseconds(CLOCK_PROCESS_CPUTIME_ID);
    bool running = true;
    while (running) {
        xcb_generic_event_t *event;
        while (running && (event = xcb_poll_for_event(connection))) {
            running = handle_event(&w, event, gtk);
            free(event);
        }
        if (!running || xcb_connection_has_error(connection)) {
            break;
        }
        const int64_t wall = microseconds(CLOCK_MONOTONIC);
        if (wall - last_wall >= 1000000) {
            const int64_t cpu = microseconds(CLOCK_PROCESS_CPUTIME_ID);
            if (update_resources(&w, wall - last_wall, cpu - last_cpu)) {
                draw_footer(&w);
            }
            last_wall = wall;
            last_cpu = cpu;
        }
        xcb_flush(connection);
        struct pollfd fds[] = {
            { .fd = xcb_get_file_descriptor(connection), .events = POLLIN },
            { .fd = w.result_fd, .events = POLLIN },
        };
        const int timeout = (int)((1000000 - (wall - last_wall) + 999) / 1000);
        const int ready = poll(fds, 2, timeout);
        if (ready < 0 && errno != EINTR) {
            break;
        }
        if (ready > 0 && fds[1].revents) {
            read_model(&w, gtk);
        }
    }
    if (w.picker) {
        kill(w.picker, SIGTERM);
        reap_picker(&w);
        close(w.result_fd);
    }
    return 0;
}

int main(int argc, char **argv)
{
    if (argc != 1) {
        fprintf(stderr, "Usage: %s\n", argv[0]);
        return 2;
    }
    char gtk[PATH_MAX];
    if (!gtk_executable(gtk) || access(gtk, X_OK) == -1) {
        fputs("Cannot find mini-inference-gtk beside the executable.\n", stderr);
        return 1;
    }
    if (!prefer_gtk()) {
        int screen_index;
        xcb_connection_t *connection = xcb_connect(NULL, &screen_index);
        int status = 1;
        if (!xcb_connection_has_error(connection) &&
            fcntl(xcb_get_file_descriptor(connection), F_SETFD, FD_CLOEXEC) != -1) {
            xcb_screen_iterator_t screen = xcb_setup_roots_iterator(xcb_get_setup(connection));
            for (int i = 0; i < screen_index && screen.rem; ++i) {
                xcb_screen_next(&screen);
            }
            if (screen.rem && !accessibility_requires_gtk(connection, screen.data->root, gtk)) {
                status = show_welcome(connection, screen.data, gtk);
            }
        }
        xcb_disconnect(connection);
        if (status == 0) {
            return 0;
        }
    }
    execl(gtk, gtk, (char *)NULL);
    perror(gtk);
    return 1;
}
