#define _GNU_SOURCE
#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>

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
    Display *display;
    Window window;
    GC gc;
    XFontStruct *title;
    XFontStruct *text;
    unsigned long colors[ERROR + 1];
    int width, height;
    int button_x, button_y;
    bool focused, hover, pressed, picker_failed;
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

static bool has_accessibility_bus(Display *display)
{
    const Atom property = XInternAtom(display, "AT_SPI_BUS", True);
    if (property == None) {
        return false;
    }
    Atom type;
    int format;
    unsigned long count, bytes;
    unsigned char *value = NULL;
    const int status = XGetWindowProperty(display, DefaultRootWindow(display), property, 0, 0, False,
        AnyPropertyType, &type, &format, &count, &bytes, &value);
    if (value) {
        XFree(value);
    }
    return status == Success && bytes > 0;
}

static bool accessibility_requires_gtk(Display *display, const char *gtk)
{
    if (!has_accessibility_bus(display)) {
        return false;
    }

    // Keep the session bus libraries in a short-lived child.
    const pid_t child = fork();
    if (child == 0) {
        close(ConnectionNumber(display));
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
    XSetForeground(w->display, w->gc, w->colors[color]);
    if (radius) {
        const int diameter = 2 * radius;
        XArc corners[] = {
            { x, y, diameter, diameter, 90 * 64, 90 * 64 },
            { x + width - diameter, y, diameter, diameter, 0, 90 * 64 },
            { x, y + height - diameter, diameter, diameter, 180 * 64, 90 * 64 },
            { x + width - diameter, y + height - diameter, diameter, diameter, 270 * 64, 90 * 64 },
        };
        XFillArcs(w->display, w->window, w->gc, corners, 4);
        XFillRectangle(w->display, w->window, w->gc, x + radius, y, width - diameter, height);
    }
    XFillRectangle(w->display, w->window, w->gc, x, y + radius, width, height - 2 * radius);
}

static void label(Welcome *w, XFontStruct *font, int center, int baseline,
                  const char *value, enum Color color)
{
    const int length = (int)strlen(value);
    const int x = center - XTextWidth(font, value, length) / 2;
    XSetFont(w->display, w->gc, font->fid);
    XSetForeground(w->display, w->gc, w->colors[color]);
    XDrawString(w->display, w->window, w->gc, x, baseline, value, length);
}

static void draw_footer(Welcome *w)
{
    const int width = XTextWidth(w->text, w->resources, (int)strlen(w->resources));
    fill(w, 0, w->height - 34, w->width, 34, 0, BACKGROUND);
    label(w, w->text, w->width - 16 - width / 2, w->height - 16, w->resources, MUTED);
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
    label(w, w->title, center, y + 51, "No model loaded", TEXT);
    label(w, w->text, center, y + 78, "Load a local model to start a conversation.", MUTED);
    fill(w, w->button_x, w->button_y, BUTTON_WIDTH, BUTTON_HEIGHT, 8,
         w->focused && !w->picker ? FOCUS : BORDER);
    fill(w, w->button_x + 1, w->button_y + 1, BUTTON_WIDTH - 2, BUTTON_HEIGHT - 2, 7,
         w->picker ? CARD : w->hover ? HOVER : BUTTON);
    label(w, w->text, center, w->button_y + 27,
          w->picker ? "Selecting a model..." : "Choose a GGUF model", TEXT);
    if (w->picker_failed) {
        label(w, w->text, center, y + 170, "Could not open the model chooser. Try again.", ERROR);
    }
    draw_footer(w);
}

static int64_t microseconds(clockid_t clock)
{
    struct timespec t;
    return clock_gettime(clock, &t) == 0 ? (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000 : 0;
}

static void update_resources(Welcome *w, int64_t elapsed, int64_t cpu_time)
{
    unsigned long rss = 0;
    FILE *maps = fopen("/proc/self/smaps_rollup", "r");
    if (maps) {
        char header[256];
        if (fgets(header, sizeof(header), maps) && fscanf(maps, "Rss: %lu", &rss) != 1) {
            rss = 0;
        }
        fclose(maps);
    }
    char ram[32] = "RAM --";
    if (rss) {
        snprintf(ram, sizeof(ram), "RAM %.1f MiB", rss / 1024.0);
    }
    if (elapsed > 0) {
        snprintf(w->resources, sizeof(w->resources), "%s   CPU %.0f%%", ram, 100.0 * cpu_time / elapsed);
    } else {
        snprintf(w->resources, sizeof(w->resources), "%s", ram);
    }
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
        snprintf(window, sizeof(window), "%lu", w->window);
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

static bool handle_event(Welcome *w, XEvent *event, Atom protocols, Atom close_window, const char *gtk)
{
    bool open = false;
    switch (event->type) {
    case ClientMessage:
        return event->xclient.message_type != protocols || event->xclient.format != 32 ||
               (Atom)event->xclient.data.l[0] != close_window;
    case DestroyNotify:
        return false;
    case MappingNotify:
        XRefreshKeyboardMapping(&event->xmapping);
        return true;
    case ConfigureNotify:
        w->width = event->xconfigure.width;
        w->height = event->xconfigure.height;
        break;
    case Expose:
        if (event->xexpose.count) {
            return true;
        }
        break;
    case FocusIn:
    case FocusOut:
        w->focused = event->type == FocusIn;
        w->pressed = false;
        break;
    case MotionNotify: {
        const bool hover = on_button(w, event->xmotion.x, event->xmotion.y);
        if (hover == w->hover) {
            return true;
        }
        w->hover = hover;
        break;
    }
    case LeaveNotify:
        w->hover = false;
        break;
    case ButtonPress:
        w->pressed = event->xbutton.button == Button1 &&
                     on_button(w, event->xbutton.x, event->xbutton.y);
        return true;
    case ButtonRelease:
        open = w->pressed && event->xbutton.button == Button1 &&
               on_button(w, event->xbutton.x, event->xbutton.y);
        w->pressed = false;
        break;
    case KeyPress: {
        const KeySym key = XLookupKeysym(&event->xkey, 0);
        open = !(event->xkey.state & (ControlMask | Mod1Mask | Mod4Mask)) &&
               (key == XK_Return || key == XK_KP_Enter || key == XK_space);
        if (!open) {
            return true;
        }
        break;
    }
    default:
        return true;
    }
    if (open && !w->picker) {
        start_picker(w, gtk);
    }
    draw(w);
    return true;
}

static int show_welcome(Display *display, const char *gtk)
{
    Welcome w = { .display = display, .width = 800, .height = 560, .result_fd = -1 };
    w.title = XLoadQueryFont(display, "-*-helvetica-bold-r-normal--24-*-*-*-*-*-iso8859-1");
    w.text = XLoadQueryFont(display, "-*-helvetica-medium-r-normal--14-*-*-*-*-*-iso8859-1");
    if (!w.text) {
        w.text = XLoadQueryFont(display, "fixed");
    }
    if (!w.title) {
        w.title = XLoadQueryFont(display, "10x20");
    }
    if (!w.title) {
        w.title = w.text;
    }
    if (!w.text || fcntl(ConnectionNumber(display), F_SETFD, FD_CLOEXEC) == -1) {
        return 1;
    }

    const int screen = DefaultScreen(display);
    const Window root = RootWindow(display, screen);
    const unsigned int rgb[] = {
        0x101010, 0x1b1d20, 0x373b42, 0xf1f2f4, 0xc0c2c6, 0x234778, 0x2c548b, 0x8db5e9, 0xf0aa9d,
    };
    for (size_t i = 0; i < sizeof(rgb) / sizeof(rgb[0]); ++i) {
        XColor color = {
            .red = ((rgb[i] >> 16) & 255) * 257,
            .green = ((rgb[i] >> 8) & 255) * 257,
            .blue = (rgb[i] & 255) * 257,
        };
        w.colors[i] = XAllocColor(display, DefaultColormap(display, screen), &color) ?
                      color.pixel : i < TEXT ? BlackPixel(display, screen) : WhitePixel(display, screen);
    }
    w.window = XCreateSimpleWindow(display, root, 0, 0, w.width, w.height, 0, 0, w.colors[BACKGROUND]);
    w.gc = XCreateGC(display, w.window, 0, NULL);
    XStoreName(display, w.window, "Mini Inference");
    XClassHint identity = { .res_name = "mini-inference", .res_class = "Mini-inference" };
    XSetClassHint(display, w.window, &identity);
    const unsigned long pid = (unsigned long)getpid();
    XChangeProperty(display, w.window, XInternAtom(display, "_NET_WM_PID", False),
                    XA_CARDINAL, 32, PropModeReplace, (const unsigned char *)&pid, 1);
    XSizeHints size = { .flags = PMinSize, .min_width = 340, .min_height = 256 };
    XSetWMNormalHints(display, w.window, &size);
    const Atom protocols = XInternAtom(display, "WM_PROTOCOLS", False);
    Atom close_window = XInternAtom(display, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(display, w.window, &close_window, 1);
    XSelectInput(display, w.window, ExposureMask | StructureNotifyMask | FocusChangeMask |
                 KeyPressMask | ButtonPressMask | ButtonReleaseMask | PointerMotionMask | LeaveWindowMask);
    XMapWindow(display, w.window);
    update_resources(&w, 0, 0);

    int64_t last_wall = microseconds(CLOCK_MONOTONIC);
    int64_t last_cpu = microseconds(CLOCK_PROCESS_CPUTIME_ID);
    bool running = true;
    while (running) {
        while (running && XPending(display)) {
            XEvent event;
            XNextEvent(display, &event);
            running = handle_event(&w, &event, protocols, close_window, gtk);
        }
        if (!running) {
            break;
        }
        const int64_t wall = microseconds(CLOCK_MONOTONIC);
        if (wall - last_wall >= 1000000) {
            const int64_t cpu = microseconds(CLOCK_PROCESS_CPUTIME_ID);
            update_resources(&w, wall - last_wall, cpu - last_cpu);
            last_wall = wall;
            last_cpu = cpu;
            draw_footer(&w);
        }
        XFlush(display);
        struct pollfd fds[] = {
            { .fd = ConnectionNumber(display), .events = POLLIN },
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
    if (w.title != w.text) {
        XFreeFont(display, w.title);
    }
    XFreeFont(display, w.text);
    XFreeGC(display, w.gc);
    XCloseDisplay(display);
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
    Display *display = prefer_gtk() ? NULL : XOpenDisplay(NULL);
    if (display && !accessibility_requires_gtk(display, gtk)) {
        if (show_welcome(display, gtk) == 0) {
            return 0;
        }
    }
    if (display) {
        XCloseDisplay(display);
    }
    execl(gtk, gtk, (char *)NULL);
    perror(gtk);
    return 1;
}
