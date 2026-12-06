#include <asm/signal.h>
#include <asm/termios.h>
#include <asm/unistd.h>
#include <linux/errno.h>
#include <linux/limits.h>
#include <linux/poll.h>
#include <linux/signalfd.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// The welcome screen links no libc. Use the Linux syscall ABI on supported CPUs.
static inline long call(long number, long a, long b, long c, long d)
{
#if defined(__x86_64__)
    register long arg4 __asm__("r10") = d;
    __asm__ volatile ("syscall" : "+a"(number) : "D"(a), "S"(b), "d"(c), "r"(arg4)
                      : "rcx", "r11", "memory");
    return number;
#elif defined(__aarch64__)
    register long result __asm__("x0") = a;
    register long arg2 __asm__("x1") = b;
    register long arg3 __asm__("x2") = c;
    register long arg4 __asm__("x3") = d;
    register long syscall_number __asm__("x8") = number;
    __asm__ volatile ("svc #0" : "+r"(result)
                      : "r"(arg2), "r"(arg3), "r"(arg4), "r"(syscall_number) : "memory", "cc");
    return result;
#endif
}

static bool write_all(int fd, const char *bytes, size_t length)
{
    while (length) {
        const long written = call(__NR_write, fd, (long)bytes, (long)length, 0);
        if (written == -EINTR) {
            continue;
        }
        if (written <= 0) {
            return false;
        }
        bytes += written;
        length -= (size_t)written;
    }
    return true;
}

static bool starts_with(const char *text, const char *prefix)
{
    while (*prefix) {
        if (*text++ != *prefix++) {
            return false;
        }
    }
    return true;
}

typedef enum { OPEN_CHAT, INLINE_WELCOME, ALTERNATE_SCREEN } WelcomeMode;

static WelcomeMode welcome_mode(char **env)
{
    for (; *env; ++env) {
        if (starts_with(*env, "TERM=")) {
            const char *term = *env + sizeof("TERM=") - 1;
            // These terminal families support the same alternate-screen sequence.
            if (starts_with(term, "xterm") || starts_with(term, "screen") ||
                    starts_with(term, "tmux") || starts_with(term, "rxvt-unicode") ||
                    starts_with(term, "alacritty") || starts_with(term, "foot")) {
                return ALTERNATE_SCREEN;
            }
            if (starts_with(term, "linux")) {
                return INLINE_WELCOME;
            }
            break;
        }
    }
    return OPEN_CHAT;
}

static bool paint_welcome(WelcomeMode mode, unsigned rows, unsigned columns)
{
    char screen[192];
    char *end = screen;
    static const char lines[][40] = {
        "\033[H\033[2J", "LFM3ngine", "Ask a question",
        "/model <path> opens a GGUF file.", "/help  /model  /status  Ctrl+C Exit", "> ",
    };
    const bool small = columns < 4 || (mode == ALTERNATE_SCREEN && rows < 6);
    for (size_t i = mode == ALTERNATE_SCREEN ? 0 : 1;
            i < sizeof(lines) / sizeof(lines[0]); ++i) {
        const char *line = small && i == 1 ? "Resize the terminal" : lines[i];
        unsigned width = i == 0 ? 8 : columns - 1;
        while (*line && width) {
            *end++ = *line++;
            --width;
        }
        if (i && (small || i == 5)) {
            break;
        }
        if (i) {
            *end++ = '\r';
            *end++ = '\n';
        }
    }
    return write_all(1, screen, (size_t)(end - screen));
}

enum { START_CHAT = -1 };
#define SIGNAL_BIT(signum) (UINT64_C(1) << ((signum) - 1))

static int wait_for_input(int signals, WelcomeMode mode, struct winsize size)
{
    struct pollfd fds[] = {{.fd = 0, .events = POLLIN}, {.fd = signals, .events = POLLIN}};
    bool redraw = true;
    for (;;) {
        if (redraw && !paint_welcome(mode, size.ws_row ? size.ws_row : 24,
                                     size.ws_col ? size.ws_col : 80)) {
            return START_CHAT;
        }
        redraw = false;
        // With a null signal mask, ppoll ignores its sigset-size argument.
        const long ready = call(__NR_ppoll, (long)fds, 2, 0, 0);
        if (ready == -EINTR) {
            continue;
        }
        if (ready <= 0) {
            return START_CHAT;
        }
        if (fds[1].revents & POLLIN) {
            struct signalfd_siginfo event;
            if (call(__NR_read, signals, (long)&event, sizeof(event), 0) != sizeof(event)) {
                return START_CHAT;
            }
            if (event.ssi_signo == SIGWINCH) {
                if (fds[0].revents & POLLIN) {
                    return START_CHAT;
                }
                redraw = mode == ALTERNATE_SCREEN &&
                         call(__NR_ioctl, 1, TIOCGWINSZ, (long)&size, 0) == 0;
                continue;
            }
            return 128 + (int)event.ssi_signo;
        }
        if (fds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) {
            return 0;
        }
        // Leave the first key in the tty queue for the regular editor.
        return START_CHAT;
    }
}

static int await_key(WelcomeMode mode)
{
    static const char enter[] = "\033[?1049h";
    static const char leave[] = "\033[?1049l";
    const uint64_t watched = SIGNAL_BIT(SIGWINCH) | SIGNAL_BIT(SIGHUP) |
                             SIGNAL_BIT(SIGINT) | SIGNAL_BIT(SIGQUIT) |
                             SIGNAL_BIT(SIGTERM) | SIGNAL_BIT(SIGTSTP);
    uint64_t previous_mask;
    if (call(__NR_rt_sigprocmask, SIG_BLOCK, (long)&watched, (long)&previous_mask, sizeof(watched)) < 0) {
        return START_CHAT;
    }
    const uint64_t newly_blocked = watched & ~previous_mask;
    const int signals = (int)call(__NR_signalfd4, -1, (long)&newly_blocked, sizeof(watched), SFD_CLOEXEC);
    int status = START_CHAT;
    if (signals >= 0) {
        do {
            status = START_CHAT;
            struct termios original, input;
            struct winsize size;
            if (call(__NR_ioctl, 0, TCGETS, (long)&original, 0) < 0 ||
                    call(__NR_ioctl, 1, TIOCGWINSZ, (long)&size, 0) < 0) {
                break;
            }
            input = original;
            input.c_lflag &= ~(ICANON | ECHO | ECHONL | IEXTEN);
            input.c_iflag &= ~(ICRNL | IGNCR | INLCR | IXON | ISTRIP);
            input.c_cc[VMIN] = 1;
            input.c_cc[VTIME] = 0;
            if (call(__NR_ioctl, 0, TCSETS, (long)&input, 0) < 0) {
                break;
            }

            if (mode != ALTERNATE_SCREEN || write_all(1, enter, sizeof(enter) - 1)) {
                status = wait_for_input(signals, mode, size);
            }
            // Preserve input queued for the chat by restoring without a flush.
            call(__NR_ioctl, 0, TCSETS, (long)&original, 0);
            if (mode == ALTERNATE_SCREEN) {
                write_all(1, leave, sizeof(leave) - 1);
            }
            if (status != 128 + SIGTSTP) {
                break;
            }
            const uint64_t suspend = SIGNAL_BIT(SIGTSTP);
            call(__NR_rt_sigprocmask, SIG_UNBLOCK, (long)&suspend, 0, sizeof(suspend));
            const long pid = call(__NR_getpid, 0, 0, 0, 0);
            call(__NR_kill, pid, SIGTSTP, 0, 0);
            call(__NR_rt_sigprocmask, SIG_BLOCK, (long)&suspend, 0, sizeof(suspend));
        } while (true);
        call(__NR_close, signals, 0, 0, 0);
    }
    call(__NR_rt_sigprocmask, SIG_SETMASK, (long)&previous_mask, 0, sizeof(previous_mask));
    return status;
}

// Keep the path buffer off the stack until the chat is needed.
static __attribute__((noinline)) int exec_chat(char **argv, char **env)
{
    static const char companion[] = "LFM3ngine-chat";
    char path[PATH_MAX];
    long length = call(__NR_readlinkat, AT_FDCWD, (long)"/proc/self/exe", (long)path, sizeof(path));
    if (length > 0 && (size_t)length < sizeof(path)) {
        while (length && path[length - 1] != '/') {
            --length;
        }
        if (length && (size_t)length <= sizeof(path) - sizeof(companion)) {
            for (size_t i = 0; i < sizeof(companion); ++i) {
                path[length + i] = companion[i];
            }
            call(__NR_execve, (long)path, (long)argv, (long)env, 0);
        }
    }
    static const char error[] = "Cannot start LFM3ngine-chat beside LFM3ngine.\n";
    write_all(2, error, sizeof(error) - 1);
    return 127;
}

int mini_launch(long argc, char **argv, char **env)
{
    const WelcomeMode mode = argc == 1 ? welcome_mode(env) : OPEN_CHAT;
    if (mode != OPEN_CHAT) {
        const int status = await_key(mode);
        if (status != START_CHAT) {
            return status;
        }
    }
    return exec_chat(argv, env);
}
