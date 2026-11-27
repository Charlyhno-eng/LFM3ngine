#include "gui.h"
#include "options.h"

#include <glib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef MINI_X11_WELCOME
#include <gio/gio.h>
#include <unistd.h>

static gboolean accessibility_inactive(void)
{
    // Bound startup even if the session bus does not respond to connection setup.
    alarm(2);
    GDBusConnection *bus = g_bus_get_sync(G_BUS_TYPE_SESSION, NULL, NULL);
    if (!bus) {
        return FALSE;
    }
    GVariant *reply = g_dbus_connection_call_sync(bus, "org.a11y.Bus", "/org/a11y/bus",
        "org.freedesktop.DBus.Properties", "GetAll", g_variant_new("(s)", "org.a11y.Status"),
        G_VARIANT_TYPE("(a{sv})"), G_DBUS_CALL_FLAGS_NO_AUTO_START, 500, NULL, NULL);
    g_object_unref(bus);
    if (!reply) {
        return FALSE;
    }

    GVariant *properties = g_variant_get_child_value(reply, 0);
    gboolean enabled, screen_reader;
    const gboolean inactive = g_variant_lookup(properties, "IsEnabled", "b", &enabled) &&
        g_variant_lookup(properties, "ScreenReaderEnabled", "b", &screen_reader) &&
        !enabled && !screen_reader;
    g_variant_unref(properties);
    g_variant_unref(reply);
    return inactive;
}
#endif

int main(int argc, char **argv)
{
    // Give the launcher, file chooser, and chat the same desktop identity.
    g_set_prgname("mini-inference");
    const char *path = NULL;
#ifdef MINI_X11_WELCOME
    if (argc == 2 && strcmp(argv[1], "--accessibility-inactive") == 0) {
        return accessibility_inactive() ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc == 4 && strcmp(argv[1], "--pick-for") == 0) {
        return mini_pick_model(strtoul(argv[2], NULL, 10), atoi(argv[3]));
    }
    if (argc == 3 && strcmp(argv[1], "--model") == 0) {
        path = argv[2];
    }
#endif
    if (argc != 1 && !path) {
        fprintf(stderr, "Usage: %s\n", argv[0]);
        return 2;
    }

    const MiniOptions options = {
        .context = mini_default_context(),
        .max_tokens = DEFAULT_MAX_TOKENS,
        .seed = UINT32_MAX,
    };
    return mini_gui(&options, path);
}
