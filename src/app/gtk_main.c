#include "gui.h"
#include "options.h"

#include <glib.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv)
{
    // Give the launcher, file chooser, and chat the same desktop identity.
    g_set_prgname("mini-inference");
    const char *path = NULL;
#ifdef MINI_X11_WELCOME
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
        .context = DEFAULT_CONTEXT,
        .max_tokens = DEFAULT_MAX_TOKENS,
        .seed = UINT32_MAX,
    };
    return mini_gui(&options, path);
}
