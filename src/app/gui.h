#pragma once

#include "engine.h"

int mini_gui(const MiniOptions *options, const char *initial_model);
#ifdef MINI_X11_WELCOME
int mini_pick_model(unsigned long parent, int result_fd);
#endif
