#pragma once

#include <curses.h>
#include <stddef.h>

void mini_markdown_render(WINDOW *view, const char *text, size_t length);
