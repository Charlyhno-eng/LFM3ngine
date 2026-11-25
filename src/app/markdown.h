#ifndef MINI_MARKDOWN_H
#define MINI_MARKDOWN_H

#include <gtk/gtk.h>

void mini_markdown_create_tags(GtkTextBuffer *buffer);
void mini_markdown_update(GtkTextBuffer *buffer, GtkTextMark *start, GtkTextBuffer *scratch,
                          const char *text, gsize length);

#endif
