#include "markdown.h"

#include <cmark.h>
#include <string.h>

static const char *const heading_tags[] = {
    "md-h1", "md-h2", "md-h3", "md-h4", "md-h5", "md-h6",
};

void mini_markdown_create_tags(GtkTextBuffer *buffer)
{
    const double heading_scales[] = { 1.65, 1.45, 1.30, 1.17, 1.08, 1.00 };
    for (guint i = 0; i < G_N_ELEMENTS(heading_tags); ++i) {
        gtk_text_buffer_create_tag(buffer, heading_tags[i], "scale", heading_scales[i],
                                   "weight", PANGO_WEIGHT_BOLD, NULL);
    }
    gtk_text_buffer_create_tag(buffer, "md-strong", "weight", PANGO_WEIGHT_BOLD, NULL);
    gtk_text_buffer_create_tag(buffer, "md-emphasis", "style", PANGO_STYLE_ITALIC, NULL);
    gtk_text_buffer_create_tag(buffer, "md-quote", "left-margin", 18,
                               "accumulative-margin", TRUE, "foreground", "#c3d1e2", NULL);
    gtk_text_buffer_create_tag(buffer, "md-code", "family", "monospace",
                               "background", "#282c34", NULL);
    gtk_text_buffer_create_tag(buffer, "md-code-block", "family", "monospace",
                               "paragraph-background", "#282c34", "left-margin", 8,
                               "accumulative-margin", TRUE, NULL);
    gtk_text_buffer_create_tag(buffer, "md-link", "foreground", "#9dc1f1",
                               "underline", PANGO_UNDERLINE_SINGLE, NULL);
}

static void render_node(GtkTextBuffer *buffer, GtkTextIter *end, cmark_node *node, unsigned depth);

static void render_children(GtkTextBuffer *buffer, GtkTextIter *end, cmark_node *parent,
                            const char *separator, unsigned depth)
{
    for (cmark_node *node = cmark_node_first_child(parent); node; node = cmark_node_next(node)) {
        if (separator && cmark_node_previous(node)) {
            gtk_text_buffer_insert(buffer, end, separator, -1);
        }
        render_node(buffer, end, node, depth);
    }
}

static void render_list(GtkTextBuffer *buffer, GtkTextIter *end, cmark_node *list, unsigned depth)
{
    const char *separator = cmark_node_get_list_tight(list) ? "\n" : "\n\n";
    int number = cmark_node_get_list_start(list);
    for (cmark_node *item = cmark_node_first_child(list); item; item = cmark_node_next(item)) {
        if (cmark_node_previous(item)) {
            gtk_text_buffer_insert(buffer, end, separator, -1);
        }
        for (unsigned i = 0; i < depth; ++i) {
            gtk_text_buffer_insert(buffer, end, "    ", 4);
        }
        if (cmark_node_get_list_type(list) == CMARK_ORDERED_LIST) {
            char label[24];
            g_snprintf(label, sizeof(label), "%d. ", number++);
            gtk_text_buffer_insert(buffer, end, label, -1);
        } else {
            gtk_text_buffer_insert(buffer, end, "• ", -1);
        }
        render_children(buffer, end, item, separator, depth + 1);
    }
}

static void render_node(GtkTextBuffer *buffer, GtkTextIter *end, cmark_node *node, unsigned depth)
{
    const int offset = gtk_text_iter_get_offset(end);
    const char *tag = NULL;
    switch (cmark_node_get_type(node)) {
    case CMARK_NODE_DOCUMENT:
        render_children(buffer, end, node, "\n\n", depth);
        return;
    case CMARK_NODE_BLOCK_QUOTE:
        render_children(buffer, end, node, "\n\n", depth);
        tag = "md-quote";
        break;
    case CMARK_NODE_LIST:
        render_list(buffer, end, node, depth);
        return;
    case CMARK_NODE_THEMATIC_BREAK:
        gtk_text_buffer_insert(buffer, end, "────────", -1);
        return;
    case CMARK_NODE_CODE_BLOCK: {
        const char *literal = cmark_node_get_literal(node);
        gsize length = strlen(literal);
        if (length && literal[length - 1] == '\n') {
            --length;
        }
        gtk_text_buffer_insert(buffer, end, literal, (gint)length);
        tag = "md-code-block";
        break;
    }
    case CMARK_NODE_TEXT:
    case CMARK_NODE_HTML_INLINE:
    case CMARK_NODE_HTML_BLOCK:
        gtk_text_buffer_insert(buffer, end, cmark_node_get_literal(node), -1);
        return;
    case CMARK_NODE_SOFTBREAK:
        gtk_text_buffer_insert(buffer, end, " ", 1);
        return;
    case CMARK_NODE_LINEBREAK:
        gtk_text_buffer_insert(buffer, end, "\n", 1);
        return;
    case CMARK_NODE_CODE:
        gtk_text_buffer_insert(buffer, end, cmark_node_get_literal(node), -1);
        tag = "md-code";
        break;
    case CMARK_NODE_HEADING:
        tag = heading_tags[cmark_node_get_heading_level(node) - 1];
        render_children(buffer, end, node, NULL, depth);
        break;
    case CMARK_NODE_STRONG:
        tag = "md-strong";
        render_children(buffer, end, node, NULL, depth);
        break;
    case CMARK_NODE_EMPH:
        tag = "md-emphasis";
        render_children(buffer, end, node, NULL, depth);
        break;
    case CMARK_NODE_LINK:
        tag = "md-link";
        render_children(buffer, end, node, NULL, depth);
        break;
    default:
        render_children(buffer, end, node, NULL, depth);
        return;
    }

    GtkTextIter start;
    gtk_text_buffer_get_iter_at_offset(buffer, &start, offset);
    gtk_text_buffer_apply_tag_by_name(buffer, tag, &start, end);
}

static gboolean same_tags(const GtkTextIter *a, const GtkTextIter *b)
{
    GSList *tags_a = gtk_text_iter_get_tags(a);
    GSList *tags_b = gtk_text_iter_get_tags(b);
    const GSList *p = tags_a, *q = tags_b;
    while (p && q && p->data == q->data) {
        p = p->next;
        q = q->next;
    }
    const gboolean same = !p && !q;
    g_slist_free(tags_a);
    g_slist_free(tags_b);
    return same;
}

static int chars_until_tag_change(const GtkTextIter *iter)
{
    GtkTextIter next = *iter;
    gtk_text_iter_forward_to_tag_toggle(&next, NULL);
    return gtk_text_iter_get_offset(&next) - gtk_text_iter_get_offset(iter);
}

static void skip_matching_prefix(GtkTextIter *current, GtkTextIter *rendered)
{
    while (!gtk_text_iter_is_end(current) && !gtk_text_iter_is_end(rendered) && same_tags(current, rendered)) {
        const int count = MIN(chars_until_tag_change(current), chars_until_tag_change(rendered));
        for (int i = 0; i < count; ++i) {
            if (gtk_text_iter_get_char(current) != gtk_text_iter_get_char(rendered)) {
                return;
            }
            gtk_text_iter_forward_char(current);
            gtk_text_iter_forward_char(rendered);
        }
    }
}

void mini_markdown_update(GtkTextBuffer *buffer, GtkTextMark *start, GtkTextBuffer *scratch,
                          const char *text, gsize length)
{
    gtk_text_buffer_set_text(scratch, "", 0);
    GtkTextIter rendered, rendered_end;
    gtk_text_buffer_get_end_iter(scratch, &rendered_end);
    cmark_node *document = cmark_parse_document(text, length, CMARK_OPT_DEFAULT);
    render_node(scratch, &rendered_end, document, 0);
    cmark_node_free(document);

    // A later token can change earlier formatting. Keep the shared prefix in
    // place so streaming preserves selections and the scroll position there.
    GtkTextIter current, current_end;
    gtk_text_buffer_get_iter_at_mark(buffer, &current, start);
    gtk_text_buffer_get_start_iter(scratch, &rendered);
    skip_matching_prefix(&current, &rendered);
    gtk_text_buffer_get_end_iter(buffer, &current_end);
    if (!gtk_text_iter_equal(&current, &current_end)) {
        gtk_text_buffer_delete(buffer, &current, &current_end);
    }
    if (!gtk_text_iter_equal(&rendered, &rendered_end)) {
        gtk_text_buffer_insert_range(buffer, &current, &rendered, &rendered_end);
    }
}
