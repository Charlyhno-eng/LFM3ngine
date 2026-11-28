#include "markdown.h"

#include <cmark.h>

static void render(WINDOW *view, cmark_node *node, unsigned depth);

static void children(WINDOW *view, cmark_node *node, const char *separator, unsigned depth)
{
    for (cmark_node *child = cmark_node_first_child(node); child; child = cmark_node_next(child)) {
        if (separator && cmark_node_previous(child)) {
            waddstr(view, separator);
        }
        render(view, child, depth);
    }
}

static void render(WINDOW *view, cmark_node *node, unsigned depth)
{
    const attr_t previous = getattrs(view);
    switch (cmark_node_get_type(node)) {
    case CMARK_NODE_DOCUMENT:
        children(view, node, "\n\n", depth);
        return;
    case CMARK_NODE_LIST: {
        int number = cmark_node_get_list_start(node);
        const char *separator = cmark_node_get_list_tight(node) ? "\n" : "\n\n";
        for (cmark_node *item = cmark_node_first_child(node); item; item = cmark_node_next(item)) {
            if (cmark_node_previous(item)) {
                waddstr(view, separator);
            }
            for (unsigned i = 0; i < depth; ++i) {
                waddstr(view, "  ");
            }
            if (cmark_node_get_list_type(node) == CMARK_ORDERED_LIST) {
                wprintw(view, "%d. ", number++);
            } else {
                waddstr(view, "- ");
            }
            children(view, item, separator, depth + 1);
        }
        return;
    }
    case CMARK_NODE_BLOCK_QUOTE:
        wattron(view, A_ITALIC);
        waddstr(view, "│ ");
        children(view, node, "\n\n│ ", depth);
        break;
    case CMARK_NODE_THEMATIC_BREAK:
        waddstr(view, "────────");
        return;
    case CMARK_NODE_LINEBREAK:
        waddch(view, '\n');
        return;
    case CMARK_NODE_SOFTBREAK:
        waddch(view, ' ');
        return;
    case CMARK_NODE_CODE_BLOCK:
    case CMARK_NODE_CODE:
        wattron(view, A_REVERSE);
        waddstr(view, cmark_node_get_literal(node));
        break;
    case CMARK_NODE_TEXT:
    case CMARK_NODE_HTML_BLOCK:
    case CMARK_NODE_HTML_INLINE:
        waddstr(view, cmark_node_get_literal(node));
        return;
    case CMARK_NODE_HEADING:
    case CMARK_NODE_STRONG:
        wattron(view, A_BOLD);
        children(view, node, NULL, depth);
        break;
    case CMARK_NODE_EMPH:
        wattron(view, A_ITALIC);
        children(view, node, NULL, depth);
        break;
    case CMARK_NODE_LINK:
        wattron(view, A_UNDERLINE);
        children(view, node, NULL, depth);
        break;
    default:
        children(view, node, NULL, depth);
        return;
    }
    wattrset(view, previous);
}

void mini_markdown_render(WINDOW *view, const char *text, size_t length)
{
    if (length) {
        cmark_node *document = cmark_parse_document(text, length, CMARK_OPT_VALIDATE_UTF8);
        render(view, document, 0);
        cmark_node_free(document);
    }
}
