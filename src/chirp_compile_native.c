/** @file chirp_compile_native.c
 * @brief Compile shared Chirp syntax into prepared native audio nodes. */
#include "chirp_runtime_internal.h"
#include "chirp_parser.h"
#include <string.h>
/* Native audio programs reuse the lexer/parser, but compile into owned native
 * nodes rather than legacy transform VM instructions. */
static chirp_status chirp_native_emit(chirp_program *p, chirp_context *context, chirp_node *n,
                                      chirp_error *e) {
    if (n->type == CHIRP_NODE_PIPELINE || n->type == CHIRP_NODE_PROG) {
        if (n->n_kw || !n->n_children) {
            chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, (size_t)n->line, (size_t)n->column,
                                "pipeline", NULL,
                                "pipeline requires operations and has no keyword arguments");
            return CHIRP_ERR_ARGUMENT;
        }
        for (int i = 0; i < n->n_children; ++i) {
            chirp_status status = chirp_native_emit(p, context, n->children[i], e);
            if (status != CHIRP_OK)
                return status;
        }
        return CHIRP_OK;
    }
    if (n->type != CHIRP_NODE_LIST || !n->sym) {
        chirp_runtime_error(
            e, CHIRP_ERR_UNSUPPORTED, (size_t)n->line, (size_t)n->column, NULL, NULL,
            "native programs require operator forms; legacy transform forms use chirp_compile");
        return CHIRP_ERR_UNSUPPORTED;
    }
    if (n->n_children) {
        chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, (size_t)n->line, (size_t)n->column, n->sym, NULL,
                            "native operators take keyword arguments only");
        return CHIRP_ERR_ARGUMENT;
    }
    chirp_compile_argument args[64];
    memset(args, 0, sizeof args);
    for (int i = 0; i < n->n_kw; ++i) {
        chirp_node *v = n->kw_values[i];
        args[i].name = n->kw_names[i];
        args[i].line = (size_t)v->line;
        args[i].column = (size_t)v->column;
        if (v->type == CHIRP_NODE_CONTROL) {
            args[i].type = CHIRP_VALUE_CONTROL;
            args[i].text = v->sym;
        } else if (v->type == CHIRP_NODE_STRING) {
            args[i].type = CHIRP_VALUE_STRING;
            args[i].text = v->sym;
        } else if (v->type == CHIRP_NODE_LITERAL && v->numeric) {
            args[i].type = CHIRP_VALUE_NUMBER;
            args[i].number = v->fvalue;
        } else {
            chirp_runtime_error(e, CHIRP_ERR_TYPE, (size_t)v->line, (size_t)v->column, n->sym,
                                n->kw_names[i],
                                "parameter requires a numeric literal, quoted string or @control");
            return CHIRP_ERR_TYPE;
        }
    }
    return chirp_runtime_append(p, context, n->sym, args, (size_t)n->n_kw, (size_t)n->line,
                                (size_t)n->column, e);
}
chirp_program *chirp_program_compile(chirp_context *context, const char *source,
                                     const chirp_program_config *config, chirp_error *e) {
    chirp_runtime_error(e, CHIRP_OK, 0, 0, NULL, NULL, NULL);
    if (!source) {
        chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, 0, 0, NULL, NULL, "source is NULL");
        return NULL;
    }
    chirp_program_config defaults = chirp_program_config_default();
    chirp_program *p = chirp_runtime_begin(context, config ? config : &defaults, e);
    if (!p)
        return NULL;
    chirp_lexer lex = chirp_lexer_new(source);
    lex.native_mode = 1;
    chirp_node *ast = chirp_parse_program(&lex);
    if (!ast) {
        chirp_runtime_error(e, lex.failed ? lex.failed : CHIRP_ERR_SYNTAX, (size_t)lex.error_line,
                            (size_t)lex.error_column, NULL, NULL, lex.error_message);
        chirp_program_destroy(p);
        return NULL;
    }
    chirp_status status = chirp_native_emit(p, context, ast, e);
    chirp_node_free(ast);
    if (status != CHIRP_OK || !chirp_program_node_count(p)) {
        chirp_program_destroy(p);
        return NULL;
    }
    return p;
}

