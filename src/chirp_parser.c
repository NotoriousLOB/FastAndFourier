/** @file chirp_parser.c
 * @brief Shared bounded Chirp lexer and AST parser; no transform dependency. */
#include "chirp_parser.h"
#include <limits.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#define CHIRP_MAX_SYMBOL 128
/* Token types for the lexer */
typedef enum {
    CHIRP_TOK_LPAREN,      /* ( */
    CHIRP_TOK_RPAREN,      /* ) */
    CHIRP_TOK_KEYWORD,     /* :size, :predict, etc. */
    CHIRP_TOK_SYMBOL,      /* fft, twiddle, gaussian, etc. */
    CHIRP_TOK_NUMBER,      /* 1024, 4, etc. */
    CHIRP_TOK_STRING,      /* "hello" */
    CHIRP_TOK_CONTROL,     /* @hz */
    CHIRP_TOK_EOF,         /* end of input */
    CHIRP_TOK_ERROR        /* lexical error */
} chirp_token_type;

/* Token structure */
typedef struct {
    chirp_token_type type;
    char *text;            /* Raw text */
    int value;             /* For integers */
    double fvalue;         /* For floats */
    int line;
    int col;
} chirp_token;

static chirp_token chirp_lexer_next(chirp_lexer *lex);
static chirp_node *chirp_parse_expr(chirp_lexer *lex);
/* Bounded, fail-closed lexer/parser shared by both Chirp compilers. */
static void chirp_parse_fail(chirp_lexer *lex, chirp_status code, const char *message) {
    if (!lex->failed) {
        lex->failed = code;
        lex->error_line = lex->line;
        lex->error_column = lex->col;
        snprintf(lex->error_message,sizeof lex->error_message,"Chirp %d:%d: %s",lex->line,lex->col,message);
    }
}
chirp_lexer chirp_lexer_new(const char *src) {
    chirp_lexer lex = {0};
    lex.src = src;
    lex.line = lex.col = 1;
    while (lex.len <= 1048576u && src[lex.len])
        ++lex.len;
    if (lex.len > 1048576u)
        chirp_parse_fail(&lex, CHIRP_ERR_LIMIT, "source exceeds 1 MiB");
    return lex;
}
static char chirp_lexer_peek(chirp_lexer *lex) {
    return lex->pos < lex->len ? lex->src[lex->pos] : '\0';
}
static char chirp_lexer_advance(chirp_lexer *lex) {
    char c = chirp_lexer_peek(lex);
    if (!c)
        return c;
    ++lex->pos;
    if (c == '\n') {
        ++lex->line;
        lex->col = 1;
    } else
        ++lex->col;
    return c;
}
static void chirp_lexer_skip_ws(chirp_lexer *lex) {
    for (;;) {
        unsigned char c = (unsigned char)chirp_lexer_peek(lex);
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
            chirp_lexer_advance(lex);
        else if (c == ';')
            while (chirp_lexer_peek(lex) && chirp_lexer_peek(lex) != '\n')
                chirp_lexer_advance(lex);
        else
            return;
    }
}
static char *chirp_token_copy(chirp_lexer *lex, const char *s, size_t n) {
    char *copy = malloc(n + 1);
    if (!copy) {
        chirp_parse_fail(lex, CHIRP_ERR_MEMORY, "token allocation failed");
        return NULL;
    }
    memcpy(copy, s, n);
    copy[n] = '\0';
    return copy;
}
static char *chirp_lexer_read_symbol(chirp_lexer *lex, int *keyword) {
    *keyword = chirp_lexer_peek(lex) == ':';
    if (*keyword)
        chirp_lexer_advance(lex);
    size_t start = lex->pos;
    for (;;) {
        unsigned char c = (unsigned char)chirp_lexer_peek(lex);
        if (isalnum(c) || c == '-' || c == '_' || c == '?' || c == '.' || c == '*')
            chirp_lexer_advance(lex);
        else
            break;
    }
    size_t n = lex->pos - start;
    if (!n || n > 127) {
        chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "identifier must contain 1..127 bytes");
        return NULL;
    }
    return chirp_token_copy(lex, lex->src + start, n);
}
static int chirp_number_delimiter(char c) {
    return !c || c == '(' || c == ')' || c == ';' || isspace((unsigned char)c);
}
static void chirp_lexer_read_number(chirp_lexer *lex, int *integer, double *real) {
    size_t start = lex->pos;
    int sign = 1, digits = 0, fractional = 0, exponent = 0, esign = 1;
    long double value = 0;
    if (chirp_lexer_peek(lex) == '-' || chirp_lexer_peek(lex) == '+') {
        if (chirp_lexer_advance(lex) == '-')
            sign = -1;
    }
    while (isdigit((unsigned char)chirp_lexer_peek(lex))) {
        value = 10 * value + (chirp_lexer_advance(lex) - '0');
        ++digits;
    }
    if (chirp_lexer_peek(lex) == '.') {
        chirp_lexer_advance(lex);
        while (isdigit((unsigned char)chirp_lexer_peek(lex))) {
            value = 10 * value + (chirp_lexer_advance(lex) - '0');
            ++digits;
            ++fractional;
        }
    }
    if (chirp_lexer_peek(lex) == 'e' || chirp_lexer_peek(lex) == 'E') {
        chirp_lexer_advance(lex);
        if (chirp_lexer_peek(lex) == '-' || chirp_lexer_peek(lex) == '+')
            if (chirp_lexer_advance(lex) == '-')
                esign = -1;
        int edigits = 0;
        while (isdigit((unsigned char)chirp_lexer_peek(lex))) {
            int d = chirp_lexer_advance(lex) - '0';
            if (exponent < 10000)
                exponent = exponent * 10 + d;
            ++edigits;
        }
        if (!edigits) {
            chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "exponent requires digits");
            return;
        }
    }
    if (!digits || !chirp_number_delimiter(chirp_lexer_peek(lex)) || lex->pos - start > 255) {
        chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "malformed or excessively long numeric literal");
        return;
    }
    int nonzero = value != 0;
    if (nonzero)
        value *= powl(10.0L, (long double)(esign * exponent - fractional));
    value *= sign;
    if (!isfinite(value) || fabsl(value) > (long double)DBL_MAX) {
        chirp_parse_fail(lex, CHIRP_ERR_RANGE, "numeric literal outside double range");
        return;
    }
    *real = (double)value;
    if (!isfinite(*real) || (nonzero && *real == 0)) {
        chirp_parse_fail(lex, CHIRP_ERR_RANGE, "numeric literal outside double range");
        return;
    }
    *integer = *real < INT_MIN ? INT_MIN : *real > INT_MAX ? INT_MAX : (int)*real;
}
static char *chirp_lexer_read_string(chirp_lexer *lex) {
    chirp_lexer_advance(lex);
    size_t start = lex->pos, n = 0, end = start;
    int closed = 0;
    while (chirp_lexer_peek(lex)) {
        unsigned char c = (unsigned char)chirp_lexer_advance(lex);
        if (c == '"') {
            closed = 1;
            end = lex->pos - 1;
            break;
        }
        if (c < 32) {
            chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "raw control character in string");
            return NULL;
        }
        if (c == '\\') {
            c = (unsigned char)chirp_lexer_advance(lex);
            if (c != '\\' && c != '"' && c != 'n' && c != 'r' && c != 't') {
                chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "unsupported string escape");
                return NULL;
            }
        }
        if (++n > 65536) {
            chirp_parse_fail(lex, CHIRP_ERR_LIMIT, "string exceeds 64 KiB");
            return NULL;
        }
    }
    if (!closed) {
        chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "unterminated string");
        return NULL;
    }
    char *s = malloc(n + 1);
    if (!s) {
        chirp_parse_fail(lex, CHIRP_ERR_MEMORY, "string allocation failed");
        return NULL;
    }
    size_t j = 0;
    for (size_t i = start; i < end; ++i) {
        char c = lex->src[i];
        if (c == '\\') {
            c = lex->src[++i];
            if (c == 'n')
                c = '\n';
            else if (c == 'r')
                c = '\r';
            else if (c == 't')
                c = '\t';
        }
        s[j++] = c;
    }
    s[j] = '\0';
    return s;
}
static chirp_token chirp_lexer_next(chirp_lexer *lex) {
    chirp_token t = {0};
    chirp_lexer_skip_ws(lex);
    t.line = lex->line;
    t.col = lex->col;
    if (lex->failed) {
        t.type = CHIRP_TOK_ERROR;
        return t;
    }
    char c = chirp_lexer_peek(lex), next = lex->pos + 1 < lex->len ? lex->src[lex->pos + 1] : '\0';
    if (!c)
        t.type = CHIRP_TOK_EOF;
    else if (c == '(' || c == ')') {
        t.type = c == '(' ? CHIRP_TOK_LPAREN : CHIRP_TOK_RPAREN;
        chirp_lexer_advance(lex);
    } else if (c == '"') {
        t.type = CHIRP_TOK_STRING;
        t.text = chirp_lexer_read_string(lex);
    } else if (c == ':' || c == '@') {
        int keyword;
        t.type = c == ':' ? CHIRP_TOK_KEYWORD : CHIRP_TOK_CONTROL;
        if (c == '@') {
            chirp_lexer_advance(lex);
            char first = chirp_lexer_peek(lex);
            if (!isalpha((unsigned char)first) && first != '_')
                chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "@ requires a control name");
        }
        if (!lex->failed)
            t.text = chirp_lexer_read_symbol(lex, &keyword);
    } else if (isdigit((unsigned char)c) || (c == '.' && isdigit((unsigned char)next)) ||
               ((c == '-' || c == '+') && (isdigit((unsigned char)next) || next == '.'))) {
        t.type = CHIRP_TOK_NUMBER;
        chirp_lexer_read_number(lex, &t.value, &t.fvalue);
    } else if (isalpha((unsigned char)c) || c == '-' || c == '_' || c == '*') {
        int keyword;
        t.type = CHIRP_TOK_SYMBOL;
        t.text = chirp_lexer_read_symbol(lex, &keyword);
    } else {
        chirp_lexer_advance(lex);
        chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "unexpected character");
    }
    if (lex->failed)
        t.type = CHIRP_TOK_ERROR;
    return t;
}
static void chirp_token_free(chirp_token *t) {
    free(t->text);
    t->text = NULL;
}
static chirp_node *chirp_node_new(chirp_lexer *lex, chirp_node_type type) {
    if (++lex->nodes > 4096) {
        chirp_parse_fail(lex, CHIRP_ERR_LIMIT, "AST exceeds 4096 nodes");
        return NULL;
    }
    chirp_node *n = calloc(1, sizeof *n);
    if (!n) {
        chirp_parse_fail(lex, CHIRP_ERR_MEMORY, "AST allocation failed");
        return NULL;
    }
    n->type = type;
    return n;
}
static int chirp_node_add_child(chirp_lexer *lex, chirp_node *n, chirp_node *child) {
    if (n->n_children == n->cap_children) {
        int cap = n->cap_children ? n->cap_children * 2 : 4;
        chirp_node **children = realloc(n->children, (size_t)cap * sizeof *children);
        if (!children) {
            chirp_parse_fail(lex, CHIRP_ERR_MEMORY, "AST child allocation failed");
            return 0;
        }
        n->children = children;
        n->cap_children = cap;
    }
    n->children[n->n_children++] = child;
    return 1;
}
static int chirp_node_add_kwarg(chirp_lexer *lex, chirp_node *n, char *name, chirp_node *value) {
    for (int i = 0; i < n->n_kw; ++i)
        if (!strcmp(n->kw_names[i], name)) {
            chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "duplicate keyword");
            return 0;
        }
    if (n->n_kw == 64) {
        chirp_parse_fail(lex, CHIRP_ERR_LIMIT, "operator exceeds 64 keywords");
        return 0;
    }
    if (n->n_kw == n->cap_kw) {
        int cap = n->cap_kw ? n->cap_kw * 2 : 4;
        char **names = malloc((size_t)cap * sizeof *names);
        chirp_node **values = malloc((size_t)cap * sizeof *values);
        if (!names || !values) {
            free(names);
            free(values);
            chirp_parse_fail(lex, CHIRP_ERR_MEMORY, "AST keyword allocation failed");
            return 0;
        }
        if (n->n_kw) {
            memcpy(names, n->kw_names, (size_t)n->n_kw * sizeof *names);
            memcpy(values, n->kw_values, (size_t)n->n_kw * sizeof *values);
        }
        free(n->kw_names);
        free(n->kw_values);
        n->kw_names = names;
        n->kw_values = values;
        n->cap_kw = cap;
    }
    n->kw_names[n->n_kw] = name;
    n->kw_values[n->n_kw++] = value;
    return 1;
}
chirp_node *chirp_node_get_kwarg(chirp_node *n, const char *name) {
    for (int i = 0; i < n->n_kw; ++i)
        if (!strcmp(n->kw_names[i], name))
            return n->kw_values[i];
    return NULL;
}
void chirp_node_free(chirp_node *n) {
    if (!n)
        return;
    free(n->sym);
    for (int i = 0; i < n->n_children; ++i)
        chirp_node_free(n->children[i]);
    for (int i = 0; i < n->n_kw; ++i) {
        free(n->kw_names[i]);
        chirp_node_free(n->kw_values[i]);
    }
    free(n->children);
    free(n->kw_names);
    free(n->kw_values);
    free(n);
}
static chirp_node_type chirp_operator_type(const char *s) {
    static const struct {
        const char *name;
        chirp_node_type type;
    } table[] = {{"pipeline", CHIRP_NODE_PIPELINE},
                 {"fft", CHIRP_NODE_FFT},
                 {"ifft", CHIRP_NODE_FFT},
                 {"rfft", CHIRP_NODE_RFFT},
                 {"irfft", CHIRP_NODE_IRFFT},
                 {"spectral", CHIRP_NODE_SPECTRAL},
                 {"bandpass", CHIRP_NODE_BANDPASS},
                 {"mul-spectrum", CHIRP_NODE_MULSPEC},
                 {"conj", CHIRP_NODE_CONJ},
                 {"bfly", CHIRP_NODE_BFLY},
                 {"lift", CHIRP_NODE_LIFT},
                 {"custom", CHIRP_NODE_CUSTOM},
                 {"dwt", CHIRP_NODE_DWT},
                 {"idwt", CHIRP_NODE_IDWT},
                 {"threshold", CHIRP_NODE_THRESHOLD},
                 {"cwt", CHIRP_NODE_CWT},
                 {"icwt", CHIRP_NODE_ICWT},
                 {"inverse", CHIRP_NODE_INVERSE},
                 {"let", CHIRP_NODE_LET},
                 {"bind", CHIRP_NODE_BIND}};
    for (size_t i = 0; i < sizeof table / sizeof table[0]; ++i)
        if (!strcmp(s, table[i].name))
            return table[i].type;
    return CHIRP_NODE_LIST;
}
static chirp_node *chirp_parse_expr_inner(chirp_lexer *lex) {
    chirp_token t = chirp_lexer_next(lex);
    chirp_node *n = NULL;
    if (t.type == CHIRP_TOK_LPAREN) {
        chirp_token op = chirp_lexer_next(lex);
        if (op.type != CHIRP_TOK_SYMBOL) {
            chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "expected operator after '('");
            chirp_token_free(&op);
            goto done;
        }
        n = chirp_node_new(lex, chirp_operator_type(op.text));
        if (!n) {
            chirp_token_free(&op);
            goto done;
        }
        if (n->type == CHIRP_NODE_LIST) {
            n->sym = op.text;
            op.text = NULL;
        } else if (n->type == CHIRP_NODE_FFT && !strcmp(op.text, "ifft"))
            n->value = 1;
        chirp_token_free(&op);
        while (!lex->failed) {
            chirp_lexer_skip_ws(lex);
            char c = chirp_lexer_peek(lex);
            if (c == ')') {
                chirp_lexer_advance(lex);
                break;
            }
            if (!c) {
                chirp_parse_fail(lex, CHIRP_ERR_SYNTAX, "unexpected EOF; missing ')'");
                break;
            }
            if (c == ':') {
                int keyword;
                int keyword_line = lex->line, keyword_column = lex->col;
                char *name = chirp_lexer_read_symbol(lex, &keyword);
                if (!name)
                    break;
                chirp_lexer_skip_ws(lex);
                c = chirp_lexer_peek(lex);
                chirp_node *v;
                if (!c || c == ')' || c == ':') {
                    v = chirp_node_new(lex, CHIRP_NODE_LITERAL);
                    if (v) {
                        v->value = 1;
                        v->fvalue = 1;
                        v->line = keyword_line;
                        v->column = keyword_column;
                        v->sym = chirp_token_copy(lex, "true", 4);
                    }
                } else
                    v = chirp_parse_expr(lex);
                if (!v || lex->failed || !chirp_node_add_kwarg(lex, n, name, v)) {
                    free(name);
                    chirp_node_free(v);
                    break;
                }
            } else {
                chirp_node *child = chirp_parse_expr(lex);
                if (!child || !chirp_node_add_child(lex, n, child)) {
                    chirp_node_free(child);
                    break;
                }
            }
        }
    } else if (t.type == CHIRP_TOK_SYMBOL) {
        chirp_node_type type = CHIRP_NODE_LITERAL;
        if (!strcmp(t.text, "twiddle"))
            type = CHIRP_NODE_TWIDDLE;
        else if (!strcmp(t.text, "conj"))
            type = CHIRP_NODE_CONJ;
        else if (!strncmp(t.text, "reduce-", 7) &&
                 (!strcmp(t.text + 7, "sum") || !strcmp(t.text + 7, "min") ||
                  !strcmp(t.text + 7, "max")))
            type = CHIRP_NODE_REDUCE;
        else if (!lex->native_mode && lex->builtin_lookup && lex->builtin_lookup(t.text) >= 0)
            type = CHIRP_NODE_CUSTOM;
        n = chirp_node_new(lex, type);
        if (n) {
            if (type == CHIRP_NODE_REDUCE)
                n->sym = chirp_token_copy(lex, t.text + 7, strlen(t.text + 7));
            else {
                n->sym = t.text;
                t.text = NULL;
            }
        }
    } else if (t.type == CHIRP_TOK_NUMBER || t.type == CHIRP_TOK_STRING ||
               t.type == CHIRP_TOK_CONTROL) {
        n = chirp_node_new(lex, t.type == CHIRP_TOK_STRING    ? CHIRP_NODE_STRING
                                : t.type == CHIRP_TOK_CONTROL ? CHIRP_NODE_CONTROL
                                                              : CHIRP_NODE_LITERAL);
        if (n) {
            n->sym = t.text;
            t.text = NULL;
            n->value = t.value;
            n->fvalue = t.fvalue;
            n->numeric = t.type == CHIRP_TOK_NUMBER;
        }
    } else if (!lex->failed)
        chirp_parse_fail(lex, CHIRP_ERR_SYNTAX,
                         t.type == CHIRP_TOK_EOF ? "expected expression" : "unexpected token");
done:
    if (n) {
        n->line = t.line;
        n->column = t.col;
    }
    chirp_token_free(&t);
    if (lex->failed) {
        chirp_node_free(n);
        return NULL;
    }
    return n;
}
static chirp_node *chirp_parse_expr(chirp_lexer *lex) {
    if (lex->failed)
        return NULL;
    if (lex->depth == 128) {
        chirp_parse_fail(lex, CHIRP_ERR_LIMIT, "expression nesting exceeds 128");
        return NULL;
    }
    ++lex->depth;
    chirp_node *n = chirp_parse_expr_inner(lex);
    --lex->depth;
    return n;
}


chirp_node *chirp_parse_program(chirp_lexer *lex) {
    chirp_node *first=chirp_parse_expr(lex);
    if (!first) return NULL;
    chirp_lexer_skip_ws(lex);
    if (!chirp_lexer_peek(lex)) return first;
    chirp_node *program=chirp_node_new(lex,CHIRP_NODE_PROG);
    if (!program||!chirp_node_add_child(lex,program,first)) { chirp_node_free(first); chirp_node_free(program); return NULL; }
    while (!lex->failed) {
        chirp_lexer_skip_ws(lex);
        if (!chirp_lexer_peek(lex)) break;
        chirp_node *node=chirp_parse_expr(lex);
        if (!node||!chirp_node_add_child(lex,program,node)) { chirp_node_free(node); chirp_node_free(program); return NULL; }
    }
    return program;
}

