/* SPDX-License-Identifier: MIT
 * Private shared AST/parser. Both compilers use exactly this grammar. */
#ifndef CHIRP_PARSER_INTERNAL_H
#define CHIRP_PARSER_INTERNAL_H
#include "chirp_runtime.h"
/* Lexer state */
typedef struct {
    const char *src;
    size_t pos;
    size_t len;
    int line;
    int col;
    chirp_status failed;
    int error_line, error_column;
    unsigned depth, nodes;
    int native_mode;
    int (*builtin_lookup)(const char *name);
    char error_message[512];
} chirp_lexer;

/* AST Node types */
typedef enum {
    CHIRP_NODE_PIPELINE,   /* (pipeline ...) */
    CHIRP_NODE_FFT,        /* (fft :size N) */
    CHIRP_NODE_RFFT,       /* (rfft :size N) */
    CHIRP_NODE_IRFFT,      /* (irfft :size N) */
    CHIRP_NODE_SPECTRAL,   /* (spectral name) */
    CHIRP_NODE_BANDPASS,   /* (bandpass :lo :hi) */
    CHIRP_NODE_MULSPEC,    /* (mul-spectrum) */
    CHIRP_NODE_CONJ,       /* conj */
    CHIRP_NODE_TWIDDLE,    /* twiddle */
    CHIRP_NODE_BFLY,       /* (bfly N) */
    CHIRP_NODE_LIFT,       /* (lift :predict X :update Y) */
    CHIRP_NODE_CUSTOM,     /* (custom name) */
    CHIRP_NODE_REDUCE,     /* reduce-sum, reduce-max, etc. */
    CHIRP_NODE_DWT,        /* (dwt :family haar :size N :levels L) */
    CHIRP_NODE_IDWT,       /* (idwt ...) */
    CHIRP_NODE_THRESHOLD,  /* (threshold :mode soft :lambda x) */
    CHIRP_NODE_CWT,        /* (cwt :n N :wavelet morse ...) */
    CHIRP_NODE_ICWT,       /* (icwt :n N ...) */
    CHIRP_NODE_LITERAL,    /* number or symbol */
    CHIRP_NODE_STRING,
    CHIRP_NODE_CONTROL,
    CHIRP_NODE_LIST,       /* generic list */
    CHIRP_NODE_INVERSE,    /* (inverse) or (inverse NAME) */
    CHIRP_NODE_LET,        /* (let NAME expr [body…]) */
    CHIRP_NODE_BIND,       /* (bind NAME :h … :g …) */
    CHIRP_NODE_PROG        /* implicit begin of top-level forms */
} chirp_node_type;

/* AST Node */
typedef struct chirp_node {
    chirp_node_type type;
    char *sym;             /* Symbol name */
    int value;             /* Integer value */
    double fvalue;         /* Floating value */
    struct chirp_node **children;
    int n_children;
    int cap_children;
    /* Keyword arguments (Smalltalk-style) */
    char **kw_names;
    struct chirp_node **kw_values;
    int n_kw, cap_kw;
    int line, column, numeric;
} chirp_node;

chirp_lexer chirp_lexer_new(const char *source);
chirp_node *chirp_parse_program(chirp_lexer *lexer);
chirp_node *chirp_node_get_kwarg(chirp_node *node,const char *name);
void chirp_node_free(chirp_node *node);
#endif
