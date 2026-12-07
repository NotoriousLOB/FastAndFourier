#ifndef CHIRP_RUNTIME_TEST_H
#define CHIRP_RUNTIME_TEST_H
#include "chirp.h"
#include "chirp_runtime.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);                                \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)
static inline chirp_program *compile_native(chirp_context *c, const char *source,
                                            chirp_program_config *cfg) {
    chirp_error e;
    chirp_program *p = chirp_program_compile(c, source, cfg, &e);
    if (!p)
        fprintf(stderr, "compile %d %zu:%zu op=%s param=%s: %s\n", e.code, e.line, e.column,
                e.operation, e.parameter, e.message);
    CHECK(p);
    return p;
}
#endif
