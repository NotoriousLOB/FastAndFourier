#ifndef CHIRP_RUNTIME_INTERNAL_H
#define CHIRP_RUNTIME_INTERNAL_H
#include "chirp_runtime.h"
typedef struct {
    const char *name, *text;
    chirp_value_type type;
    double number;
    size_t line, column;
} chirp_compile_argument;
void chirp_runtime_error(chirp_error *error, chirp_status code, size_t line, size_t column,
                         const char *operation, const char *parameter, const char *message);
chirp_program *chirp_runtime_begin(chirp_context *, const chirp_program_config *, chirp_error *);
chirp_status chirp_runtime_append(chirp_program *, chirp_context *, const char *,
                                  const chirp_compile_argument *, size_t, size_t, size_t,
                                  chirp_error *);
int chirp_runtime_identifier(const char *name);
#endif
