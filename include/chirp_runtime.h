/* SPDX-License-Identifier: MIT */
#ifndef CHIRP_RUNTIME_H
#define CHIRP_RUNTIME_H
#define CHIRP_RUNTIME_API_VERSION 1
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    CHIRP_OK = 0,
    CHIRP_ERR_ARGUMENT,
    CHIRP_ERR_SYNTAX,
    CHIRP_ERR_UNKNOWN,
    CHIRP_ERR_TYPE,
    CHIRP_ERR_RANGE,
    CHIRP_ERR_MEMORY,
    CHIRP_ERR_LIMIT,
    CHIRP_ERR_UNSUPPORTED,
    CHIRP_ERR_NUMERIC,
    CHIRP_ERR_STATE
} chirp_status;
typedef struct {
    chirp_status code;
    size_t line, column;
    char operation[64], parameter[64], message[192];
} chirp_error;
typedef struct chirp_context chirp_context;
typedef struct chirp_control chirp_control;
typedef struct chirp_program chirp_program;
typedef enum { CHIRP_F32 = 0, CHIRP_F64 = 1 } chirp_precision;
typedef struct {
    double sample_rate;
    size_t max_block_size, max_nodes, max_controls;
    chirp_precision precision;
} chirp_program_config;

/* Control cells own an immutable finite range and a lock-free atomic double.
 * Creation fails UNSUPPORTED if this platform cannot provide lock-free 64-bit
 * atomics. Set/get support concurrent readers and multiple writers, including
 * different threads/coroutines. Last atomic store wins; no history is queued.
 * Bounds/NaN/Inf rejection leaves the old value unchanged. No allocation,
 * mutex, I/O or retry loop occurs in set/get. Get returns the requested target,
 * not a DSP node's smoothed value. Initialize/retain/release off audio thread;
 * retain one owner reference for the entire duration of concurrent access. */
chirp_control *chirp_control_create(double initial, double minimum, double maximum,
                                    chirp_error *error);
void chirp_control_retain(chirp_control *control);
void chirp_control_release(chirp_control *control);
chirp_status chirp_control_set(chirp_control *control, double value);
chirp_status chirp_control_get(const chirp_control *control, double *value);
chirp_status chirp_control_range(const chirp_control *control, double *minimum, double *maximum);

/* Context registration/compilation are serialized control-thread operations.
 * Context owns registrations and retained control references. Programs retain
 * the resources they use and outlive their compiler context safely. */
chirp_context *chirp_context_create(chirp_error *error);
void chirp_context_destroy(chirp_context *context);
chirp_status chirp_context_bind_control(chirp_context *context, const char *name,
                                        chirp_control *control, chirp_error *error);
/* find_control returns a new retained reference; release it when finished. */
chirp_control *chirp_context_find_control(chirp_context *context, const char *name);

typedef enum { CHIRP_PARAM_NUMBER = 0, CHIRP_PARAM_STRING = 1 } chirp_param_type;
typedef struct {
    const char *name;
    chirp_param_type type;
    int required;
    double minimum, maximum, default_number;
    const char *default_string;
} chirp_param_spec;
typedef enum { CHIRP_VALUE_NUMBER = 0, CHIRP_VALUE_STRING, CHIRP_VALUE_CONTROL } chirp_value_type;
typedef struct {
    const char *name;
    chirp_value_type type;
    double number;
    const char *string;
    const chirp_control *control;
    const double *sampled_value; /* compiler-owned block snapshot; do not write */
} chirp_value;
/* Values/strings/snapshot pointers stay alive until the node finalizer returns.
 * Number schemas accept constants and @controls whose whole range fits.
 * Strings are immutable copied constants. No raw C pointers are DSL values. */
double chirp_value_number(const chirp_value *value);
typedef struct {
    void *state;
    chirp_status (*process_f32)(void *state, float *left, float *right, size_t frames);
    chirp_status (*process_f64)(void *state, double *left, double *right, size_t frames);
    void (*destroy)(void *state);
    unsigned flags;
} chirp_native_instance;
enum { CHIRP_NATIVE_SOURCE = 1u }; /* overwrites both planes without reading input */
typedef chirp_status (*chirp_native_create)(const chirp_program_config *config,
                                            const chirp_value *values, size_t count, void *user,
                                            chirp_native_instance *instance, chirp_error *error);
typedef struct {
    const char *name;
    const chirp_param_spec *parameters;
    size_t parameter_count;
    chirp_native_create create;
    void *user;
    void (*destroy_user)(void *user);
} chirp_operator_spec;
/* Registration deep-copies the schema. On success it takes ownership of user
 * only when destroy_user is non-NULL. On failure ownership stays with caller.
 * Duplicate names and duplicate owned user pointers are rejected. Factories
 * with borrowed user data must keep it alive for the context and every program
 * that uses it. Registration/compilation are not reentrant on a context.
 * Factories run off-thread, return owned per-program state, and attach partial state to
 * instance with its destroy function before any later failure. Every attached
 * instance is destroyed exactly once, including failed compilation. Factories
 * must not return a state pointer already owned by another node/program.
 * Plugin code must remain loaded until its final destroy_user call returns (or all
 * programs/context are destroyed when user is borrowed). */
chirp_status chirp_context_register(chirp_context *context, const chirp_operator_spec *spec,
                                    chirp_error *error);

chirp_program_config chirp_program_config_default(void);
/* Native audio grammar: (pipeline (operator :name constant-or-@control) ...),
 * or one operator form. Builtins: oscillator (:freq, :amplitude, :slew),
 * gain (:value, :slew), with seconds as the slew time constant. Defaults are
 * 440Hz/unit amplitude/zero slew and unit gain/zero slew. Frequency ranges
 * must fit [0,sample_rate/2]; gain/amplitude ranges fit [-16,16]. Registered
 * dotted operator names and escaped quoted strings are supported. Legacy
 * transform programs continue to use chirp_compile in chirp.h. */
chirp_program *chirp_program_compile(chirp_context *context, const char *source,
                                     const chirp_program_config *config, chirp_error *error);
void chirp_program_destroy(chirp_program *program);
/* Borrowed, disjoint planar stereo buffers, element alignment, no retained
 * buffer pointers. In-place processing, frames <= max_block_size, including
 * zero (no work/sampling). No allocation, locks, registry lookup, file I/O or
 * parsing. Each unique bound control is sampled once per call before any
 * node executes, using atomic loads. Concurrent updates may land in this or
 * the next block; distinct controls are not an atomic transaction. Sources
 * overwrite both channels; effects process both. Input is not inspected when
 * the first node is a source. Otherwise input, and all node output, must be
 * finite. Errors can leave partial output and advanced state; they are never
 * silently sanitized. Processing/destruction of a program has one owning thread;
 * independent programs execute concurrently. Custom process callbacks must
 * meet these same requirements and supply the requested precision. */
chirp_status chirp_program_process_f32(chirp_program *program, float *left, float *right,
                                       size_t frames);
chirp_status chirp_program_process_f64(chirp_program *program, double *left, double *right,
                                       size_t frames);
size_t chirp_program_node_count(const chirp_program *program);
size_t chirp_program_control_count(const chirp_program *program);

#ifdef __cplusplus
}
#endif
#endif
