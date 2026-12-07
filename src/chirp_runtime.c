/* SPDX-License-Identifier: MIT */
#include "chirp_runtime_internal.h"
#include <stdatomic.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHIRP_REGISTRY_LIMIT 128u
#define CHIRP_PARAMETER_LIMIT 32u
struct chirp_control {
    _Atomic uint64_t bits;
    _Atomic size_t references;
    double minimum, maximum;
};
typedef struct {
    _Atomic size_t references;
    chirp_operator_spec spec;
} chirp_owned_operator;
typedef struct {
    char name[64];
    chirp_control *control;
} chirp_binding;
struct chirp_context {
    chirp_owned_operator *operators[CHIRP_REGISTRY_LIMIT];
    chirp_binding bindings[CHIRP_REGISTRY_LIMIT];
    size_t operator_count, binding_count;
};
typedef struct {
    chirp_control *control;
    double value;
} chirp_snapshot;
typedef struct {
    chirp_owned_operator *operator;
    chirp_value *values;
    size_t count;
    chirp_native_instance instance;
} chirp_owned_node;
struct chirp_program {
    chirp_program_config config;
    chirp_snapshot *controls;
    chirp_owned_node *nodes;
    size_t control_count, node_count;
};
_Static_assert(sizeof(double) == sizeof(uint64_t), "Chirp controls require 64-bit doubles");
static uint64_t encode(double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof bits);
    return bits;
}
static double decode(uint64_t bits) {
    double value;
    memcpy(&value, &bits, sizeof value);
    return value;
}
static char *copy_text(const char *s) {
    size_t n = strlen(s) + 1;
    char *copy = malloc(n);
    if (copy)
        memcpy(copy, s, n);
    return copy;
}
void chirp_runtime_error(chirp_error *e, chirp_status code, size_t line, size_t column,
                         const char *op, const char *param, const char *message) {
    if (!e)
        return;
    memset(e, 0, sizeof *e);
    e->code = code;
    e->line = line;
    e->column = column;
    snprintf(e->operation, sizeof e->operation, "%s", op ? op : "");
    snprintf(e->parameter, sizeof e->parameter, "%s", param ? param : "");
    snprintf(e->message, sizeof e->message, "%s", message ? message : "");
}
int chirp_runtime_identifier(const char *s) {
    size_t n;
    if (!s || !(n = strlen(s)) || n >= 64)
        return 0;
    int start = 1;
    for (size_t i = 0; i < n; ++i) {
        unsigned char c = (unsigned char)s[i];
        int letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
        if (start) {
            if (!letter)
                return 0;
            start = 0;
        } else if (c == '.')
            start = 1;
        else if (!letter && !(c >= '0' && c <= '9') && c != '-' && c != '?')
            return 0;
    }
    return !start;
}
chirp_control *chirp_control_create(double initial, double lo, double hi, chirp_error *e) {
    chirp_runtime_error(e, CHIRP_OK, 0, 0, NULL, NULL, NULL);
    if (!isfinite(initial) || !isfinite(lo) || !isfinite(hi) || lo > hi || initial < lo ||
        initial > hi) {
        chirp_runtime_error(e, CHIRP_ERR_RANGE, 0, 0, NULL, NULL,
                            "control requires finite minimum <= initial <= maximum");
        return NULL;
    }
    chirp_control *c = malloc(sizeof *c);
    if (!c) {
        chirp_runtime_error(e, CHIRP_ERR_MEMORY, 0, 0, NULL, NULL, "control allocation failed");
        return NULL;
    }
    atomic_init(&c->bits, encode(initial));
    atomic_init(&c->references, 1);
    if (!atomic_is_lock_free(&c->bits)) {
        free(c);
        chirp_runtime_error(e, CHIRP_ERR_UNSUPPORTED, 0, 0, NULL, NULL,
                            "lock-free 64-bit controls unavailable");
        return NULL;
    }
    c->minimum = lo;
    c->maximum = hi;
    return c;
}
void chirp_control_retain(chirp_control *c) {
    if (c)
        atomic_fetch_add_explicit(&c->references, 1, memory_order_relaxed);
}
void chirp_control_release(chirp_control *c) {
    if (c && atomic_fetch_sub_explicit(&c->references, 1, memory_order_acq_rel) == 1)
        free(c);
}
chirp_status chirp_control_set(chirp_control *c, double value) {
    if (!c)
        return CHIRP_ERR_ARGUMENT;
    if (!isfinite(value))
        return CHIRP_ERR_NUMERIC;
    if (value < c->minimum || value > c->maximum)
        return CHIRP_ERR_RANGE;
    atomic_store_explicit(&c->bits, encode(value), memory_order_relaxed);
    return CHIRP_OK;
}
chirp_status chirp_control_get(const chirp_control *c, double *value) {
    if (!c || !value)
        return CHIRP_ERR_ARGUMENT;
    *value = decode(atomic_load_explicit(&c->bits, memory_order_relaxed));
    return CHIRP_OK;
}
chirp_status chirp_control_range(const chirp_control *c, double *lo, double *hi) {
    if (!c || !lo || !hi)
        return CHIRP_ERR_ARGUMENT;
    *lo = c->minimum;
    *hi = c->maximum;
    return CHIRP_OK;
}
double chirp_value_number(const chirp_value *v) {
    if (!v)
        return NAN;
    if (v->type == CHIRP_VALUE_NUMBER)
        return v->number;
    if (v->type == CHIRP_VALUE_CONTROL && v->sampled_value)
        return *v->sampled_value;
    return NAN;
}
static void operator_release(chirp_owned_operator *op) {
    if (!op || atomic_fetch_sub_explicit(&op->references, 1, memory_order_acq_rel) != 1)
        return;
    if (op->spec.destroy_user)
        op->spec.destroy_user(op->spec.user);
    for (size_t i = 0; i < op->spec.parameter_count; ++i) {
        free((void *)op->spec.parameters[i].name);
        free((void *)op->spec.parameters[i].default_string);
    }
    free((void *)op->spec.parameters);
    free((void *)op->spec.name);
    free(op);
}
chirp_status chirp_context_register(chirp_context *ctx, const chirp_operator_spec *s,
                                    chirp_error *e) {
    chirp_runtime_error(e, CHIRP_OK, 0, 0, NULL, NULL, NULL);
    if (!ctx || !s || !chirp_runtime_identifier(s->name) || !s->create ||
        s->parameter_count > CHIRP_PARAMETER_LIMIT || (s->parameter_count && !s->parameters)) {
        chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, 0, 0, NULL, NULL,
                            "invalid operator name, factory or schema");
        return CHIRP_ERR_ARGUMENT;
    }
    for (size_t i = 0; i < ctx->operator_count; ++i) {
        chirp_operator_spec *old = &ctx->operators[i]->spec;
        if (!strcmp(old->name, s->name) ||
            (s->user && (s->destroy_user || old->destroy_user) && old->user == s->user)) {
            chirp_runtime_error(e, CHIRP_ERR_STATE, 0, 0, s->name, NULL,
                                "duplicate operator or owned user pointer");
            return CHIRP_ERR_STATE;
        }
    }
    if (ctx->operator_count == CHIRP_REGISTRY_LIMIT) {
        chirp_runtime_error(e, CHIRP_ERR_LIMIT, 0, 0, s->name, NULL,
                            "operator registry limit reached");
        return CHIRP_ERR_LIMIT;
    }
    for (size_t i = 0; i < s->parameter_count; ++i) {
        const chirp_param_spec *p = &s->parameters[i];
        if (!chirp_runtime_identifier(p->name) ||
            (p->type != CHIRP_PARAM_NUMBER && p->type != CHIRP_PARAM_STRING) ||
            (p->type == CHIRP_PARAM_NUMBER &&
             (!isfinite(p->minimum) || !isfinite(p->maximum) || p->minimum > p->maximum ||
              (!p->required && (!isfinite(p->default_number) || p->default_number < p->minimum ||
                                p->default_number > p->maximum))))) {
            chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, 0, 0, s->name, p->name,
                                "invalid parameter schema");
            return CHIRP_ERR_ARGUMENT;
        }
        for (size_t j = 0; j < i; ++j)
            if (!strcmp(p->name, s->parameters[j].name)) {
                chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, 0, 0, s->name, p->name,
                                    "duplicate parameter schema");
                return CHIRP_ERR_ARGUMENT;
            }
    }
    static const char *const reserved[] = {
        "pipeline",     "fft",  "ifft", "rfft",    "irfft",  "spectral", "bandpass",
        "mul-spectrum", "conj", "bfly", "lift",    "custom", "dwt",      "idwt",
        "threshold",    "cwt",  "icwt", "inverse", "let",    "bind"};
    for (size_t i = 0; i < sizeof reserved / sizeof reserved[0]; ++i)
        if (!strcmp(s->name, reserved[i])) {
            chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, 0, 0, s->name, NULL,
                                "operator name is reserved by transform grammar");
            return CHIRP_ERR_ARGUMENT;
        }
    chirp_owned_operator *op = calloc(1, sizeof *op);
    if (!op)
        goto memory_error;
    atomic_init(&op->references, 1);
    op->spec = *s;
    op->spec.name = copy_text(s->name);
    op->spec.parameters = NULL;
    op->spec.parameter_count = 0;
    op->spec.destroy_user = NULL; /* ownership transfers only on complete success */
    if (!op->spec.name) {
        operator_release(op);
        goto memory_error;
    }
    if (s->parameter_count) {
        chirp_param_spec *params = calloc(s->parameter_count, sizeof *params);
        if (!params) {
            operator_release(op);
            goto memory_error;
        }
        op->spec.parameters = params;
        for (size_t i = 0; i < s->parameter_count; ++i) {
            params[i] = s->parameters[i];
            params[i].name = copy_text(s->parameters[i].name);
            params[i].default_string = NULL;
            op->spec.parameter_count = i + 1;
            if (s->parameters[i].default_string)
                params[i].default_string = copy_text(s->parameters[i].default_string);
            if (!params[i].name || (s->parameters[i].default_string && !params[i].default_string)) {
                operator_release(op);
                goto memory_error;
            }
        }
    }
    op->spec.destroy_user = s->destroy_user;
    ctx->operators[ctx->operator_count++] = op;
    return CHIRP_OK;
memory_error:
    chirp_runtime_error(e, CHIRP_ERR_MEMORY, 0, 0, s->name, NULL,
                        "operator schema allocation failed");
    return CHIRP_ERR_MEMORY;
}
void chirp_context_destroy(chirp_context *ctx) {
    if (!ctx)
        return;
    for (size_t i = 0; i < ctx->binding_count; ++i)
        chirp_control_release(ctx->bindings[i].control);
    for (size_t i = 0; i < ctx->operator_count; ++i)
        operator_release(ctx->operators[i]);
    free(ctx);
}
chirp_status chirp_context_bind_control(chirp_context *ctx, const char *name, chirp_control *c,
                                        chirp_error *e) {
    chirp_runtime_error(e, CHIRP_OK, 0, 0, NULL, NULL, NULL);
    if (!ctx || !c || !chirp_runtime_identifier(name)) {
        chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, 0, 0, NULL, name, "invalid control binding");
        return CHIRP_ERR_ARGUMENT;
    }
    for (size_t i = 0; i < ctx->binding_count; ++i)
        if (!strcmp(ctx->bindings[i].name, name)) {
            chirp_runtime_error(e, CHIRP_ERR_STATE, 0, 0, NULL, name, "control name already bound");
            return CHIRP_ERR_STATE;
        }
    if (ctx->binding_count == CHIRP_REGISTRY_LIMIT) {
        chirp_runtime_error(e, CHIRP_ERR_LIMIT, 0, 0, NULL, name, "control binding limit reached");
        return CHIRP_ERR_LIMIT;
    }
    chirp_binding *b = &ctx->bindings[ctx->binding_count++];
    strcpy(b->name, name);
    b->control = c;
    chirp_control_retain(c);
    return CHIRP_OK;
}
chirp_control *chirp_context_find_control(chirp_context *ctx, const char *name) {
    if (!ctx || !name)
        return NULL;
    for (size_t i = 0; i < ctx->binding_count; ++i)
        if (!strcmp(ctx->bindings[i].name, name)) {
            chirp_control *c = ctx->bindings[i].control;
            chirp_control_retain(c);
            return c;
        }
    return NULL;
}
chirp_program_config chirp_program_config_default(void) {
    chirp_program_config c = {48000.0, 512, 128, 128, CHIRP_F32};
    return c;
}
chirp_program *chirp_runtime_begin(chirp_context *ctx, const chirp_program_config *c,
                                   chirp_error *e) {
    if (!ctx || !c || !isfinite(c->sample_rate) || c->sample_rate < 8000 ||
        c->sample_rate > 384000 || !c->max_block_size || c->max_block_size > 1048576 ||
        !c->max_nodes || c->max_nodes > 1024 || !c->max_controls || c->max_controls > 1024 ||
        (c->precision != CHIRP_F32 && c->precision != CHIRP_F64)) {
        chirp_runtime_error(e, CHIRP_ERR_ARGUMENT, 0, 0, NULL, NULL,
                            "invalid program rate, precision or resource limits");
        return NULL;
    }
    chirp_program *p = calloc(1, sizeof *p);
    if (!p)
        goto memory_error;
    p->config = *c;
    p->controls = calloc(c->max_controls, sizeof *p->controls);
    p->nodes = calloc(c->max_nodes, sizeof *p->nodes);
    if (!p->controls || !p->nodes) {
        chirp_program_destroy(p);
        goto memory_error;
    }
    return p;
memory_error:
    chirp_runtime_error(e, CHIRP_ERR_MEMORY, 0, 0, NULL, NULL, "program allocation failed");
    return NULL;
}
static void node_destroy(chirp_owned_node *node) {
    if (node->instance.destroy)
        node->instance.destroy(node->instance.state);
    for (size_t i = 0; i < node->count; ++i)
        if (node->values[i].type == CHIRP_VALUE_STRING)
            free((void *)node->values[i].string);
    free(node->values);
    operator_release(node->operator);
    memset(node, 0, sizeof *node);
}
void chirp_program_destroy(chirp_program *p) {
    if (!p)
        return;
    for (size_t i = p->node_count; i > 0; --i)
        node_destroy(&p->nodes[i - 1]);
    for (size_t i = 0; i < p->control_count; ++i)
        chirp_control_release(p->controls[i].control);
    free(p->nodes);
    free(p->controls);
    free(p);
}
chirp_status chirp_runtime_append(chirp_program *p, chirp_context *ctx, const char *name,
                                  const chirp_compile_argument *args, size_t count, size_t line,
                                  size_t column, chirp_error *e) {
    chirp_status status = CHIRP_OK;
    const char *parameter = NULL, *message = NULL;
    char detail[192];
    chirp_owned_operator *op = NULL;
    chirp_owned_node node;
    memset(&node, 0, sizeof node);
    for (size_t i = 0; i < ctx->operator_count; ++i)
        if (!strcmp(ctx->operators[i]->spec.name, name)) {
            op = ctx->operators[i];
            break;
        }
    if (!op) {
        status = CHIRP_ERR_UNKNOWN;
        message = "unknown native operator";
        goto failure;
    }
    if (p->node_count == p->config.max_nodes) {
        status = CHIRP_ERR_LIMIT;
        message = "program node limit reached";
        goto failure;
    }
    for (size_t i = 0; i < count; ++i) {
        int found = 0;
        for (size_t j = 0; j < op->spec.parameter_count; ++j)
            if (!strcmp(args[i].name, op->spec.parameters[j].name))
                found = 1;
        if (!found) {
            status = CHIRP_ERR_UNKNOWN;
            parameter = args[i].name;
            message = "unknown parameter";
            goto failure;
        }
    }
    node.operator = op;
    atomic_fetch_add_explicit(&op->references, 1, memory_order_relaxed);
    node.count = op->spec.parameter_count;
    if (node.count) {
        node.values = calloc(node.count, sizeof *node.values);
        if (!node.values) {
            node.count = 0;
            status = CHIRP_ERR_MEMORY;
            message = "parameter allocation failed";
            goto failure;
        }
    }
    for (size_t i = 0; i < node.count; ++i) {
        const chirp_param_spec *schema = &op->spec.parameters[i];
        const chirp_compile_argument *a = NULL;
        chirp_value *v = &node.values[i];
        v->name = schema->name;
        parameter = v->name;
        for (size_t j = 0; j < count; ++j)
            if (!strcmp(args[j].name, v->name))
                a = &args[j];
        if (!a && schema->required) {
            status = CHIRP_ERR_ARGUMENT;
            message = "required parameter missing";
            goto failure;
        }
        if (schema->type == CHIRP_PARAM_STRING) {
            if (a && a->type != CHIRP_VALUE_STRING) {
                status = CHIRP_ERR_TYPE;
                message = "parameter requires a string";
                goto failure;
            }
            v->type = CHIRP_VALUE_STRING;
            v->string = copy_text(a                        ? a->text
                                  : schema->default_string ? schema->default_string
                                                           : "");
            if (!v->string) {
                status = CHIRP_ERR_MEMORY;
                message = "string allocation failed";
                goto failure;
            }
        } else if (a && a->type == CHIRP_VALUE_CONTROL) {
            chirp_control *control = chirp_context_find_control(ctx, a->text);
            if (!control) {
                status = CHIRP_ERR_UNKNOWN;
                snprintf(detail, sizeof detail, "unbound control @%s", a->text);
                message = detail;
                goto failure;
            }
            if (control->minimum < schema->minimum || control->maximum > schema->maximum) {
                chirp_control_release(control);
                status = CHIRP_ERR_RANGE;
                message = "whole control range must fit parameter range";
                goto failure;
            }
            size_t j;
            for (j = 0; j < p->control_count; ++j)
                if (p->controls[j].control == control)
                    break;
            if (j == p->control_count) {
                if (j == p->config.max_controls) {
                    chirp_control_release(control);
                    status = CHIRP_ERR_LIMIT;
                    message = "program control limit reached";
                    goto failure;
                }
                p->controls[j].control = control;
                chirp_control_get(control, &p->controls[j].value);
                ++p->control_count;
            } else
                chirp_control_release(control);
            v->type = CHIRP_VALUE_CONTROL;
            v->control = p->controls[j].control;
            v->sampled_value = &p->controls[j].value;
        } else {
            if (a && a->type != CHIRP_VALUE_NUMBER) {
                status = CHIRP_ERR_TYPE;
                message = "parameter requires a number or @control";
                goto failure;
            }
            v->type = CHIRP_VALUE_NUMBER;
            v->number = a ? a->number : schema->default_number;
            if (!isfinite(v->number) || v->number < schema->minimum ||
                v->number > schema->maximum) {
                status = CHIRP_ERR_RANGE;
                message = "number outside finite parameter range";
                goto failure;
            }
        }
    }
    status = op->spec.create(&p->config, node.values, node.count, op->spec.user, &node.instance, e);
    if (node.instance.state)
        for (size_t i = 0; i < ctx->operator_count; ++i) {
            chirp_operator_spec *owner = &ctx->operators[i]->spec;
            if (owner->destroy_user && owner->user == node.instance.state) {
                memset(&node.instance, 0, sizeof node.instance);
                status = CHIRP_ERR_STATE;
                message = "factory returned registry-owned state";
                goto failure;
            }
        }
    /* Reject aliasing before cleanup, so the earlier owner is destroyed once. */
    if (node.instance.state)
        for (size_t i = 0; i < p->node_count; ++i)
            if (p->nodes[i].instance.state == node.instance.state) {
                memset(&node.instance, 0, sizeof node.instance);
                status = CHIRP_ERR_STATE;
                message = "factory returned an already owned state";
                goto failure;
            }
    if (status != CHIRP_OK) {
        message = "native factory failed";
        goto failure;
    }
    if ((node.instance.flags & ~CHIRP_NATIVE_SOURCE) ||
        (node.instance.state && !node.instance.destroy) ||
        (p->config.precision == CHIRP_F32 && !node.instance.process_f32) ||
        (p->config.precision == CHIRP_F64 && !node.instance.process_f64)) {
        status = CHIRP_ERR_UNSUPPORTED;
        message = "native instance lacks ownership or requested precision callback";
        goto failure;
    }
    p->nodes[p->node_count++] = node;
    return CHIRP_OK;
failure:
    node_destroy(&node);
    if (parameter)
        for (size_t i = 0; i < count; ++i)
            if (!strcmp(parameter, args[i].name) && args[i].line) {
                line = args[i].line;
                column = args[i].column;
                break;
            }
    if (!e || e->code == CHIRP_OK)
        chirp_runtime_error(e, status, line, column, name, parameter, message);
    else {
        e->code = status;
        if (!e->operation[0])
            snprintf(e->operation, sizeof e->operation, "%s", name);
        if (!e->line) {
            e->line = line;
            e->column = column;
        }
    }
    return status;
}
size_t chirp_program_node_count(const chirp_program *p) {
    return p ? p->node_count : 0;
}
size_t chirp_program_control_count(const chirp_program *p) {
    return p ? p->control_count : 0;
}
static chirp_status process_check(chirp_program *p, void *l, void *r, size_t n,
                                  chirp_precision precision) {
    if (!p || p->config.precision != precision || (!l && n) || (!r && n))
        return CHIRP_ERR_ARGUMENT;
    if (n > p->config.max_block_size)
        return CHIRP_ERR_LIMIT;
    if (n) {
        size_t ss = precision == CHIRP_F32 ? sizeof(float) : sizeof(double), bytes = n * ss;
        uintptr_t a = (uintptr_t)l, b = (uintptr_t)r;
        if (a % ss || b % ss || (a <= b ? b - a < bytes : a - b < bytes))
            return CHIRP_ERR_ARGUMENT;
    }
    return CHIRP_OK;
}
#define CHIRP_PROCESS(SUFFIX, TYPE, PRECISION, MEMBER)                                             \
    chirp_status chirp_program_process_##SUFFIX(chirp_program *p, TYPE *l, TYPE *r, size_t n) {    \
        chirp_status status = process_check(p, l, r, n, PRECISION);                                \
        if (status != CHIRP_OK || !n)                                                              \
            return status;                                                                         \
        if (!(p->nodes[0].instance.flags & CHIRP_NATIVE_SOURCE))                                   \
            for (size_t i = 0; i < n; ++i)                                                         \
                if (!isfinite(l[i]) || !isfinite(r[i]))                                            \
                    return CHIRP_ERR_NUMERIC;                                                      \
        for (size_t i = 0; i < p->control_count; ++i)                                              \
            chirp_control_get(p->controls[i].control, &p->controls[i].value);                      \
        for (size_t j = 0; j < p->node_count; ++j) {                                               \
            chirp_native_instance *instance = &p->nodes[j].instance;                               \
            status = instance->MEMBER(instance->state, l, r, n);                                   \
            if (status != CHIRP_OK)                                                                \
                return status;                                                                     \
            for (size_t i = 0; i < n; ++i)                                                         \
                if (!isfinite(l[i]) || !isfinite(r[i]))                                            \
                    return CHIRP_ERR_NUMERIC;                                                      \
        }                                                                                          \
        return CHIRP_OK;                                                                           \
    }
CHIRP_PROCESS(f32, float, CHIRP_F32, process_f32)
CHIRP_PROCESS(f64, double, CHIRP_F64, process_f64)

/* Builtin native audio operators; all mutable state belongs to one program. */
typedef struct {
    const chirp_value *frequency, *amplitude, *gain, *slew;
    double phase, current, alpha, sample_rate;
} audio_state;
static void audio_destroy(void *p) {
    free(p);
}
#define OSC_PROCESS(SUFFIX, TYPE)                                                                  \
    static chirp_status oscillator_##SUFFIX(void *opaque, TYPE *l, TYPE *r, size_t n) {            \
        audio_state *s = opaque;                                                                   \
        double target = chirp_value_number(s->frequency), amp = chirp_value_number(s->amplitude);  \
        double slew = chirp_value_number(s->slew);                                                 \
        s->alpha = slew > 0 ? -expm1(-1.0 / (slew * s->sample_rate)) : 1.0;                        \
        for (size_t i = 0; i < n; ++i) {                                                           \
            s->current += s->alpha * (target - s->current);                                        \
            double sample = amp * sin(6.283185307179586476925286766559 * s->phase);                \
            s->phase += s->current / s->sample_rate;                                               \
            if (s->phase >= 1.0)                                                                   \
                s->phase -= 1.0;                                                                   \
            l[i] = (TYPE)sample;                                                                   \
            r[i] = (TYPE)sample;                                                                   \
        }                                                                                          \
        return CHIRP_OK;                                                                           \
    }
OSC_PROCESS(f32, float)
OSC_PROCESS(f64, double)
#define GAIN_PROCESS(SUFFIX, TYPE, LIMIT)                                                          \
    static chirp_status gain_##SUFFIX(void *opaque, TYPE *l, TYPE *r, size_t n) {                  \
        audio_state *s = opaque;                                                                   \
        double target = chirp_value_number(s->gain);                                               \
        double slew = chirp_value_number(s->slew);                                                 \
        s->alpha = slew > 0 ? -expm1(-1.0 / (slew * s->sample_rate)) : 1.0;                        \
        for (size_t i = 0; i < n; ++i) {                                                           \
            s->current += s->alpha * (target - s->current);                                        \
            double left = (double)l[i] * s->current, right = (double)r[i] * s->current;            \
            if (!isfinite(left) || !isfinite(right) || fabs(left) > (LIMIT) ||                     \
                fabs(right) > (LIMIT))                                                             \
                return CHIRP_ERR_NUMERIC;                                                          \
            l[i] = (TYPE)left;                                                                     \
            r[i] = (TYPE)right;                                                                    \
        }                                                                                          \
        return CHIRP_OK;                                                                           \
    }
GAIN_PROCESS(f32, float, FLT_MAX)
GAIN_PROCESS(f64, double, DBL_MAX)
static chirp_status audio_create(const chirp_program_config *cfg, const chirp_value *v,
                                 size_t count, void *user, chirp_native_instance *out,
                                 chirp_error *e) {
    int oscillator = (int)(uintptr_t)user;
    (void)count;
    if (oscillator) {
        double lo = chirp_value_number(&v[0]), hi = lo;
        if (v[0].control)
            chirp_control_range(v[0].control, &lo, &hi);
        if (lo < 0 || hi > cfg->sample_rate * 0.5) {
            chirp_runtime_error(e, CHIRP_ERR_RANGE, 0, 0, "oscillator", "freq",
                                "frequency/control range must fit [0, sample_rate/2]");
            return CHIRP_ERR_RANGE;
        }
    }
    audio_state *s = calloc(1, sizeof *s);
    if (!s)
        return CHIRP_ERR_MEMORY;
    out->state = s;
    out->destroy = audio_destroy;
    s->sample_rate = cfg->sample_rate;
    s->slew = &v[oscillator ? 2 : 1];
    double slew = chirp_value_number(s->slew);
    s->alpha = slew > 0 ? -expm1(-1.0 / (slew * cfg->sample_rate)) : 1.0;
    if (oscillator) {
        s->frequency = &v[0];
        s->amplitude = &v[1];
        s->current = chirp_value_number(&v[0]);
        out->process_f32 = oscillator_f32;
        out->process_f64 = oscillator_f64;
        out->flags = CHIRP_NATIVE_SOURCE;
    } else {
        s->gain = &v[0];
        s->current = chirp_value_number(&v[0]);
        out->process_f32 = gain_f32;
        out->process_f64 = gain_f64;
    }
    return CHIRP_OK;
}
chirp_context *chirp_context_create(chirp_error *e) {
    chirp_runtime_error(e, CHIRP_OK, 0, 0, NULL, NULL, NULL);
    chirp_context *ctx = calloc(1, sizeof *ctx);
    if (!ctx) {
        chirp_runtime_error(e, CHIRP_ERR_MEMORY, 0, 0, NULL, NULL, "context allocation failed");
        return NULL;
    }
    const chirp_param_spec osc[] = {{"freq", CHIRP_PARAM_NUMBER, 0, 0, 192000, 440, NULL},
                                    {"amplitude", CHIRP_PARAM_NUMBER, 0, -16, 16, 1, NULL},
                                    {"slew", CHIRP_PARAM_NUMBER, 0, 0, 60, 0, NULL}};
    const chirp_param_spec gain[] = {{"value", CHIRP_PARAM_NUMBER, 0, -16, 16, 1, NULL},
                                     {"slew", CHIRP_PARAM_NUMBER, 0, 0, 60, 0, NULL}};
    chirp_operator_spec a = {"oscillator", osc, 3, audio_create, (void *)(uintptr_t)1, NULL};
    chirp_operator_spec b = {"gain", gain, 2, audio_create, NULL, NULL};
    if (chirp_context_register(ctx, &a, e) != CHIRP_OK ||
        chirp_context_register(ctx, &b, e) != CHIRP_OK) {
        chirp_context_destroy(ctx);
        return NULL;
    }
    return ctx;
}
