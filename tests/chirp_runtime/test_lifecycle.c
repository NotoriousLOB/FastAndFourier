#include "test.h"
typedef struct {
    int states, users, creates, mode;
    void *last;
} fixture;
typedef struct {
    fixture *owner;
    const chirp_value *v;
} state;
static void destroy_state(void *opaque) {
    state *s = opaque;
    CHECK(s && s->owner->users == 0);
    CHECK(!strcmp(s->v[1].string, "knob\n\"one\\two"));
    ++s->owner->states;
    free(s);
}
static void destroy_user(void *opaque) {
    fixture *f = opaque;
    ++f->users;
}
static chirp_status process(void *opaque, float *l, float *r, size_t n) {
    state *s = opaque;
    CHECK(!strcmp(s->v[1].string, "knob\n\"one\\two"));
    double value = chirp_value_number(&s->v[0]);
    for (size_t i = 0; i < n; ++i) {
        l[i] = (float)value;
        r[i] = (float)-value;
    }
    return CHIRP_OK;
}
static chirp_status factory(const chirp_program_config *cfg, const chirp_value *v, size_t n,
                            void *user, chirp_native_instance *out, chirp_error *e) {
    fixture *f = user;
    (void)cfg;
    (void)e;
    CHECK(n == 2);
    ++f->creates;
    if (f->mode == 3) {
        out->state = f;
        out->destroy = destroy_state;
        return CHIRP_OK;
    }
    state *s;
    if (f->mode == 2 && f->last)
        s = f->last;
    else {
        s = malloc(sizeof *s);
        if (!s)
            return CHIRP_ERR_MEMORY;
        s->owner = f;
        s->v = v;
        f->last = s;
    }
    out->state = s;
    out->destroy = destroy_state;
    out->process_f32 = process;
    out->flags = CHIRP_NATIVE_SOURCE;
    if (f->mode == 1)
        return CHIRP_ERR_MEMORY;
    return CHIRP_OK;
}
static void one(int mode, int double_precision) {
    fixture f = {0};
    f.mode = mode;
    chirp_context *ctx = chirp_context_create(NULL);
    CHECK(ctx);
    char name[] = "test.capture", parameter[] = "amount";
    chirp_param_spec params[] = {{parameter, CHIRP_PARAM_NUMBER, 0, -10, 10, 2, NULL},
                                 {"path", CHIRP_PARAM_STRING, 1, 0, 0, 0, NULL}};
    chirp_operator_spec spec = {name, params, 2, factory, &f, destroy_user};
    chirp_error e;
    CHECK(chirp_context_register(ctx, &spec, &e) == CHIRP_OK);
    name[0] = 'X';
    parameter[0] = 'X';
    spec.name = "test.other";
    spec.destroy_user = NULL;
    CHECK(chirp_context_register(ctx, &spec, &e) == CHIRP_ERR_STATE && f.users == 0);
    spec.name = "fft";
    spec.user = NULL;
    CHECK(chirp_context_register(ctx, &spec, &e) == CHIRP_ERR_ARGUMENT);
    chirp_program_config cfg = chirp_program_config_default();
    cfg.precision = double_precision ? CHIRP_F64 : CHIRP_F32;
    const char *source = mode == 2 ? "(pipeline (test.capture :path \"knob\\n\\\"one\\\\two\") "
                                     "(test.capture :path \"knob\\n\\\"one\\\\two\"))"
                                   : "(test.capture :path \"knob\\n\\\"one\\\\two\")";
    chirp_program *p = chirp_program_compile(ctx, source, &cfg, &e);
    if (mode || double_precision) {
        CHECK(!p);
        CHECK(e.code == (mode == 1 ? CHIRP_ERR_MEMORY
                         : mode    ? CHIRP_ERR_STATE
                                   : CHIRP_ERR_UNSUPPORTED));
        CHECK(f.states == (mode == 3 ? 0 : 1));
        chirp_context_destroy(ctx);
        CHECK(f.users == 1);
    } else {
        CHECK(p);
        chirp_context_destroy(ctx);
        CHECK(!f.users && !f.states);
        float l[16], r[16];
        CHECK(!chirp_program_process_f32(p, l, r, 16));
        CHECK(l[0] == 2 && r[0] == -2);
        chirp_program_destroy(p);
        CHECK(f.states == 1 && f.users == 1);
    }
}
int main(void) {
    for (int mode = 0; mode < 4; ++mode)
        one(mode, 0);
    one(0, 1);
    chirp_error e;
    CHECK(!chirp_control_create(NAN, 0, 1, &e) && e.code == CHIRP_ERR_RANGE);
    CHECK(!chirp_control_create(0, 1, 0, &e));
    chirp_control *c = chirp_control_create(440, 20, 20000, NULL);
    CHECK(c);
    double value, lo, hi;
    CHECK(!chirp_control_get(c, &value) && value == 440);
    CHECK(chirp_control_set(c, NAN) == CHIRP_ERR_NUMERIC);
    CHECK(chirp_control_set(c, INFINITY) == CHIRP_ERR_NUMERIC);
    CHECK(chirp_control_set(c, 10) == CHIRP_ERR_RANGE);
    CHECK(!chirp_control_get(c, &value) && value == 440);
    CHECK(!chirp_control_range(c, &lo, &hi) && lo == 20 && hi == 20000);
    chirp_context *ctx = chirp_context_create(NULL);
    CHECK(ctx);
    CHECK(!chirp_context_bind_control(ctx, "hz", c, NULL));
    CHECK(chirp_context_bind_control(ctx, "hz", c, &e) == CHIRP_ERR_STATE);
    chirp_control *alias = chirp_context_find_control(ctx, "hz");
    CHECK(alias == c);
    chirp_context_destroy(ctx);
    chirp_control_release(c);
    CHECK(!chirp_control_set(alias, 880));
    chirp_control_release(alias);
    chirp_program_config cfg = chirp_program_config_default();
    ctx = chirp_context_create(NULL);
    CHECK(ctx);
    c = chirp_control_create(440, 20, 50000, NULL);
    CHECK(c && !chirp_context_bind_control(ctx, "hz", c, NULL));
    CHECK(!chirp_program_compile(ctx, "(oscillator :freq @hz)", &cfg, &e) &&
          e.code == CHIRP_ERR_RANGE);
    cfg.max_nodes = 1;
    CHECK(!chirp_program_compile(ctx, "(pipeline (oscillator) (gain))", &cfg, &e) &&
          e.code == CHIRP_ERR_LIMIT);
    cfg = chirp_program_config_default();
    cfg.sample_rate = NAN;
    CHECK(!chirp_program_compile(ctx, "(oscillator)", &cfg, &e) && e.code == CHIRP_ERR_ARGUMENT);
    chirp_context_destroy(ctx);
    chirp_control_release(c);
    return 0;
}
