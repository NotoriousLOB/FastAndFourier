#include "test.h"
#include <pthread.h>
#include <stdatomic.h>
static const double targets[] = {1000.000000000001, 2000.125000000001, 3000.250000000002,
                                 4000.500000000003};
static _Atomic int start, finish;
static chirp_control *cell;
static int valid(double value) {
    for (size_t i = 0; i < sizeof targets / sizeof targets[0]; ++i)
        if (value == targets[i])
            return 1;
    return 0;
}
static void *writer(void *arg) {
    size_t id = (size_t)(uintptr_t)arg;
    while (!atomic_load_explicit(&start, memory_order_acquire)) {
    }
    for (size_t i = 0; i < 200000; ++i) {
        CHECK(!chirp_control_set(cell, targets[(i + id) % 4]));
        double value;
        CHECK(!chirp_control_get(cell, &value) && valid(value));
    }
    atomic_fetch_add(&finish, 1);
    return NULL;
}
typedef struct {
    const chirp_value *v;
} state;
static chirp_status pair(void *opaque, double *l, double *r, size_t n) {
    state *s = opaque;
    double a = chirp_value_number(&s->v[0]), b = chirp_value_number(&s->v[1]);
    CHECK(valid(a) && a == b);
    for (size_t i = 0; i < n; ++i) {
        l[i] = a;
        r[i] = b;
    }
    return CHIRP_OK;
}
static chirp_status factory(const chirp_program_config *cfg, const chirp_value *v, size_t n,
                            void *u, chirp_native_instance *out, chirp_error *e) {
    (void)cfg;
    (void)u;
    (void)e;
    CHECK(n == 2);
    state *s = malloc(sizeof *s);
    if (!s)
        return CHIRP_ERR_MEMORY;
    s->v = v;
    out->state = s;
    out->destroy = free;
    out->process_f64 = pair;
    out->flags = CHIRP_NATIVE_SOURCE;
    return CHIRP_OK;
}
int main(void) {
    cell = chirp_control_create(targets[0], 0, 10000, NULL);
    CHECK(cell);
    chirp_context *ctx = chirp_context_create(NULL);
    CHECK(ctx);
    CHECK(!chirp_context_bind_control(ctx, "a", cell, NULL) &&
          !chirp_context_bind_control(ctx, "alias", cell, NULL));
    chirp_param_spec schema[] = {{"left", CHIRP_PARAM_NUMBER, 1, 0, 10000, 0, NULL},
                                 {"right", CHIRP_PARAM_NUMBER, 1, 0, 10000, 0, NULL}};
    chirp_operator_spec op = {"test.pair", schema, 2, factory, NULL, NULL};
    CHECK(!chirp_context_register(ctx, &op, NULL));
    chirp_program_config cfg = chirp_program_config_default();
    cfg.precision = CHIRP_F64;
    chirp_program *p = compile_native(ctx, "(test.pair :left @a :right @alias)", &cfg);
    CHECK(chirp_program_control_count(p) == 1);
    chirp_context_destroy(ctx);
    pthread_t writers[3];
    for (size_t i = 0; i < 3; ++i)
        CHECK(!pthread_create(&writers[i], NULL, writer, (void *)(uintptr_t)i));
    atomic_store_explicit(&start, 1, memory_order_release);
    double l[32], r[32];
    size_t blocks = 0;
    do {
        CHECK(!chirp_program_process_f64(p, l, r, 32));
        CHECK(l[0] == r[0]);
        ++blocks;
    } while (atomic_load(&finish) != 3 || blocks < 100000);
    for (int i = 0; i < 3; ++i)
        CHECK(!pthread_join(writers[i], NULL));
    chirp_program_destroy(p);
    chirp_control_release(cell);
    printf("concurrent writers=3 blocks=%zu; exact double values and shared snapshots preserved\n",
           blocks);
    return 0;
}
