#include "test.h"
void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
void *__real_realloc(void *, size_t);
void __real_free(void *);
static size_t calls, fail_at, outstanding;
static int watching, forbidden;
static int reject(void) {
    if (forbidden)
        _Exit(91);
    return watching && ++calls == fail_at;
}
void *__wrap_malloc(size_t n) {
    if (reject())
        return NULL;
    void *p = __real_malloc(n);
    if (p)
        ++outstanding;
    return p;
}
void *__wrap_calloc(size_t n, size_t s) {
    if (reject())
        return NULL;
    void *p = __real_calloc(n, s);
    if (p)
        ++outstanding;
    return p;
}
void *__wrap_realloc(void *p, size_t n) {
    if (reject())
        return NULL;
    void *q = __real_realloc(p, n);
    if (q && !p)
        ++outstanding;
    return q;
}
void __wrap_free(void *p) {
    if (forbidden && p)
        _Exit(92);
    if (p)
        --outstanding;
    __real_free(p);
}
static void fixture(void) {
    chirp_error e;
    chirp_context *ctx = chirp_context_create(&e);
    chirp_control *hz = NULL;
    chirp_program *p = NULL;
    if (!ctx)
        goto done;
    hz = chirp_control_create(440, 20, 20000, &e);
    if (!hz)
        goto done;
    CHECK(!chirp_context_bind_control(ctx, "hz", hz, &e));
    p = chirp_program_compile(
        ctx, "(pipeline (oscillator :freq @hz :amplitude .2 :slew .01) (gain :value .5))", NULL,
        &e);
    if (p) {
        float l[64], r[64];
        forbidden = 1;
        CHECK(!chirp_control_set(hz, 880));
        double target;
        CHECK(!chirp_control_get(hz, &target) && target == 880);
        CHECK(!chirp_program_process_f32(p, l, r, 64));
        forbidden = 0;
    } else
        CHECK(e.code == CHIRP_ERR_MEMORY);
done:
    chirp_program_destroy(p);
    chirp_context_destroy(ctx);
    chirp_control_release(hz);
}
int main(void) {
    watching = 1;
    fail_at = SIZE_MAX;
    calls = 0;
    fixture();
    size_t points = calls;
    watching = 0;
    CHECK(!outstanding);
    for (size_t point = 1; point <= points; ++point) {
        watching = 1;
        fail_at = point;
        calls = 0;
        fixture();
        watching = 0;
        CHECK(!outstanding);
        fixture();
        CHECK(!outstanding);
    }
    printf("%zu allocation failures, complete cleanup/retry, no callback allocations/frees\n",
           points);
    return 0;
}
