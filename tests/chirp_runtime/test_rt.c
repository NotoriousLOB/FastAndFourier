/* Linux/glibc interposition also catches allocations in dynamically linked libm.
 * Kept separate from sanitizers, which have their own allocator interceptors. */
#include "test.h"
#include <errno.h>
#include <unistd.h>
extern void *__libc_malloc(size_t);
extern void *__libc_calloc(size_t, size_t);
extern void *__libc_realloc(void *, size_t);
extern void *__libc_memalign(size_t, size_t);
extern void __libc_free(void *);
static int forbidden;
static void guard(void) {
    if (forbidden)
        _exit(91);
}
void *malloc(size_t n) {
    guard();
    return __libc_malloc(n);
}
void *calloc(size_t n, size_t s) {
    guard();
    return __libc_calloc(n, s);
}
void *realloc(void *p, size_t n) {
    guard();
    return __libc_realloc(p, n);
}
void free(void *p) {
    if (forbidden && p)
        _exit(92);
    __libc_free(p);
}
void *aligned_alloc(size_t a, size_t n) {
    guard();
    return __libc_memalign(a, n);
}
void *memalign(size_t a, size_t n) {
    guard();
    return __libc_memalign(a, n);
}
int posix_memalign(void **p, size_t a, size_t n) {
    guard();
    if (a < sizeof(void *) || (a & (a - 1)))
        return EINVAL;
    void *q = __libc_memalign(a, n);
    if (!q)
        return ENOMEM;
    *p = q;
    return 0;
}
int main(void) {
    for (int precision = 0; precision < 2; ++precision) {
        chirp_context *ctx = chirp_context_create(NULL);
        CHECK(ctx);
        chirp_control *hz = chirp_control_create(440, 20, 20000, NULL);
        CHECK(hz);
        CHECK(!chirp_context_bind_control(ctx, "hz", hz, NULL));
        chirp_program_config cfg = chirp_program_config_default();
        cfg.precision = (chirp_precision)precision;
        chirp_program *p = compile_native(
            ctx, "(pipeline (oscillator :freq @hz :slew .01) (gain :value .25 :slew .02))", &cfg);
        chirp_context_destroy(ctx);
        float fl[512], fr[512];
        double dl[512], dr[512], value;
        forbidden = 1;
        for (size_t i = 0; i < 20000; ++i) {
            if (chirp_control_set(hz, i & 1 ? 440 : 880) || chirp_control_get(hz, &value))
                _exit(93);
            size_t n = 1 + i % 512;
            chirp_status status = precision == CHIRP_F32 ? chirp_program_process_f32(p, fl, fr, n)
                                                         : chirp_program_process_f64(p, dl, dr, n);
            if (status != CHIRP_OK)
                _exit(94);
        }
        forbidden = 0;
        chirp_program_destroy(p);
        chirp_control_release(hz);
    }
    puts("first and repeated native processing/set/get: no allocations or frees, including dynamic "
         "code");
    return 0;
}
