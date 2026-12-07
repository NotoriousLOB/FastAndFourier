#include <chirp_runtime.h>
#include <math.h>
int main(void) {
    chirp_context *ctx = chirp_context_create(0);
    chirp_control *hz = chirp_control_create(440, 20, 20000, 0);
    if (!ctx || !hz || chirp_context_bind_control(ctx, "hz", hz, 0))
        return 1;
    chirp_program *p = chirp_program_compile(ctx, "(oscillator :freq @hz)", 0, 0);
    chirp_context_destroy(ctx);
    if (!p)
        return 2;
    float l[64], r[64];
    if (chirp_control_set(hz, 880) || chirp_program_process_f32(p, l, r, 64))
        return 3;
    for (int i = 0; i < 64; ++i)
        if (!isfinite(l[i]) || l[i] != r[i])
            return 4;
    chirp_program_destroy(p);
    chirp_control_release(hz);
    return 0;
}
