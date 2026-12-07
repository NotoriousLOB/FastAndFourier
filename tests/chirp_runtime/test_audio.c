#include "test.h"
#include <float.h>
static void oracle(double sr, chirp_precision precision) {
    chirp_context *ctx = chirp_context_create(NULL);
    CHECK(ctx);
    chirp_control *hz = chirp_control_create(440, 20, 20000, NULL);
    CHECK(hz);
    CHECK(chirp_context_bind_control(ctx, "hz", hz, NULL) == CHIRP_OK);
    chirp_program_config cfg = chirp_program_config_default();
    cfg.sample_rate = sr;
    cfg.precision = precision;
    cfg.max_block_size = 4096;
    chirp_program *p = compile_native(
        ctx, "(pipeline (oscillator :freq @hz :amplitude .25) (gain :value .5))", &cfg);
    CHECK(chirp_program_node_count(p) == 2 && chirp_program_control_count(p) == 1);
    chirp_context_destroy(ctx);
    union {
        double d[4096];
        float f[8192];
    } l, r;
    size_t offset = 0;
    const size_t sizes[] = {1, 3, 63, 127, 512, 1000};
    for (size_t b = 0; b < sizeof sizes / sizeof sizes[0]; ++b) {
        size_t n = sizes[b];
        chirp_status s = precision == CHIRP_F32 ? chirp_program_process_f32(p, l.f, r.f, n)
                                                : chirp_program_process_f64(p, l.d, r.d, n);
        CHECK(s == CHIRP_OK);
        for (size_t i = 0; i < n; ++i) {
            double expected = .125 * sin(6.2831853071795864769 * (double)(offset + i) * 440 / sr);
            double value = precision == CHIRP_F32 ? (double)l.f[i] : l.d[i];
            CHECK(fabs(value - expected) < (precision == CHIRP_F32 ? 2e-7 : 3e-12));
            CHECK(precision == CHIRP_F32 ? l.f[i] == r.f[i] : l.d[i] == r.d[i]);
        }
        offset += n;
    }
    CHECK(chirp_control_set(hz, 880) == CHIRP_OK);
    CHECK((precision == CHIRP_F32 ? chirp_program_process_f32(p, l.f, r.f, 512)
                                  : chirp_program_process_f64(p, l.d, r.d, 512)) == CHIRP_OK);
    for (size_t i = 0; i < 512; ++i) {
        double expected =
            .125 * sin(6.2831853071795864769 * ((double)offset * 440 + (double)i * 880) / sr);
        CHECK(fabs((precision == CHIRP_F32 ? (double)l.f[i] : l.d[i]) - expected) <
              (precision == CHIRP_F32 ? 2e-7 : 5e-12));
    }
    chirp_program_destroy(p);
    chirp_control_release(hz);
}
static void smoothing(void) {
    chirp_context *ctx = chirp_context_create(NULL);
    CHECK(ctx);
    chirp_control *gain = chirp_control_create(0, 0, 1, NULL),
                  *slew = chirp_control_create(.01, 0, 1, NULL);
    CHECK(gain && slew);
    CHECK(!chirp_context_bind_control(ctx, "g", gain, NULL));
    CHECK(!chirp_context_bind_control(ctx, "s", slew, NULL));
    chirp_program_config cfg = chirp_program_config_default();
    cfg.precision = CHIRP_F64;
    chirp_program *p = compile_native(ctx, "(gain :value @g :slew @s)", &cfg);
    double l[256], r[256];
    for (int i = 0; i < 256; ++i) {
        l[i] = 1;
        r[i] = .5;
    }
    CHECK(!chirp_control_set(gain, 1));
    CHECK(!chirp_program_process_f64(p, l, r, 256));
    for (int i = 0; i < 256; ++i) {
        double expected = -expm1(-(double)(i + 1) / 480.0);
        CHECK(fabs(l[i] - expected) < 3e-14 && fabs(r[i] - expected * .5) < 3e-14);
    }
    CHECK(!chirp_control_set(slew, 0));
    l[0] = r[0] = 1;
    CHECK(!chirp_program_process_f64(p, l, r, 1));
    CHECK(l[0] == 1 && r[0] == 1);
    l[0] = NAN;
    CHECK(chirp_program_process_f64(p, l, r, 1) == CHIRP_ERR_NUMERIC && isnan(l[0]));
    CHECK(chirp_program_process_f64(p, l, l, 1) == CHIRP_ERR_ARGUMENT);
    CHECK(chirp_program_process_f32(p, (float *)l, (float *)r, 1) == CHIRP_ERR_ARGUMENT);
    CHECK(chirp_program_process_f64(p, NULL, NULL, 0) == CHIRP_OK);
    CHECK(chirp_program_process_f64(p, l, r, 513) == CHIRP_ERR_LIMIT);
    chirp_program_destroy(p);
    chirp_context_destroy(ctx);
    chirp_control_release(gain);
    chirp_control_release(slew);
}
static void partitions(void) {
    chirp_context *ctx = chirp_context_create(NULL);
    CHECK(ctx);
    chirp_program_config cfg = chirp_program_config_default();
    cfg.max_block_size = 4096;
    cfg.precision = CHIRP_F64;
    chirp_program *a = compile_native(ctx, "(oscillator :freq 997 :slew .02)", &cfg),
                  *b = compile_native(ctx, "(oscillator :freq 997 :slew .02)", &cfg);
    double al[4096], ar[4096], bl[4096], br[4096];
    CHECK(!chirp_program_process_f64(a, al, ar, 4096));
    for (size_t offset = 0; offset < 4096;) {
        size_t n = 127;
        if (n > 4096 - offset)
            n = 4096 - offset;
        CHECK(!chirp_program_process_f64(b, bl + offset, br + offset, n));
        offset += n;
    }
    CHECK(!memcmp(al, bl, sizeof al) && !memcmp(ar, br, sizeof ar));
    chirp_program_destroy(a);
    chirp_program_destroy(b);
    chirp_context_destroy(ctx);
}
static void overflow(void) {
    chirp_context *ctx = chirp_context_create(NULL);
    CHECK(ctx);
    chirp_program *p = compile_native(ctx, "(gain :value 16)", NULL);
    float l[1] = {FLT_MAX}, r[1] = {FLT_MAX};
    CHECK(chirp_program_process_f32(p, l, r, 1) == CHIRP_ERR_NUMERIC);
    CHECK(l[0] == FLT_MAX && r[0] == FLT_MAX);
    l[0] = r[0] = 1;
    CHECK(!chirp_program_process_f32(p, l, r, 1) && l[0] == 16 && r[0] == 16);
    chirp_program_destroy(p);
    chirp_context_destroy(ctx);
}
static void frequency_slew(void) {
    chirp_context *ctx = chirp_context_create(NULL);
    chirp_control *hz = chirp_control_create(220, 20, 20000, NULL);
    CHECK(ctx && hz && !chirp_context_bind_control(ctx, "hz", hz, NULL));
    chirp_program_config cfg = chirp_program_config_default();
    cfg.precision = CHIRP_F64;
    chirp_program *p = compile_native(ctx, "(oscillator :freq @hz :slew .01)", &cfg);
    CHECK(!chirp_control_set(hz, 880));
    double l[256], r[256], alpha = -expm1(-1.0 / 480), decay = 1 - alpha;
    CHECK(!chirp_program_process_f64(p, l, r, 256));
    for (int i = 0; i < 256; ++i) {
        double sum = 880.0 * i + (220.0 - 880) * decay * -expm1(-(double)i / 480) / alpha;
        double expected = sin(6.2831853071795864769 * sum / 48000);
        CHECK(fabs(l[i] - expected) < 3e-11 && l[i] == r[i]);
    }
    chirp_program_destroy(p);
    chirp_context_destroy(ctx);
    chirp_control_release(hz);
}
int main(void) {
    double rates[] = {44100, 48000, 96000, 192000};
    for (size_t i = 0; i < 4; ++i) {
        oracle(rates[i], CHIRP_F32);
        oracle(rates[i], CHIRP_F64);
    }
    smoothing();
    partitions();
    overflow();
    frequency_slew();
    return 0;
}
