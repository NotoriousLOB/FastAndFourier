#include "test.h"
#ifndef CHIRP_TEST_NATIVE_ONLY
static float twice(float x) {
    return 2 * x;
}
static void legacy_bad(const char *source, const char *message) {
    faf_transform *t = chirp_compile(source);
    CHECK(!t);
    CHECK(faf_get_error()[0]);
    if (message)
        CHECK(strstr(faf_get_error(), message));
}
#endif
int main(void) {
#ifndef CHIRP_TEST_NATIVE_ONLY
    chirp_cleanup();
    CHECK(chirp_register_unary("test.twice", twice, NULL) >= 0);
    const char *bad[] = {"",
                         ")",
                         "(pipeline",
                         "(pipeline (fft :size 64)",
                         "(fft :size 64))",
                         "(fft :size 64) $",
                         "(test.twice 3)",
                         "(fx.echo :beats .75)",
                         "(pipeline (io.read-midi \"a.mid\") (phy.string :frequency 220))",
                         "unknown",
                         "(unknown)",
                         "(fft :size 64 :size 128)",
                         "(fft :size 1.5)",
                         "(fft :size 1e100)",
                         "(fft :size 2147483648)",
                         "(fft :size @n)",
                         "(test.twice :value 2)",
                         "(gain :value 1e)",
                         "(gain :value 44hz)",
                         "(gain :value 1e99999)",
                         "(gain :value 1e-99999)",
                         "(gain :value \"unterminated)",
                         "(gain :value \"bad\\q\")",
                         "(let F F F)",
                         "*"};
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; ++i)
        legacy_bad(bad[i], NULL);
    faf_transform *t = chirp_compile("; unicode in comments is fine\n(pipeline (test.twice))");
    CHECK(t);
    float in[128] = {0}, out[128];
    in[0] = .25f;
    CHECK(faf_execute_f32(t, out, in) == 0 && out[0] == .5f);
    faf_destroy_transform(t);
    t = chirp_compile("(fft :size 6.4e1)");
    CHECK(t && t->n == 64);
    faf_destroy_transform(t);
#endif
    chirp_context *ctx = chirp_context_create(NULL);
    CHECK(ctx);
    chirp_error e;
    const char *lexical_bad[]={"", ")", "(pipeline", "(oscillator))", "(oscillator) $",
        "(gain :value 1e)", "(gain :value 44hz)", "(gain :value 1e99999)",
        "(gain :value 1e-99999)", "(gain :value \"unterminated)", "(gain :value \"bad\\q\")"};
    for(size_t i=0;i<sizeof lexical_bad/sizeof lexical_bad[0];++i)
        CHECK(!chirp_program_compile(ctx,lexical_bad[i],NULL,&e)&&e.code!=CHIRP_OK);
    CHECK(!chirp_program_compile(ctx, "\n (oscillator :freq @)", NULL, &e));
    CHECK(e.code == CHIRP_ERR_SYNTAX && e.line == 2 && e.column > 1);
    CHECK(!chirp_program_compile(ctx, "(oscillator :freq @missing)", NULL, &e));
    CHECK(e.code == CHIRP_ERR_UNKNOWN && !strcmp(e.parameter, "freq"));
    CHECK(!chirp_program_compile(ctx, "(oscillator :frequncy 440)", NULL, &e));
    CHECK(e.code == CHIRP_ERR_UNKNOWN && !strcmp(e.parameter, "frequncy"));
    CHECK(!chirp_program_compile(ctx, "(oscillator :freq \"440\")", NULL, &e));
    CHECK(e.code == CHIRP_ERR_TYPE);
    CHECK(!chirp_program_compile(ctx, "(oscillator :freq)", NULL, &e));
    CHECK(e.code == CHIRP_ERR_TYPE);
    CHECK(!chirp_program_compile(ctx, "(oscillator 440)", NULL, &e));
    CHECK(e.code == CHIRP_ERR_ARGUMENT);
    CHECK(!chirp_program_compile(ctx, "(fft :size 64)", NULL, &e));
    CHECK(e.code == CHIRP_ERR_UNSUPPORTED);
    CHECK(!chirp_program_compile(ctx, "(oscillator :freq 30000)", NULL, &e));
    CHECK(e.code == CHIRP_ERR_RANGE && !strcmp(e.parameter, "freq"));
    char deep[2048];
    size_t at = 0;
    for (int i = 0; i < 140; ++i) {
        memcpy(deep + at, "(pipeline ", 10);
        at += 10;
    }
    memcpy(deep + at, "(gain)", 6);
    at += 6;
    for (int i = 0; i < 140; ++i)
        deep[at++] = ')';
    deep[at] = 0;
    CHECK(!chirp_program_compile(ctx, deep, NULL, &e) && e.code == CHIRP_ERR_LIMIT);
    char *many = malloc(70000);
    CHECK(many);
    at = 0;
    for (int i = 0; i < 4200; ++i) {
        memcpy(many + at, "(gain) ", 7);
        at += 7;
    }
    many[at] = 0;
    CHECK(!chirp_program_compile(ctx, many, NULL, &e) && e.code == CHIRP_ERR_LIMIT);
    free(many);
    chirp_context_destroy(ctx);
#ifndef CHIRP_TEST_NATIVE_ONLY
    chirp_cleanup();
#endif
    return 0;
}
