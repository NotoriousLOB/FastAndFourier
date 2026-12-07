/* Offline render example. File IO is outside chirp_program_process. The host
 * binds two retained cells just as a hardware/control thread would. */
#include <chirp_runtime.h>
#include <chirp_io/wav.h>
#include <chirp_io/stdio.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int integer(const char *s, unsigned long minimum, unsigned long maximum,
                   unsigned long *out) {
    char *end;
    errno = 0;
    if (!s || !*s || *s == '-' || *s == '+')
        return 0;
    unsigned long n = strtoul(s, &end, 10);
    if (errno || *end || n < minimum || n > maximum)
        return 0;
    *out = n;
    return 1;
}
int main(int argc, char **argv) {
    unsigned long rate = 48000, block = 64;
    if (argc < 3 || argc > 5 || (argc > 3 && !integer(argv[3], 8000, 192000, &rate)) ||
        (argc > 4 && !integer(argv[4], 1, 512, &block))) {
        fprintf(stderr,
                "usage: chirp-control-render source.chirp output.wav [sample-rate [block-size]]\n");
        return 2;
    }
    FILE *input = fopen(argv[1], "rb");
    if (!input) {
        perror(argv[1]);
        return 1;
    }
    char *source = malloc(1048577);
    int result = 1;
    chirp_context *ctx = NULL;
    chirp_control *hz = NULL, *level = NULL;
    chirp_program *program = NULL;
    FILE *output = NULL;
    if (!source) {
        fclose(input);
        return 1;
    }
    size_t bytes = fread(source, 1, 1048577, input);
    int read_error = ferror(input);
    int close_error = fclose(input);
    if (read_error || close_error || bytes > 1048576 || memchr(source, 0, bytes)) {
        fprintf(stderr, "invalid/oversized source\n");
        goto done;
    }
    source[bytes] = 0;
    chirp_error error;
    ctx = chirp_context_create(&error);
    hz = chirp_control_create(440, 20, rate < 40000 ? (double)rate * .5 : 20000, &error);
    level = chirp_control_create(.2, 0, 1, &error);
    if (!ctx || !hz || !level)
        goto done;
    if (chirp_context_bind_control(ctx, "hz", hz, &error) ||
        chirp_context_bind_control(ctx, "level", level, &error))
        goto done;
    chirp_program_config config = chirp_program_config_default();
    config.sample_rate = (double)rate;
    config.max_block_size = block;
    program = chirp_program_compile(ctx, source, &config, &error);
    if (!program) {
        fprintf(stderr, "Chirp error %d at %zu:%zu: %s :%s: %s\n", error.code, error.line,
                error.column, error.operation, error.parameter, error.message);
        goto done;
    }
    chirp_context_destroy(ctx);
    ctx = NULL; /* plan + external retained cells survive */
    output = fopen(argv[2], "wb");
    if (!output) {
        perror(argv[2]);
        goto done;
    }
    cio_audio_desc desc = {(uint32_t)rate, 2, (uint64_t)rate * 4, CIO_FLOAT32};
    cio_wav_writer writer;
    if (cio_wav_writer_open(&writer, cio_stream_from_file(output), &desc, NULL, 0, NULL))
        goto done;
    float left[512], right[512], interleaved[1024];
    const float *planes[] = {left, right};
    for (uint64_t frame = 0; frame < desc.frames;) {
        if (frame == rate && chirp_control_set(hz, 880))
            goto done;
        if (frame == 2 * rate && chirp_control_set(hz, 660))
            goto done;
        if (frame == 3 * rate && chirp_control_set(level, .05))
            goto done;
        size_t count = block;
        uint64_t boundary = (frame / rate + 1) * rate;
        if ((uint64_t)count > boundary - frame)
            count = (size_t)(boundary - frame);
        memset(left, 0, count * sizeof *left);
        memset(right, 0, count * sizeof *right);
        if (chirp_program_process_f32(program, left, right, count)) {
            fprintf(stderr, "DSP error at frame %llu\n", (unsigned long long)frame);
            goto done;
        }
        if (cio_interleave_f32(interleaved, planes, count, 2) ||
            cio_wav_write_f32(&writer, interleaved, count))
            goto done;
        frame += count;
    }
    if (cio_wav_writer_finish(&writer))
        goto done;
    result = 0;
    printf("rendered four seconds at %luHz; hz=440 -> 880 -> 660, level=.2 -> .05\n", rate);
done:
    if (output && fclose(output))
        result = 1;
    chirp_program_destroy(program);
    chirp_context_destroy(ctx);
    chirp_control_release(hz);
    chirp_control_release(level);
    free(source);
    return result;
}
