#include "chirp_runtime.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size > 8192)
        return 0;
    char *source = malloc(size + 1);
    if (!source)
        return 0;
    memcpy(source, data, size);
    source[size] = 0;
    chirp_context *ctx = chirp_context_create(NULL);
    chirp_control *hz = chirp_control_create(440, 20, 20000, NULL);
    if (ctx && hz && chirp_context_bind_control(ctx, "hz", hz, NULL) == CHIRP_OK) {
        chirp_program_config cfg = chirp_program_config_default();
        cfg.max_block_size = 64;
        cfg.max_nodes = 32;
        cfg.max_controls = 4;
        cfg.precision = size && (data[0] & 1) ? CHIRP_F64 : CHIRP_F32;
        chirp_program *p = chirp_program_compile(ctx, source, &cfg, NULL);
        free(source);
        source = NULL;
        if (p) {
            float fl[64] = {0}, fr[64] = {0};
            double dl[64] = {0}, dr[64] = {0};
            if (cfg.precision == CHIRP_F32)
                (void)chirp_program_process_f32(p, fl, fr, 64);
            else
                (void)chirp_program_process_f64(p, dl, dr, 64);
            chirp_program_destroy(p);
        }
    }
    chirp_context_destroy(ctx);
    chirp_control_release(hz);
    free(source);
    return 0;
}
