#include <chirp_runtime.h>
#include <memory>
int main() {
    std::unique_ptr<chirp_context, decltype(&chirp_context_destroy)> c(
        chirp_context_create(nullptr), chirp_context_destroy);
    if (!c)
        return 1;
    std::unique_ptr<chirp_program, decltype(&chirp_program_destroy)> p(
        chirp_program_compile(c.get(), "(gain :value .5)", nullptr, nullptr),
        chirp_program_destroy);
    if (!p)
        return 2;
    c.reset();
    float l[1] = {1}, r[1] = {2};
    return chirp_program_process_f32(p.get(), l, r, 1) || l[0] != .5f || r[0] != 1.0f;
}
