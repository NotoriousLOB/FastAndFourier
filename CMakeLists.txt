cmake_minimum_required(VERSION 3.18)
project(FastAndFourier VERSION 1.3.0 LANGUAGES C CXX)

# C Standard
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The native compiler/control runtime can be built without the POSIX VM/JIT.
option(FAF_RUNTIME_ONLY "Build only the native Chirp compiler/control runtime" OFF)
if(FAF_RUNTIME_ONLY)
    include(cmake/ChirpRuntimeOnly.cmake)
    return()
endif()

# Build options
option(BUILD_TESTS "Build test suite" ON)
option(BUILD_BENCHMARKS "Build benchmarks" ON)
option(BUILD_EXAMPLES "Build examples" ON)
option(BUILD_DOCS "Build documentation" ON)
option(FAF_BUILD_CHIRP_FUZZER "Build Clang libFuzzer native compiler harness" OFF)
option(FAF_ENABLE_NATIVE "Enable host-specific ISA flags for local benchmarks" OFF)
option(FAF_FETCH_TEST_DEPS "Allow pinned GoogleTest download" OFF)
option(FAF_BUILD_CHIRP_TESTS "Build dependency-free Chirp runtime tests" ${PROJECT_IS_TOP_LEVEL})
option(ENABLE_COVERAGE "Enable code coverage" OFF)
option(ENABLE_CUDA "Enable CUDA support" OFF)
option(ENABLE_FP8 "Enable FP8 precision" ON)
option(ENABLE_FP16 "Enable FP16 precision" ON)
option(ENABLE_ASAN "Enable AddressSanitizer" OFF)
option(ENABLE_UBSAN "Enable UndefinedBehaviorSanitizer" OFF)
option(ENABLE_TSAN "Enable ThreadSanitizer" OFF)
option(ENABLE_MSAN "Enable MemorySanitizer" OFF)
option(ENABLE_WERROR "Treat compiler warnings as errors" OFF)
option(FASTANDFOURIER_SINGLE_HEADER "Build single-header fallback mode" OFF)
option(FASTANDFOURIER_PRECOMPILE "Pre-generate codelets for common N" OFF)

if(ENABLE_TSAN AND (ENABLE_ASAN OR ENABLE_UBSAN OR ENABLE_MSAN))
    message(FATAL_ERROR "ENABLE_TSAN is mutually exclusive with ASan/UBSan/MSan")
endif()
if(ENABLE_MSAN AND (ENABLE_ASAN OR ENABLE_TSAN))
    message(FATAL_ERROR "ENABLE_MSAN is mutually exclusive with ASan/TSan")
endif()

set(_FAF_SANITIZER_FLAGS "")
if(ENABLE_ASAN)
    list(APPEND _FAF_SANITIZER_FLAGS -fsanitize=address)
endif()
if(ENABLE_UBSAN)
    list(APPEND _FAF_SANITIZER_FLAGS -fsanitize=undefined)
endif()
if(ENABLE_TSAN)
    list(APPEND _FAF_SANITIZER_FLAGS -fsanitize=thread)
endif()
if(ENABLE_MSAN)
    list(APPEND _FAF_SANITIZER_FLAGS -fsanitize=memory)
endif()
if(_FAF_SANITIZER_FLAGS)
    add_compile_options(${_FAF_SANITIZER_FLAGS} -fno-omit-frame-pointer)
    add_link_options(${_FAF_SANITIZER_FLAGS})
endif()
if(ENABLE_WERROR)
    add_compile_options(-Werror)
endif()

# Include CMake modules for feature detection
include(CheckCSourceRuns)
include(CheckCSourceCompiles)
include(CMakePackageConfigHelpers)

# Architecture detection
set(ARCH_NAME "Unknown")
set(ARCH_X86_64 FALSE)
set(ARCH_AARCH64 FALSE)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set(ARCH_X86_64 TRUE)
    set(ARCH_NAME "x86_64")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(ARCH_AARCH64 TRUE)
    set(ARCH_NAME "aarch64")
endif()

# Keep caller build-type flags and IEEE behavior. Sanitizers are explicit.
add_compile_options(-Wall -Wextra -Wpedantic)
set(_FAF_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS}")
if(FAF_ENABLE_NATIVE)
    set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} -march=native")
endif()

# Coverage flags
if(ENABLE_COVERAGE)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} --coverage -fprofile-arcs -ftest-coverage")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} --coverage")
endif()

# Architecture-specific flags
if(ARCH_X86_64)
    add_compile_definitions(FAF_ARCH_X86_64)
    
    # Check for AVX512
    check_c_source_compiles("
        #include <immintrin.h>
        int main() { __m512i a = _mm512_set1_epi32(0); return 0; }
    " HAVE_AVX512)
    if(HAVE_AVX512)
        add_compile_definitions(FAF_HAVE_AVX512)
    endif()
    
    # Check for AVX2
    check_c_source_compiles("
        #include <immintrin.h>
        int main() { __m256i a = _mm256_set1_epi32(0); return 0; }
    " HAVE_AVX2)
    if(HAVE_AVX2)
        add_compile_definitions(FAF_HAVE_AVX2)
    endif()
    
    # Check for SSE4.2
    check_c_source_compiles("
        #include <nmmintrin.h>
        int main() { int a = 0; return _mm_popcnt_u32(a); }
    " HAVE_SSE42)
    if(HAVE_SSE42)
        add_compile_definitions(FAF_HAVE_SSE42)
    endif()
    
elseif(ARCH_AARCH64)
    add_compile_definitions(FAF_ARCH_AARCH64)
    
    # Check for SVE
    check_c_source_compiles("
        #include <arm_sve.h>
        int main() { svint32_t a = svdup_s32(0); return 0; }
    " HAVE_SVE)
    if(HAVE_SVE)
        add_compile_definitions(FAF_HAVE_SVE)
    endif()
    
    # Check for NEON
    check_c_source_compiles("
        #include <arm_neon.h>
        int main() { int32x4_t a = vdupq_n_s32(0); return 0; }
    " HAVE_NEON)
    if(HAVE_NEON)
        add_compile_definitions(FAF_HAVE_NEON)
    endif()
endif()

set(CMAKE_REQUIRED_FLAGS "${_FAF_REQUIRED_FLAGS}")

# CUDA setup
set(CUDA_FOUND FALSE)
if(ENABLE_CUDA)
    # For CMake 3.18+, use CUDAToolkit and enable_language properly
    include(CheckLanguage)
    check_language(CUDA)
    
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CUDA_FOUND TRUE)
        add_compile_definitions(FAF_HAVE_CUDA)
        
        # Set CUDA architectures if not specified
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89 90)
        endif()
        
        # CUDA-specific flags
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 -use_fast_math --expt-relaxed-constexpr")
    else()
        message(WARNING "CUDA requested but not found. Disabling CUDA support.")
    endif()
endif()

# Precision levels
if(ENABLE_FP8)
    add_compile_definitions(FAF_ENABLE_FP8)
endif()
if(ENABLE_FP16)
    add_compile_definitions(FAF_ENABLE_FP16)
    if(CUDA_FOUND)
        set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DFAF_ENABLE_FP16")
    endif()
endif()
add_compile_definitions(FAF_ENABLE_FP32)
add_compile_definitions(FAF_ENABLE_FP64)

# Single-header fallback mode (disables JIT, uses VM only)
if(FASTANDFOURIER_SINGLE_HEADER)
    add_compile_definitions(FAF_SINGLE_HEADER)
    message(STATUS "Single-header mode: JIT disabled, VM only")
endif()

# Include directories


# Source files
set(FAF_CORE_SOURCES
    src/faf_core.c
    src/faf_vm.c
    src/faf_transforms.c
    src/faf_twiddles.c
    src/faf_wavelets.c
    src/faf_dwt_fir.c
    src/faf_rfft.c
    src/faf_bluestein.c
    src/faf_fft_stage.c
    src/faf_pipeline.c
    src/chirp.c
    src/chirp_runtime.c
    src/chirp_parser.c
    src/chirp_compile_native.c
    src/chirp_builtins.c
    src/faf_cwt.c
    src/faf_cwt_wavelets.c
    src/faf_cwt_kernels.c
    src/faf_fft_kernels.c
    src/faf_fft_splitradix.c
    src/faf_fft_rader.c
)

set(FAF_X86_SOURCES
    src/arch/x86/faf_x86_sse.c
    src/arch/x86/faf_x86_avx2.c
    src/arch/x86/faf_x86_avx512.c
    src/arch/x86/faf_cwt_avx2.c
)

set(FAF_ARM_SOURCES
    src/arch/arm/faf_arm_neon.c
    src/arch/arm/faf_arm_sve.c
    src/arch/arm/faf_cwt_neon.c
    src/arch/arm/faf_fft_stage_neon.c
)

set(FAF_CUDA_SOURCES
    src/arch/cuda/faf_cuda.cu
)

set(FAF_JIT_SOURCES
    src/jit/faf_jit.c
)

# Architecture-specific source selection
if(ARCH_X86_64)
    list(APPEND FAF_CORE_SOURCES ${FAF_X86_SOURCES})
elseif(ARCH_AARCH64)
    list(APPEND FAF_CORE_SOURCES ${FAF_ARM_SOURCES})
endif()

if(CUDA_FOUND)
    list(APPEND FAF_CORE_SOURCES ${FAF_CUDA_SOURCES})
endif()

list(APPEND FAF_CORE_SOURCES ${FAF_JIT_SOURCES})

# Main library
add_library(fastandfourier STATIC ${FAF_CORE_SOURCES})
add_library(FastAndFourier::fastandfourier ALIAS fastandfourier)
target_include_directories(fastandfourier PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include> PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(FAF_ENABLE_NATIVE)
    target_compile_options(fastandfourier PRIVATE -march=native)
endif()
# The new parser/control code is strict C11 with checked finite arithmetic.
set_source_files_properties(src/chirp.c src/chirp_runtime.c src/chirp_parser.c src/chirp_compile_native.c PROPERTIES
    COMPILE_DEFINITIONS _POSIX_C_SOURCE=200809L
    COMPILE_OPTIONS "-std=c11;-fno-fast-math;-Werror")

# Set library properties
set_target_properties(fastandfourier PROPERTIES
    CHIRP_RUNTIME_API 1
    FAF_TRANSFORMS 1
    EXPORT_PROPERTIES "CHIRP_RUNTIME_API;FAF_TRANSFORMS"
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
    PUBLIC_HEADER "include/faf.h;include/fastandfourier.h;include/chirp.h;include/chirp_runtime.h;include/chirp_builtins.h"
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON
)

# Link libraries
if(CUDA_FOUND)
    target_link_libraries(fastandfourier PUBLIC CUDA::toolkit)
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(fastandfourier PUBLIC m dl pthread)
elseif(APPLE)
    target_link_libraries(fastandfourier PUBLIC m pthread)
endif()

# Some C11 targets need libatomic even to report that 64-bit cells are not
# lock-free. Keep that dependency explicit and transitive for static users.
check_c_source_compiles("#include <stdatomic.h>\n#include <stdint.h>\nint main(void){_Atomic uint64_t x=0; atomic_store(&x,1); return (int)atomic_load(&x)+atomic_is_lock_free(&x);}" FAF_ATOMICS_LINK)
if(NOT FAF_ATOMICS_LINK)
    find_library(FAF_ATOMIC_LIBRARY atomic REQUIRED)
    target_link_libraries(fastandfourier PUBLIC "${FAF_ATOMIC_LIBRARY}")
endif()

# Examples
if(BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# Tests
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(FAF_BUILD_CHIRP_TESTS)
    enable_testing()
    add_subdirectory(tests/chirp_runtime)
endif()

if(FAF_BUILD_CHIRP_FUZZER)
    if(NOT CMAKE_C_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "FAF_BUILD_CHIRP_FUZZER requires Clang")
    endif()
    target_compile_options(fastandfourier PRIVATE -fsanitize=fuzzer-no-link,address,undefined -fno-omit-frame-pointer)
    add_executable(fuzz_chirp_program tests/chirp_runtime/fuzz/fuzz_program.c)
    target_link_libraries(fuzz_chirp_program PRIVATE fastandfourier)
    target_compile_options(fuzz_chirp_program PRIVATE -fsanitize=fuzzer,address,undefined)
    target_link_options(fuzz_chirp_program PRIVATE -fsanitize=fuzzer,address,undefined)
endif()

# Benchmarks
if(BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# Documentation
if(BUILD_DOCS)
    find_package(Doxygen QUIET)
    if(DOXYGEN_FOUND)
        configure_file(${CMAKE_SOURCE_DIR}/docs/Doxyfile.in 
                       ${CMAKE_BINARY_DIR}/Doxyfile @ONLY)
        add_custom_target(docs
            COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_BINARY_DIR}/Doxyfile
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
            COMMENT "Generating API documentation with Doxygen"
            VERBATIM
        )
    endif()
endif()

# Install
include(GNUInstallDirs)
install(TARGETS fastandfourier EXPORT FastAndFourierTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    PUBLIC_HEADER DESTINATION include
)

# Relocatable installed targets; retain the original package/version names.
set(FAF_TRANSFORMS_FOUND TRUE)
configure_package_config_file(cmake/FastAndFourierConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/FastAndFourierConfig.cmake"
    INSTALL_DESTINATION lib/cmake/FastAndFourier)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/FastAndFourierConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(EXPORT FastAndFourierTargets NAMESPACE FastAndFourier:: DESTINATION lib/cmake/FastAndFourier)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/FastAndFourierConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/FastAndFourierConfigVersion.cmake"
    cmake/fastandfourier-config.cmake DESTINATION lib/cmake/FastAndFourier)

# Print configuration summary
message(STATUS "")
message(STATUS "FastAndFourier Configuration:")
message(STATUS "  Version: ${PROJECT_VERSION}")
message(STATUS "  Architecture: ${ARCH_NAME}")
message(STATUS "  CUDA support: ${CUDA_FOUND}")
if(CUDA_FOUND)
    message(STATUS "  CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()
message(STATUS "  FP8 precision: ${ENABLE_FP8}")
message(STATUS "  FP16 precision: ${ENABLE_FP16}")
message(STATUS "  Build tests: ${BUILD_TESTS}")
message(STATUS "  Build benchmarks: ${BUILD_BENCHMARKS}")
message(STATUS "  Code coverage: ${ENABLE_COVERAGE}")
message(STATUS "  AVX512: ${HAVE_AVX512}")
message(STATUS "  AVX2: ${HAVE_AVX2}")
message(STATUS "  SSE4.2: ${HAVE_SSE42}")
message(STATUS "")


install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE" DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/FastAndFourier)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ChirpDSP.cmake")
