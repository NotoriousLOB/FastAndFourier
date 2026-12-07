# Portable, independently installable ChirpRuntime component. The transform VM
# remains in the normal build; it is never advertised by this configuration.
include(GNUInstallDirs)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ChirpInstall.cmake")
chirp_install_rpath()
include(CMakePackageConfigHelpers)
include(CheckCSourceCompiles)
option(FAF_BUILD_CHIRP_TESTS "Build dependency-free native Chirp tests" ${PROJECT_IS_TOP_LEVEL})
set(CMAKE_C_EXTENSIONS OFF)
add_library(fastandfourier src/chirp_runtime.c src/chirp_parser.c src/chirp_compile_native.c)
add_library(FastAndFourier::fastandfourier ALIAS fastandfourier)
set_target_properties(fastandfourier PROPERTIES
    CHIRP_RUNTIME_API 1 FAF_TRANSFORMS 0
    EXPORT_PROPERTIES "CHIRP_RUNTIME_API;FAF_TRANSFORMS"
    POSITION_INDEPENDENT_CODE ON WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_include_directories(fastandfourier PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
if(MSVC)
    target_compile_options(fastandfourier PRIVATE /W4)
else()
    target_compile_options(fastandfourier PRIVATE -Wall -Wextra -Wpedantic -Werror -fno-fast-math)
endif()
if(UNIX)
    target_link_libraries(fastandfourier PUBLIC m)
endif()
check_c_source_compiles("#include <stdatomic.h>\n#include <stdint.h>\nint main(void){_Atomic uint64_t n=0;return (int)atomic_load(&n)+atomic_is_lock_free(&n);}" FAF_ATOMICS_LINK)
if(NOT FAF_ATOMICS_LINK)
    find_library(FAF_ATOMIC_LIBRARY atomic REQUIRED)
    target_link_libraries(fastandfourier PUBLIC "${FAF_ATOMIC_LIBRARY}")
endif()
if(FAF_BUILD_CHIRP_TESTS)
    enable_testing()
    find_package(Threads REQUIRED)
    add_subdirectory(tests/chirp_runtime)
    target_link_libraries(test_chirp_threads PRIVATE Threads::Threads)
endif()
install(TARGETS fastandfourier EXPORT FastAndFourierTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/chirp_runtime.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
set(FAF_TRANSFORMS_FOUND FALSE)
configure_package_config_file(cmake/FastAndFourierConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/FastAndFourierConfig.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/FastAndFourier)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/FastAndFourierConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(EXPORT FastAndFourierTargets NAMESPACE FastAndFourier::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/FastAndFourier)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/FastAndFourierConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/FastAndFourierConfigVersion.cmake"
    cmake/fastandfourier-config.cmake DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/FastAndFourier)

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE" DESTINATION ${CMAKE_INSTALL_DATADIR}/doc/FastAndFourier)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ChirpDSP.cmake")
