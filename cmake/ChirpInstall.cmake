# Default loader paths for a relocatable, colocated SDK. Respect an explicit
# caller CMAKE_INSTALL_RPATH. Each independently distributed package carries
# this generated copy of the workspace helper.
function(chirp_install_rpath)
    if(CMAKE_INSTALL_RPATH OR NOT UNIX)
        return()
    endif()
    if(APPLE)
        set(origin "@loader_path")
    else()
        set(origin "$ORIGIN")
    endif()
    get_filename_component(binary_path "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}" ABSOLUTE)
    get_filename_component(library_path "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}" ABSOLUTE)
    file(RELATIVE_PATH from_binary "${binary_path}" "${library_path}")
    set(CMAKE_INSTALL_RPATH "${origin};${origin}/${from_binary}" PARENT_SCOPE)
endfunction()

# Pre-1.0 ABI epochs include the minor number; stable epochs use the major.
# This names the current ABI, not a guarantee that the 1.0 gate has passed.
function(chirp_library_version target)
    get_target_property(kind ${target} TYPE)
    if(kind STREQUAL "INTERFACE_LIBRARY")
        return()
    endif()
    if(PROJECT_VERSION_MAJOR EQUAL 0)
        set(epoch "0.${PROJECT_VERSION_MINOR}")
    else()
        set(epoch "${PROJECT_VERSION_MAJOR}")
    endif()
    set_target_properties(${target} PROPERTIES VERSION "${PROJECT_VERSION}" SOVERSION "${epoch}")
endfunction()
