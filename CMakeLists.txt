cmake_minimum_required(VERSION 3.22)
project(mini_inference VERSION 0.1.0 LANGUAGES C CXX)

option(MINI_GUI "Build the GTK 3 interface" ON)
option(MINI_X11_MUSL "Build the X11 welcome screen with static musl and XCB" OFF)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Bundle the backend without requiring a system installation of llama.cpp.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "Build shared libraries")
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "Build llama.cpp helpers")
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "Build llama.cpp tests")
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "Build llama.cpp examples")
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "Build llama.cpp tools")
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "Build llama.cpp server")
set(LLAMA_BUILD_APP OFF CACHE BOOL "Build llama.cpp app")
set(GGML_BLAS OFF CACHE BOOL "Build the BLAS backend")
set(GGML_METAL OFF CACHE BOOL "Build the Metal backend")
set(GGML_OPENMP OFF)

if(MINI_GUI)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(GTK3 REQUIRED IMPORTED_TARGET gtk+-3.0)
    pkg_check_modules(XCB QUIET IMPORTED_TARGET xcb)
    pkg_check_modules(GDK_X11 QUIET gdk-x11-3.0)
    # The GTK engine module links the static backend archives.
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

if(MINI_X11_MUSL AND (NOT MINI_GUI OR NOT XCB_FOUND OR NOT GDK_X11_FOUND OR CMAKE_CROSSCOMPILING))
    message(FATAL_ERROR "MINI_X11_MUSL requires a native GTK build with X11 support")
endif()

include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(llama_cpp
    URL https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/b11960
    URL_HASH SHA256=2b37ffa871595f90b94164f6c510ad9a34bd7f94da21557cc9878587e163af37
)
FetchContent_MakeAvailable(llama_cpp)
include(cmake/Lfm3Backend.cmake)
mini_restrict_llama_to_lfm(llama)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT GGML_CPU_HBM)
    mini_allocate_cpu_buffers_on_demand(ggml-base)
endif()
if(TARGET ggml-cpu AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    mini_tune_llama_cpu(ggml-cpu)
endif()

add_library(mini-engine STATIC src/engine.c)
target_include_directories(mini-engine PUBLIC src)
target_compile_features(mini-engine PUBLIC c_std_11)
target_compile_options(mini-engine PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mini-engine PRIVATE llama)

if(MINI_GUI)
    FetchContent_Declare(cmark
        URL https://codeload.github.com/commonmark/cmark/tar.gz/refs/tags/0.31.1
        URL_HASH SHA256=3da93db5469c30588cfeb283d9d62edfc6ded9eb0edc10a4f5bbfb7d722ea802
    )
    function(mini_add_cmark)
        set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
        set(BUILD_TESTING OFF)
        set(BUILD_SHARED_LIBS OFF)
        FetchContent_MakeAvailable(cmark)
        set_target_properties(cmark_exe PROPERTIES EXCLUDE_FROM_ALL TRUE)
    endfunction()
    mini_add_cmark()

    set(MINI_GTK_TARGET mini-inference)
    if(XCB_FOUND AND GDK_X11_FOUND)
        set(MINI_GTK_TARGET mini-inference-gtk)
        add_executable(mini-inference src/app/welcome_x11.c)
        target_compile_features(mini-inference PRIVATE c_std_11)
        if(MINI_X11_MUSL)
            include(cmake/X11Musl.cmake)
            mini_link_x11_musl(mini-inference)
        else()
            target_link_libraries(mini-inference PRIVATE PkgConfig::XCB)
        endif()
        add_dependencies(mini-inference mini-inference-gtk)
    endif()
    add_executable(${MINI_GTK_TARGET}
        src/app/gtk_main.c src/app/gui.c src/app/markdown.c src/app/engine_loader.c)
    target_include_directories(${MINI_GTK_TARGET} PRIVATE src)
    target_compile_features(${MINI_GTK_TARGET} PRIVATE c_std_11)
    target_link_libraries(${MINI_GTK_TARGET} PRIVATE PkgConfig::GTK3 cmark ${CMAKE_DL_LIBS})
    if(XCB_FOUND AND GDK_X11_FOUND)
        target_compile_definitions(${MINI_GTK_TARGET} PRIVATE MINI_X11_WELCOME)
        target_compile_options(${MINI_GTK_TARGET} PRIVATE -Wall -Wextra -Wpedantic)
        target_link_options(${MINI_GTK_TARGET} PRIVATE $<$<CONFIG:Release>:LINKER:--strip-all>)
    endif()

    add_library(mini-inference-engine MODULE src/app/engine_module.c)
    target_link_libraries(mini-inference-engine PRIVATE mini-engine)
    target_link_options(mini-inference-engine PRIVATE
        LINKER:--exclude-libs,ALL
        $<$<CONFIG:Release>:LINKER:--strip-all>)
    set_target_properties(mini-inference-engine PROPERTIES
        PREFIX ""
        LIBRARY_OUTPUT_DIRECTORY "$<TARGET_FILE_DIR:${MINI_GTK_TARGET}>")

    add_dependencies(${MINI_GTK_TARGET} mini-inference-engine)
else()
    add_executable(mini-inference src/app/main.c src/app/terminal_io.c)
    target_link_libraries(mini-inference PRIVATE mini-engine)
endif()
target_compile_options(mini-inference PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(mini-inference PRIVATE $<$<CONFIG:Release>:LINKER:--strip-all>)

add_executable(mini-inference-bench EXCLUDE_FROM_ALL
    src/app/benchmark.c
    src/app/terminal_io.c)
target_compile_options(mini-inference-bench PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mini-inference-bench PRIVATE mini-engine)
