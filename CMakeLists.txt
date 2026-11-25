cmake_minimum_required(VERSION 3.22)
project(mini_inference VERSION 0.1.0 LANGUAGES C CXX)

option(MINI_GUI "Build the GTK 3 interface" ON)
option(MINI_X11_MUSL "Build the X11 welcome screen with static musl and XCB" OFF)
set(MINI_IK_DEFAULT OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    set(MINI_IK_DEFAULT ON)
endif()
option(MINI_IK "Use the optimized ik_llama.cpp Bonsai backend" ${MINI_IK_DEFAULT})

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
if(MINI_IK)
    set(GGML_OPENMP ON)
    set(LLAMA_OPENSSL OFF)
    set(GGML_IQK_FA_ALL_QUANTS OFF CACHE BOOL "Build flash attention for all KV formats")
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
        set(IK_FETCH_OPTIONS EXCLUDE_FROM_ALL)
    endif()
    FetchContent_Declare(ik
        URL https://codeload.github.com/Charlyhno-eng/ik_llama-web-search/tar.gz/85002eed27de793eb60c9ab5039bfa1e6f2f39d0
        URL_HASH SHA256=514d95593bf4822e62c757f37c1bc187661c84055101f138b1a5e8a2d623d44f
        ${IK_FETCH_OPTIONS}
    )
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
        FetchContent_MakeAvailable(ik)
    else()
        FetchContent_GetProperties(ik)
        if(NOT ik_POPULATED)
            FetchContent_Populate(ik)
            add_subdirectory(${ik_SOURCE_DIR} ${ik_BINARY_DIR} EXCLUDE_FROM_ALL)
        endif()
    endif()
    include(cmake/IkTiedWeights.cmake)
    include(cmake/IkTernary.cmake)
else()
    set(GGML_OPENMP OFF)
    FetchContent_Declare(prism
        URL https://codeload.github.com/PrismML-Eng/llama.cpp/tar.gz/d12ca13bb9f2136c8e03bfceccf20b06d115fc52
        URL_HASH SHA256=11e36ed998d48fb62957ed909d4e10c654cefd50f89a70b3503c9920dca6cfaf
    )
    FetchContent_MakeAvailable(prism)
endif()

add_library(mini-engine STATIC src/engine.c)
target_include_directories(mini-engine PUBLIC src)
target_compile_features(mini-engine PUBLIC c_std_11)
target_compile_options(mini-engine PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mini-engine PRIVATE llama)
if(MINI_IK)
    target_compile_definitions(mini-engine PRIVATE MINI_IK)
endif()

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
