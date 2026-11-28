cmake_minimum_required(VERSION 3.22)
project(mini_inference VERSION 0.1.0 LANGUAGES C CXX)

option(MINI_SPECULATIVE_BENCH "Enable experimental LFM3 self-drafting in the benchmark" OFF)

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

# The inference module links the static backend archives.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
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
mini_compact_llama_bpe(llama)
if(MINI_SPECULATIVE_BENCH)
    mini_enable_lfm3_draft(llama)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT GGML_CPU_HBM)
    mini_allocate_cpu_buffers_on_demand(ggml-base)
endif()
if(TARGET ggml-cpu AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    mini_tune_llama_cpu(ggml-cpu)
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        mini_tune_x86_k_quants(ggml-cpu)
    endif()
    if(NOT GGML_BACKEND_DL)
        mini_tune_llama_attention(ggml-cpu)
        set(mini_q8_attention ON)
    endif()
endif()

set(mini_engine_sources src/engine.c src/backend/lfm_chat_sampler.cpp)
add_library(mini-engine STATIC ${mini_engine_sources})
target_include_directories(mini-engine PUBLIC src)
target_compile_features(mini-engine PUBLIC c_std_11)
target_compile_features(mini-engine PRIVATE cxx_std_11)
target_compile_options(mini-engine PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mini-engine PRIVATE llama)
if(mini_q8_attention)
    target_compile_definitions(mini-engine PRIVATE MINI_CPU_Q8_ATTENTION)
endif()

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

set(CURSES_NEED_WIDE TRUE)
find_package(Curses REQUIRED)
find_package(Threads REQUIRED)
add_executable(mini-inference
    src/app/main.c
    src/app/engine_loader.c
    src/app/terminal_chat.c
    src/app/terminal_io.c
    src/app/markdown.c)
target_include_directories(mini-inference PRIVATE src ${CURSES_INCLUDE_DIRS})
target_compile_features(mini-inference PRIVATE c_std_11)
target_link_libraries(mini-inference PRIVATE cmark ${CURSES_LIBRARIES} Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(mini-inference PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(mini-inference PRIVATE $<$<CONFIG:Release>:LINKER:--strip-all>)

add_library(mini-inference-engine MODULE src/app/engine_module.c)
target_link_libraries(mini-inference-engine PRIVATE mini-engine)
target_link_options(mini-inference-engine PRIVATE
    LINKER:--exclude-libs,ALL
    $<$<CONFIG:Release>:LINKER:--strip-all>)
set_target_properties(mini-inference-engine PROPERTIES PREFIX "")
add_dependencies(mini-inference mini-inference-engine)

add_executable(mini-inference-bench EXCLUDE_FROM_ALL
    src/app/benchmark.c
    src/app/terminal_io.c)
target_compile_options(mini-inference-bench PRIVATE -Wall -Wextra -Wpedantic)
if(MINI_SPECULATIVE_BENCH)
    add_library(mini-engine-bench STATIC EXCLUDE_FROM_ALL ${mini_engine_sources})
    target_include_directories(mini-engine-bench PUBLIC src)
    target_compile_features(mini-engine-bench PUBLIC c_std_11)
    target_compile_features(mini-engine-bench PRIVATE cxx_std_11)
    target_compile_options(mini-engine-bench PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_definitions(mini-engine-bench PUBLIC MINI_SPECULATIVE_BENCH)
    if(mini_q8_attention)
        target_compile_definitions(mini-engine-bench PRIVATE MINI_CPU_Q8_ATTENTION)
    endif()
    target_link_libraries(mini-engine-bench PRIVATE llama)
    target_link_libraries(mini-inference-bench PRIVATE mini-engine-bench)
else()
    target_link_libraries(mini-inference-bench PRIVATE mini-engine)
endif()
