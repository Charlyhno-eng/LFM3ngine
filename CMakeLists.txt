cmake_minimum_required(VERSION 3.22)
project(mini_inference VERSION 0.1.0 LANGUAGES C CXX)

option(MINI_TERMINAL_UI "Build the interactive ncurses interface" ON)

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
set(LLAMA_BUILD_MTMD OFF CACHE BOOL "Build llama.cpp multimodal tools")
set(GGML_BLAS OFF CACHE BOOL "Build the BLAS backend")
set(GGML_METAL OFF CACHE BOOL "Build the Metal backend")
set(GGML_OPENMP OFF)

# Build the bundled dependencies from local source archives.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(llama_cpp
    URL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp-b11960-core.tar.gz"
    URL_HASH SHA256=20b2bc42ff072b79fb5b160bb3b738dfb3556b402cff6b5de187162b665a0f01
)
FetchContent_MakeAvailable(llama_cpp)
include(cmake/Lfm3Backend.cmake)
mini_restrict_llama_to_lfm(llama)
mini_compact_llama_bpe(llama)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT GGML_CPU_HBM)
    mini_allocate_cpu_buffers_on_demand(ggml-base)
    mini_tune_cpu_graph_buffers(ggml-base)
    target_sources(llama PRIVATE src/backend/lfm_graph_scratch.cpp)
    set(mini_mapped_cpu_buffers ON)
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

set(mini_engine_sources src/engine.c src/backend/lfm_chat_sampler.c)
add_library(mini-engine STATIC ${mini_engine_sources})
target_include_directories(mini-engine PUBLIC src)
target_compile_features(mini-engine PUBLIC c_std_11)
target_compile_options(mini-engine PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(mini-engine PRIVATE llama)
if(mini_mapped_cpu_buffers)
    target_compile_definitions(mini-engine PRIVATE MINI_CPU_MAPPED_BUFFERS)
endif()
if(mini_q8_attention)
    target_compile_definitions(mini-engine PRIVATE MINI_CPU_Q8_ATTENTION)
endif()

add_executable(mini-inference
    src/app/main.c
    src/app/engine_loader.c
    src/app/terminal_io.c)
target_include_directories(mini-inference PRIVATE src)
target_compile_features(mini-inference PRIVATE c_std_11)
target_link_libraries(mini-inference PRIVATE ${CMAKE_DL_LIBS})
if(MINI_TERMINAL_UI)
    set(CURSES_NEED_WIDE TRUE)
    find_package(Curses REQUIRED)
    find_package(Threads REQUIRED)
    target_sources(mini-inference PRIVATE src/app/terminal_chat.c)
    target_compile_definitions(mini-inference PRIVATE MINI_TERMINAL_UI)
    target_include_directories(mini-inference PRIVATE ${CURSES_INCLUDE_DIRS})
    target_link_libraries(mini-inference PRIVATE ${CURSES_LIBRARIES} Threads::Threads)
endif()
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
target_link_libraries(mini-inference-bench PRIVATE mini-engine)
