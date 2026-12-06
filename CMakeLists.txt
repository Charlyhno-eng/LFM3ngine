cmake_minimum_required(VERSION 3.22)
project(LFM3ngine VERSION 0.1.0 LANGUAGES C CXX)

option(MINI_TERMINAL_UI "Build the interactive ncurses interface" ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Leave unused llama.cpp entry points out of the Release binaries.
add_compile_options(
    $<$<CONFIG:Release>:-ffunction-sections>
    $<$<CONFIG:Release>:-fdata-sections>)
add_link_options($<$<CONFIG:Release>:LINKER:--gc-sections>)

# Build only the local llama.cpp library and its built-in CPU backend.
set(BUILD_SHARED_LIBS OFF)
set(LLAMA_USE_SYSTEM_GGML OFF)
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_APP OFF)
set(LLAMA_BUILD_MTMD OFF)
set(GGML_CPU ON)
set(GGML_BACKEND_DL OFF)
set(GGML_CPU_ALL_VARIANTS OFF)
set(GGML_CCACHE OFF)
set(GGML_CPU_KLEIDIAI OFF)
set(GGML_OPENMP OFF)
set(GGML_OPENMP_FETCH OFF)

# Extract the pinned source archive from this checkout.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(llama_cpp
    URL "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp-b11960-lfm3-cpu.tar.gz"
    URL_HASH SHA256=906a660cdab25906faded86f086a28e9c69d170c26e06e82ccc954c777e90795
)
FetchContent_MakeAvailable(llama_cpp)
include(cmake/Lfm3Backend.cmake)
mini_restrict_llama_to_lfm3(llama)
mini_compact_llama_bpe(llama)
mini_static_llama_metadata(llama)
mini_size_optimize_model_loader(llama)
mini_use_builtin_cpu_device(llama)
mini_configure_cpu_buffers(ggml-base)
mini_configure_cpu_dispatch(ggml-cpu)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT GGML_CPU_HBM)
    mini_tune_cpu_graph_buffers(ggml-base)
    mini_expose_llama_scheduler(llama)
    set(mini_mapped_cpu_buffers ON)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        mini_tune_x86_k_quants(ggml-cpu)
        mini_tune_x86_tiled_offsets(ggml-cpu)
        set(mini_fast_output ON)
    endif()
    mini_tune_llama_attention(ggml-cpu)
    set(mini_q8_attention ON)
endif()

add_library(mini-engine STATIC src/engine.c src/backend/lfm_chat_sampler.c)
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
if(mini_fast_output)
    target_compile_definitions(mini-engine PRIVATE MINI_CPU_FAST_OUTPUT)
endif()

set(mini_chat_target LFM3ngine)
if(MINI_TERMINAL_UI AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
        AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$"
        AND CMAKE_SIZEOF_VOID_P EQUAL 8 AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
    enable_language(ASM)
    add_executable(LFM3ngine src/app/welcome.c src/app/linux_start.S)
    target_compile_features(LFM3ngine PRIVATE c_std_11)
    target_compile_options(LFM3ngine PRIVATE
        "$<$<COMPILE_LANGUAGE:C>:-Wall;-Wextra;-Wpedantic;-Os;-ffreestanding;-fPIE;-fno-stack-protector;-fno-unwind-tables;-fno-asynchronous-unwind-tables>")
    set(mini_welcome_layout "${CMAKE_CURRENT_SOURCE_DIR}/src/app/welcome.ld")
    target_link_options(LFM3ngine PRIVATE -nostdlib -static-pie
        "LINKER:--no-dynamic-linker,-T,${mini_welcome_layout}"
        $<$<CONFIG:Release>:LINKER:--strip-all>)
    set_property(TARGET LFM3ngine APPEND PROPERTY LINK_DEPENDS "${mini_welcome_layout}")
    set(mini_chat_target LFM3ngine-chat)
    add_dependencies(LFM3ngine LFM3ngine-chat)
endif()

add_executable(${mini_chat_target}
    src/app/main.c
    src/app/engine_loader.c
    src/app/model_preference.c
    src/app/terminal_io.c)
target_include_directories(${mini_chat_target} PRIVATE src)
target_compile_features(${mini_chat_target} PRIVATE c_std_11)
target_link_libraries(${mini_chat_target} PRIVATE ${CMAKE_DL_LIBS})
if(MINI_TERMINAL_UI)
    set(CURSES_NEED_WIDE TRUE)
    find_package(Curses REQUIRED)
    find_package(Threads REQUIRED)
    target_sources(${mini_chat_target} PRIVATE src/app/terminal_chat.c)
    target_compile_definitions(${mini_chat_target} PRIVATE MINI_TERMINAL_UI)
    target_include_directories(${mini_chat_target} PRIVATE ${CURSES_INCLUDE_DIRS})
    target_link_libraries(${mini_chat_target} PRIVATE ${CURSES_LIBRARIES} Threads::Threads)
endif()
target_compile_options(${mini_chat_target} PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-Os>)
target_link_options(${mini_chat_target} PRIVATE $<$<CONFIG:Release>:LINKER:--strip-all>)

add_library(LFM3ngine-engine MODULE src/app/engine_module.c)
target_link_libraries(LFM3ngine-engine PRIVATE mini-engine)
target_link_options(LFM3ngine-engine PRIVATE
    LINKER:--exclude-libs,ALL
    $<$<CONFIG:Release>:LINKER:--strip-all>)
set_target_properties(LFM3ngine-engine PROPERTIES PREFIX "")
add_dependencies(${mini_chat_target} LFM3ngine-engine)

add_executable(LFM3ngine-bench EXCLUDE_FROM_ALL
    src/app/benchmark.c
    src/app/terminal_io.c)
target_compile_options(LFM3ngine-bench PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(LFM3ngine-bench PRIVATE mini-engine)
