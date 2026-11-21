# Add the compact ternary kernel to the pinned IK backend. Generate build
# copies so switching configurations leaves the dependency source untouched.
function(mini_ik_replace variable before after)
    string(FIND "${${variable}}" "${before}" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "The ik_llama.cpp source changed. Review the compact ternary kernel integration.")
    endif()
    string(REPLACE "${before}" "${after}" updated "${${variable}}")
    set(${variable} "${updated}" PARENT_SCOPE)
endfunction()

function(mini_ik_add_patched_source target original contents)
    get_filename_component(name "${original}" NAME)
    get_filename_component(directory "${original}" DIRECTORY)
    set(patched "${CMAKE_CURRENT_BINARY_DIR}/ik-${name}")
    file(CONFIGURE OUTPUT "${patched}" CONTENT "@contents@" @ONLY)
    set_property(SOURCE "${original}" TARGET_DIRECTORY ${target} PROPERTY HEADER_FILE_ONLY TRUE)
    set_property(SOURCE "${patched}" TARGET_DIRECTORY ${target} APPEND PROPERTY
        INCLUDE_DIRECTORIES "${directory}" "${CMAKE_CURRENT_SOURCE_DIR}/src")
    target_sources(${target} PRIVATE "${patched}")
endfunction()

set(ggml_cpu_source "${ik_SOURCE_DIR}/ggml/src/ggml.c")
set(ik_model_source "${ik_SOURCE_DIR}/src/llama-model.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ggml_cpu_source}" "${ik_model_source}")

file(READ "${ggml_cpu_source}" ggml_code)
mini_ik_replace(ggml_code [=[#include "ggml-quants.h"]=] [=[#include "ggml-quants.h"
#include "ik_ternary.h"]=])
mini_ik_replace(ggml_code [=[    [GGML_TYPE_PQ2_0_R8] = {]=] [=[
    [MINI_TYPE_PQ2_COMPACT] = {
        .type_name     = "pq2_compact",
        .blck_size     = MINI_TERNARY_BLOCK,
        .type_size     = MINI_TERNARY_BYTES,
        .is_quantized  = true,
        .vec_dot_type  = GGML_TYPE_Q8_K128,
        .nrows         = 1,
    },
    [GGML_TYPE_PQ2_0_R8] = {]=])
mini_ik_replace(ggml_code [=[
    const void * wdata    = (src1->type == vec_dot_type) ? src1->data : params->wdata;

    if (src1->type != vec_dot_type && dst->type == GGML_TYPE_F32) {
]=] [=[
    const void * wdata    = (src1->type == vec_dot_type) ? src1->data : params->wdata;

    if (type == MINI_TYPE_PQ2_COMPACT) {
        GGML_ASSERT(dst->type == GGML_TYPE_F32 && ne02 == 1 && ne03 == 1);
        const bool quantized = src1->type == vec_dot_type;
        const size_t row_size = quantized ? nb11 : ggml_row_size(vec_dot_type, ne10);
        const size_t plane_size = quantized ? nb12 : row_size * ne11;
        const size_t volume_size = quantized ? nb13 : plane_size * ne12;
        for (int64_t i3 = 0; i3 < ne13; ++i3) {
            for (int64_t i2 = 0; i2 < ne12; ++i2) {
                for (int64_t i1 = 0; i1 < ne11; ++i1) {
                    const char *activation = (const char *)wdata + i3*volume_size + i2*plane_size + i1*row_size;
                    float *output = (float *)((char *)dst->data + i3*nb3 + i2*nb2 + i1*nb1);
                    mini_ternary_matvec(src0, activation, output, ith, nth);
                }
            }
        }
        return node_n;
    }

    if (src1->type != vec_dot_type && dst->type == GGML_TYPE_F32) {
]=])
mini_ik_replace(ggml_code [=[
            if (blck == 0) {
                fprintf(stderr, "%s: tensor '%s' has unsupported type %d\n",
]=] [=[
            if (blck == 0 || info->type == MINI_TYPE_PQ2_COMPACT) {
                fprintf(stderr, "%s: tensor '%s' has unsupported type %d\n",
]=])
mini_ik_add_patched_source(ggml "${ggml_cpu_source}" "${ggml_code}")
target_sources(ggml PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/ik_ternary.c")

file(READ "${ik_model_source}" ik_model_code)
mini_ik_replace(ik_model_code [=[#include "llama-model.h"]=] [=[#include "llama-model.h"
#include "ik_ternary.h"]=])
mini_ik_replace(ik_model_code [=[
    auto * packed = ggml_dup_tensor(ctx.get(), original);
]=] [=[
    const bool compact = arch == LLM_ARCH_QWEN35 && output_mtp != original && mini_ternary_can_pack(original);
    auto * packed = compact
        ? ggml_new_tensor_2d(ctx.get(), MINI_TYPE_PQ2_COMPACT, original->ne[0], original->ne[1])
        : ggml_dup_tensor(ctx.get(), original);
]=])
mini_ik_replace(ik_model_code [=[
    ggml_backend_tensor_get(original, packed->data, 0, ggml_nbytes(original));
    std::memcpy(packed->op_params, original->op_params, sizeof(packed->op_params));
    iqk_repack_tensor(packed);
]=] [=[
    std::memcpy(packed->op_params, original->op_params, sizeof(packed->op_params));
    if (compact) {
        mini_ternary_pack(original, packed);
    } else {
        ggml_backend_tensor_get(original, packed->data, 0, ggml_nbytes(original));
        iqk_repack_tensor(packed);
    }
]=])
mini_ik_add_patched_source(llama "${ik_model_source}" "${ik_model_code}")

set(ik_runtime_source "${ik_SOURCE_DIR}/src/llama.cpp")
set(ik_ffn_source "${ik_SOURCE_DIR}/src/llama-build-context.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ik_runtime_source}" "${ik_ffn_source}")

file(READ "${ik_runtime_source}" ik_runtime_code)
mini_ik_replace(ik_runtime_code [=[#include "llama-build-context.h"]=] [=[#include "llama-build-context.h"
#include "ik_ternary.h"]=])
mini_ik_replace(ik_runtime_code [=[
                    iqk_repack_tensor(it.second);
                    if (it.second->type != orig_type) ++n_repacked;
]=] [=[
                    if (model.arch != LLM_ARCH_QWEN35 || !mini_ternary_repack_ffn(it.second)) {
                        iqk_repack_tensor(it.second);
                    }
                    if (it.second->type != orig_type) ++n_repacked;
]=])
mini_ik_add_patched_source(llama "${ik_runtime_source}" "${ik_runtime_code}")

file(READ "${ik_ffn_source}" ik_ffn_code)
mini_ik_replace(ik_ffn_code [=[#include "llama-build-context.h"]=] [=[#include "llama-build-context.h"
#include "ik_ternary.h"]=])
mini_ik_replace(ik_ffn_code [=[
        up && gate && up->type != GGML_TYPE_PQ2_0 && up->type != GGML_TYPE_PQ2_0_R8 &&
]=] [=[
        up && gate && up->type != GGML_TYPE_PQ2_0 && up->type != GGML_TYPE_PQ2_0_R8 &&
        up->type != MINI_TYPE_PQ2_COMPACT && gate->type != MINI_TYPE_PQ2_COMPACT &&
]=])
mini_ik_add_patched_source(llama "${ik_ffn_source}" "${ik_ffn_code}")
