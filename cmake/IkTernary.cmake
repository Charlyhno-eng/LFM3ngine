# Add the compact ternary kernel to the pinned IK backend. Generate build
# copies so switching configurations leaves the dependency source untouched.
function(mini_ik_replace variable before after)
    string(FIND "${${variable}}" "${before}" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "The ik_llama.cpp source changed. Review the Mini Inference integration.")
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
        INCLUDE_DIRECTORIES "${directory}" "${CMAKE_CURRENT_SOURCE_DIR}/src/ik")
    target_sources(${target} PRIVATE "${patched}")
endfunction()

set(ggml_cpu_source "${ik_SOURCE_DIR}/ggml/src/ggml.c")
set(ik_model_source "${ik_SOURCE_DIR}/src/llama-model.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ggml_cpu_source}" "${ik_model_source}")

file(READ "${ggml_cpu_source}" ggml_code)
mini_ik_replace(ggml_code [=[#include "ggml-quants.h"]=] [=[#include "ggml-quants.h"
#include "ik_ternary.h"
#include "ik_barrier.h"
#include "ik_delta.h"]=])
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
    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

#if IK_PRINT_TIMING
]=] [=[
#ifdef MINI_TERNARY_WORK_SHARING
    const bool share_tiles = type == MINI_TYPE_PQ2_COMPACT && src1->type == GGML_TYPE_F32 &&
                             nth > 1 && ne11 == 1 && ne12 == 1 && ne13 == 1 && ne01 <= INT_MAX &&
                             !src0->op_params[MINI_OUTPUT_LAYOUT_PARAM] &&
                             !src0->op_params[MINI_SHORTLIST_PARAM];
#endif
    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

#if IK_PRINT_TIMING
]=])
mini_ik_replace(ggml_code [=[
        ggml_barrier(params->shared);

#if IK_PRINT_TIMING
        int64_t t2 = ggml_time_us();
        if (ith == 0) printf("quantize(%s): %d us\n", dst->name, (int)(t2 - t1));
]=] [=[
#ifdef MINI_TERNARY_WORK_SHARING
        // Publish the tile counter alongside the quantized activation.
        if (share_tiles && ith == 0) {
            atomic_store_explicit(&params->shared->current_chunk, 0, memory_order_relaxed);
        }
#endif
        ggml_barrier(params->shared);

#if IK_PRINT_TIMING
        int64_t t2 = ggml_time_us();
        if (ith == 0) printf("quantize(%s): %d us\n", dst->name, (int)(t2 - t1));
]=])
mini_ik_replace(ggml_code [=[
    const void * wdata    = (src1->type == vec_dot_type) ? src1->data : params->wdata;

    if (src1->type != vec_dot_type && dst->type == GGML_TYPE_F32) {
]=] [=[
    const void * wdata    = (src1->type == vec_dot_type) ? src1->data : params->wdata;

    if (type == MINI_TYPE_PQ2_COMPACT) {
        GGML_ASSERT(dst->type == GGML_TYPE_F32 && ne02 == 1 && ne03 == 1);
#ifdef MINI_TERNARY_WORK_SHARING
        if (share_tiles) {
            mini_ternary_matvec_shared(src0, wdata, dst->data, &params->shared->current_chunk);
            return node_n;
        }
#endif
        const bool quantized = src1->type == vec_dot_type;
        const size_t row_size = quantized ? nb11 : ggml_row_size(vec_dot_type, ne10);
        const size_t plane_size = quantized ? nb12 : row_size * ne11;
        const size_t volume_size = quantized ? nb13 : plane_size * ne12;
        for (int64_t i3 = 0; i3 < ne13; ++i3) {
            for (int64_t i2 = 0; i2 < ne12; ++i2) {
                const char *activation = (const char *)wdata + i3*volume_size + i2*plane_size;
                char *output = (char *)dst->data + i3*nb3 + i2*nb2;
                mini_ternary_matmul(src0, activation, row_size, output, nb1, ne11, ith, nth);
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
mini_ik_replace(ggml_code [=[
struct ggml_compute_state_shared {
]=] [=[
struct ggml_compute_state_shared {
#ifdef MINI_IK_DECODE_BARRIER
    MiniWorkerArrival arrival[4];
#endif
    struct ggml_compute_state_shared * attention;
]=])
mini_ik_replace(ggml_code [=[
    #pragma omp barrier
}
]=] [=[
#ifdef MINI_IK_DECODE_BARRIER
    if (shared->n_batch == 1 && shared->n_threads == 4 && shared->cplan && shared->cplan->n_cpu_affinity >= 4) {
        mini_decode_barrier(shared->arrival, omp_get_thread_num());
        return;
    }
#endif
    #pragma omp barrier
}
]=])
mini_ik_replace(ggml_code [=[
    const bool use_iqk_fa = dst->op_params[4] != GGML_FLASH_ATTN_EXT_IQK_DISABLED;
]=] [=[
    const bool use_iqk_fa = dst->op_params[4] != GGML_FLASH_ATTN_EXT_IQK_DISABLED;
    const barrier_t barrier = params->shared->cplan ? (barrier_t)ggml_barrier : mini_attention_barrier;
]=])
mini_ik_replace(ggml_code [=[
// ggml_compute_forward_flash_attn_ext

static void ggml_compute_forward_flash_attn_ext_f16(
]=] [=[
// ggml_compute_forward_flash_attn_ext

#if GGML_USE_IQK_MULMAT
static void mini_attention_barrier(void * shared) {
    // A subset of the OpenMP team needs its own barrier.
    ggml_barrier_impl(shared);
}
#endif

static void ggml_compute_forward_flash_attn_ext_f16(
]=])
mini_ik_replace(ggml_code [=[
                params->wdata, (barrier_t)ggml_barrier, (void *)params->shared, ith, nth, dst->op_params[4],
]=] [=[
                params->wdata, barrier, (void *)params->shared, ith, nth, dst->op_params[4],
]=])
mini_ik_replace(ggml_code [=[
                ggml_compute_forward_flash_attn_ext(params, tensor);
]=] [=[
                // Keep the reference reduction order while the other graph operations use four workers.
                const int workers = tensor->op_params[MINI_ATTN_WORKERS_PARAM];
                if (params->shared->attention && workers == params->nth - 1) {
                    if (params->ith < workers) {
                        struct ggml_compute_params attention = *params;
                        attention.nth = workers;
                        attention.shared = params->shared->attention;
                        ggml_compute_forward_flash_attn_ext(&attention, tensor);
                    }
                } else {
                    ggml_compute_forward_flash_attn_ext(params, tensor);
                }
]=])
mini_ik_replace(ggml_code [=[
                iqk_hadamard(tensor, params->ith, params->nth);
]=] [=[
                if (tensor->src[1]) {
                    mini_hadamard_signed(tensor, params->ith, params->nth);
                } else {
                    iqk_hadamard(tensor, params->ith, params->nth);
                }
]=])
mini_ik_replace(ggml_code [=[
    if (iqk_fused_delta_net(head_dim, n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs,
]=] [=[
#if defined(__AVX512F__) && defined(GGML_USE_IQK_MULMAT)
    if (head_dim == MINI_DELTA_HEAD && n_tokens == 1 && n_seqs == 1 && n_heads <= INT_MAX - nth) {
        mini_delta_decode_128((int)n_heads, gqa_ratio, repeat_type, src2->nb[2] / sizeof(float),
                             q_data, k_data, v_data, g_data, beta_data,
                             state_in, out_data, state_working, ith, nth);
        return;
    }
#endif

    if (iqk_fused_delta_net(head_dim, n_heads, gqa_ratio, repeat_type, n_tokens, n_seqs,
]=])
mini_ik_replace(ggml_code [=[
                    size_t size = iqk_fa_work_buffer_size(node, n_tasks);
                    cur = MAX(cur, size);
]=] [=[
                    size_t size = iqk_fa_work_buffer_size(node, n_tasks);
                    const int workers = node->op_params[MINI_ATTN_WORKERS_PARAM];
                    if (n_tasks == MINI_REFERENCE_WORKERS + 1 && workers == MINI_REFERENCE_WORKERS) {
                        size = MAX(size, iqk_fa_work_buffer_size(node, workers));
                    }
                    cur = MAX(cur, size);
]=])
mini_ik_replace(ggml_code [=[
    struct ggml_compute_state_shared state_shared = {
]=] [=[
    struct ggml_compute_state_shared attention = { .n_threads = MINI_REFERENCE_WORKERS };
    struct ggml_compute_state_shared state_shared = {
        .attention                = n_threads == MINI_REFERENCE_WORKERS + 1 ? &attention : NULL,
]=])
mini_ik_add_patched_source(ggml "${ggml_cpu_source}" "${ggml_code}")
target_sources(ggml PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ik/ik_delta.c"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/ik/ik_ternary.c")

set(ik_r8_source "${ik_SOURCE_DIR}/ggml/src/iqk/iqk_gemm_1bit.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ik_r8_source}")
file(READ "${ik_r8_source}" ik_r8_code)
mini_ik_replace(ik_r8_code [=[#include "ggml-impl.h"]=] [=[#include "ggml-impl.h"

#include <type_traits>]=])
mini_ik_replace(ik_r8_code [=[
                    deq.dequant_avx512(k, iq2l[ib], iq2h[ib], qx);
]=] [=[
                    if constexpr (nrc_y == 1 && std::is_same_v<Block, block_pq2_0_r8>) {
                        // Fetch both eight-row weight streams four blocks ahead.
                        // Continue into the next tile only if this worker owns all 16 rows.
                        constexpr int groups_per_block = QK_PQ2_0 / 32;
                        constexpr int lookahead = 4 * groups_per_block;
                        constexpr int group_bytes = 64;
                        const int step = k + lookahead;
                        const int future_block = ib + step / groups_per_block;
                        const int offset = (step % groups_per_block) * group_bytes;
                        const bool next_tile = future_block >= nb;
                        if (!next_tile || nrc_x - ix >= 32) {
                            const auto * future_l = next_tile
                                ? (const Block *)((const char *)vx + (ix + 16)*bx)
                                : iq2l;
                            const auto * future_h = next_tile
                                ? (const Block *)((const char *)vx + (ix + 24)*bx)
                                : iq2h;
                            const int block = next_tile ? future_block - nb : future_block;
                            if (block < nb) {
                                _mm_prefetch((const char *)future_l[block].qs + offset, _MM_HINT_T2);
                                _mm_prefetch((const char *)future_h[block].qs + offset, _MM_HINT_T2);
                            }
                        }
                    }
                    deq.dequant_avx512(k, iq2l[ib], iq2h[ib], qx);
]=])
mini_ik_add_patched_source(ggml "${ik_r8_source}" "${ik_r8_code}")

file(READ "${ik_model_source}" ik_model_code)
mini_ik_replace(ik_model_code [=[#include "llama-model.h"]=] [=[#include "llama-model.h"
#include "ik_ternary.h"]=])
mini_ik_replace(ik_model_code [=[
bool llama_model::repack_tied_output() {
]=] [=[
extern "C" void mini_ternary_enable_shortlist(struct llama_model *model) {
    auto *output = model->output;
    if (model->arch != LLM_ARCH_QWEN35 || !output || output->type != MINI_TYPE_PQ2_COMPACT ||
        !output->op_params[MINI_OUTPUT_LAYOUT_PARAM] ||
        output->ne[0] != MINI_SHORTLIST_COLUMNS || output->ne[1] != MINI_SHORTLIST_VOCAB) {
        return;
    }
    const auto *vocab = llama_get_model_vocab(model);
    if (llama_vocab_n_tokens(vocab) != MINI_SHORTLIST_VOCAB) {
        return;
    }
    for (llama_token token = 0; token < MINI_SHORTLIST_VOCAB - MINI_SHORTLIST_SPECIAL_TOKENS; ++token) {
        if (llama_vocab_is_eog(vocab, token)) {
            return;
        }
    }
    output->op_params[MINI_SHORTLIST_PARAM] = 1;
}

bool llama_model::repack_tied_output() {
]=])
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
        packed->op_params[MINI_OUTPUT_LAYOUT_PARAM] =
            packed->ne[0] == MINI_SHORTLIST_COLUMNS && packed->ne[1] == MINI_SHORTLIST_VOCAB;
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
                    if (model.arch != LLM_ARCH_QWEN35 || !mini_ternary_repack(it.second)) {
                        iqk_repack_tensor(it.second);
                    }
                    if (it.second->type != orig_type) ++n_repacked;
]=])
mini_ik_add_patched_source(llama "${ik_runtime_source}" "${ik_runtime_code}")

file(READ "${ik_ffn_source}" ik_ffn_code)
mini_ik_replace(ik_ffn_code [=[#include "llama-build-context.h"]=] [=[#include "llama-build-context.h"
#include "ik_ternary.h"]=])
mini_ik_replace(ik_ffn_code [=[
    const bool signs_first = !inverse;
    if (signs_first && t.signs) {
]=] [=[
    const bool signs_first = !inverse;
    const bool fuse_signs = signs_first && t.signs && t.signs->type == GGML_TYPE_F32 &&
        ggml_is_vector(t.signs) && ggml_is_contiguous(t.signs) && ggml_is_contiguous(res) &&
        t.signs->ne[0] == res->ne[0] && res->ne[0] % t.block_size == 0;
    if (signs_first && t.signs && !fuse_signs) {
]=])
mini_ik_replace(ik_ffn_code [=[
    rot = ggml_hadamard(ctx0, rot, (int) n);
]=] [=[
    rot = ggml_hadamard(ctx0, rot, (int) n);
    if (fuse_signs) {
        // Broadcast the sign vector inside the CPU Hadamard operation.
        rot->src[1] = t.signs;
    }
]=])
mini_ik_replace(ik_ffn_code [=[
        up && gate && up->type != GGML_TYPE_PQ2_0 && up->type != GGML_TYPE_PQ2_0_R8 &&
]=] [=[
        up && gate && up->type != GGML_TYPE_PQ2_0 && up->type != GGML_TYPE_PQ2_0_R8 &&
        up->type != MINI_TYPE_PQ2_COMPACT && gate->type != MINI_TYPE_PQ2_COMPACT &&
]=])
mini_ik_replace(ik_ffn_code [=[
        cb(cur, "fa", il);
        ggml_flash_attn_ext_add_sinks(cur, sinks);
]=] [=[
        if (model.arch == LLM_ARCH_QWEN35) {
            cur->op_params[MINI_ATTN_WORKERS_PARAM] = MINI_REFERENCE_WORKERS;
        }
        cb(cur, "fa", il);
        ggml_flash_attn_ext_add_sinks(cur, sinks);
]=])
mini_ik_add_patched_source(llama "${ik_ffn_source}" "${ik_ffn_code}")
