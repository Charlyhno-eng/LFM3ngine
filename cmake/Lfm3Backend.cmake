# The pinned llama.cpp release builds every model implementation by default.
# Keep its shared loader and kernels and replace only its model factory.
function(mini_restrict_llama_to_lfm target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(model_source "${source_dir}/llama-model.cpp")
    set(lfm_sources)
    foreach(model lfm-base lfm2 lfm2moe lfm3)
        set(model_file "${source_dir}/models/${model}.cpp")
        if(NOT model_file IN_LIST sources)
            message(FATAL_ERROR "Review the LFM build when updating llama.cpp sources.")
        endif()
        list(APPEND lfm_sources "${model_file}")
    endforeach()

    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${model_source}")
    file(READ "${model_source}" model_code)
    set(factory_signature "static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {")
    string(FIND "${model_code}" "${factory_signature}" factory_start)
    string(FIND "${model_code}" "\nllama_model * llama_model_create(llm_arch arch," factory_end)
    if(NOT "llama-model.cpp" IN_LIST sources OR factory_start EQUAL -1 OR factory_end LESS_EQUAL factory_start)
        message(FATAL_ERROR "Review the LFM model factory when updating llama.cpp.")
    endif()

    string(SUBSTRING "${model_code}" 0 ${factory_start} before_factory)
    string(SUBSTRING "${model_code}" ${factory_end} -1 after_factory)
    set(factory [=[static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_LFM2:    return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE: return new llama_model_lfm2moe(params);
        case LLM_ARCH_LFM3:    return new llama_model_lfm3(params);
        default: throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }
}
]=])
    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/llama-model-lfm3.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${before_factory}${factory}${after_factory}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    list(REMOVE_ITEM sources "llama-model.cpp")
    list(FILTER sources EXCLUDE REGEX "(^|/)models/")
    list(APPEND sources "${generated_source}" ${lfm_sources})
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_enable_lfm3_draft target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(model_source "${source_dir}/models/lfm3.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${model_source}")
    file(READ "${model_source}" model_code)
    set(ffn_start "        auto * ffn_norm_out =")
    set(ffn_end "\n        cur = build_cvec(cur, il);")
    string(FIND "${model_code}" "${ffn_start}" start)
    string(FIND "${model_code}" "${ffn_end}" end)
    if(NOT model_source IN_LIST sources OR start EQUAL -1 OR end LESS_EQUAL start)
        message(FATAL_ERROR "Review the experimental LFM3 drafter when updating llama.cpp.")
    endif()

    string(SUBSTRING "${model_code}" 0 ${start} before_ffn)
    math(EXPR ffn_length "${end} - ${start}")
    string(SUBSTRING "${model_code}" ${start} ${ffn_length} ffn)
    string(SUBSTRING "${model_code}" ${end} -1 after_ffn)
    string(REGEX REPLACE "(^|\n)        " "\\1            " ffn "${ffn}")
    set(condition [=[        // Negative offsets select the draft graph for this experiment.
        const int32_t offset = cparams.nextn_layer_offset;
        const uint32_t skip_ffn = offset < 0 ? 0u - (uint32_t) offset : 0u;
        if (il >= 24 || (skip_ffn & (1u << il)) == 0) {
]=])
    set(setter [=[
extern "C" {
void mini_lfm3_set_draft_mask(llama_context * ctx, uint32_t mask);

void mini_lfm3_set_draft_mask(llama_context * ctx, uint32_t mask) {
    // LFM3 has no NextN layers. The existing offset already participates in
    // graph reuse checks, so the full and draft graphs never share a cache key.
    llama_set_nextn_layer_offset(ctx, -(int32_t) mask);
}
}
]=])
    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/llama-lfm3-draft.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT
        "#include \"llama-ext.h\"\n${before_ffn}${condition}${ffn}        }\n${after_ffn}${setter}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON INCLUDE_DIRECTORIES "${source_dir}/models")
    list(REMOVE_ITEM sources "${model_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_allocate_cpu_buffers_on_demand target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(backend_source "ggml-backend.cpp")
    set(allocator "static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${backend_source}")
    file(READ "${source_dir}/${backend_source}" backend_code)
    string(FIND "${backend_code}" "${allocator}" allocator_pos)
    if(NOT backend_source IN_LIST sources OR allocator_pos EQUAL -1)
        message(FATAL_ERROR "Review the CPU buffer allocator when updating llama.cpp.")
    endif()

    set(mapped_allocator [=[
    // Large CPU buffers include the attention cache. Keep untouched pages
    // backed by the kernel's zero page instead of faulting them in with memset.
    if (size >= 2 * 1024 * 1024) {
        void * data = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (data != MAP_FAILED) {
            auto iface = ggml_backend_cpu_buffer_i;
            iface.free_buffer = [](ggml_backend_buffer_t buffer) {
                munmap(buffer->context, buffer->size);
            };
            iface.clear = [](ggml_backend_buffer_t buffer, uint8_t value) {
                if (value != 0 || madvise(buffer->context, buffer->size, MADV_DONTNEED) != 0) {
                    ggml_backend_cpu_buffer_clear(buffer, value);
                }
            };
            return ggml_backend_buffer_init(buft, iface, data, size);
        }
    }
]=])
    string(REPLACE "${allocator}" "${allocator}${mapped_allocator}" backend_code "${backend_code}")
    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-backend-mini.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "#include <sys/mman.h>\n${backend_code}" @ONLY)
    list(REMOVE_ITEM sources "${backend_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_tune_llama_cpu target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(cpu_source "ggml-cpu/ggml-cpu.c")
    set(stock_schedule "if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {")
    set(chunk_setup "    // Now select a reasonable chunk size.")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${cpu_source}")
    file(READ "${source_dir}/${cpu_source}" cpu_code)
    string(FIND "${cpu_code}" "${stock_schedule}" schedule_pos)
    string(FIND "${cpu_code}" "${chunk_setup}" chunk_pos)
    if(NOT cpu_source IN_LIST sources OR schedule_pos EQUAL -1 OR chunk_pos EQUAL -1)
        message(FATAL_ERROR "Review the single-token CPU schedule when updating llama.cpp.")
    endif()

    set(shared_tail [=[    if (!params->use_ref && nr1 == 1 && nth == 4 && nr0 >= 2048 &&
            (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && !ggml_is_numa()) {
        // Keep most weight reads contiguous. Workers that finish their prefix
        // claim smaller chunks from the remaining eighth of the matrix.
        const int64_t prefix = nr0 * 7 / (8 * nth * 16) * 16;
        const int64_t tail = prefix * nth;
        const int64_t chunk = MAX(32, (nr0 - tail) / (4 * nth * 16) * 16);
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, 1,
                prefix * ith, prefix * (ith + 1), 0, 1);
        for (;;) {
            // The quantization barrier above publishes current_chunk = nth.
            const int64_t next = ggml_threadpool_chunk_add(params->threadpool, 1) - nth;
            const int64_t start = tail + next * chunk;
            if (start >= nr0) {
                return;
            }
            ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, 1,
                    start, MIN(start + chunk, nr0), 0, 1);
        }
    }

]=])
    string(REPLACE "${chunk_setup}" "${shared_tail}${chunk_setup}" cpu_code "${cpu_code}")

    # For a single activation row, give each worker one contiguous weight range.
    # Keep upstream's dynamic dispatch for batched inference and wider pools.
    string(REPLACE "${stock_schedule}"
        "if ((nr1 == 1 && nth <= 4) || nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {"
        cpu_code "${cpu_code}")
    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-cpu-lfm3.c")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${cpu_code}" @ONLY)
    list(REMOVE_ITEM sources "${cpu_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_unroll_x86_k_quants target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(quant_dir "ggml-cpu/arch/x86")
    set(quant_source "${quant_dir}/quants.c")
    if(NOT quant_source IN_LIST sources)
        message(FATAL_ERROR "Review the x86 quantized kernels when updating llama.cpp.")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${quant_source}")
    file(READ "${source_dir}/${quant_source}" quant_code)
    foreach(quant q4 q6)
        string(FIND "${quant_code}" "\nvoid ggml_vec_dot_${quant}_K_q8_K(" kernel_start)
        if(kernel_start EQUAL -1)
            message(FATAL_ERROR "Could not locate the ${quant}_K x86 dot product.")
        endif()
        string(SUBSTRING "${quant_code}" ${kernel_start} -1 kernel)
        string(FIND "${kernel}" "\n#if defined __AVX2__" avx2_start)
        string(FIND "${kernel}" "\n#elif defined __AVX__" avx2_end)
        string(REGEX MATCH "\n +for \\(int i = 0; i < nb; \\+\\+i\\) \\{" block_loop "${kernel}")
        string(FIND "${kernel}" "${block_loop}" loop_start)
        if(avx2_start EQUAL -1 OR loop_start LESS_EQUAL avx2_start OR loop_start GREATER_EQUAL avx2_end)
            message(FATAL_ERROR "Review the ${quant}_K AVX2 block loop when updating llama.cpp.")
        endif()
        math(EXPR loop_start "${kernel_start} + ${loop_start}")
        string(SUBSTRING "${quant_code}" 0 ${loop_start} before_loop)
        string(SUBSTRING "${quant_code}" ${loop_start} -1 from_loop)
        set(quant_code "${before_loop}\n#if defined(__AVX512F__)\n#pragma GCC unroll 4\n#endif${from_loop}")
    endforeach()

    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-x86-quants-lfm3.c")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${quant_code}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${source_dir}/${quant_dir}")
    list(REMOVE_ITEM sources "${quant_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_replace_attention_code variable before after)
    string(FIND "${${variable}}" "${before}" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "Review the LFM3 Q8 attention kernel when updating llama.cpp.")
    endif()
    string(REPLACE "${before}" "${after}" code "${${variable}}")
    set(${variable} "${code}" PARENT_SCOPE)
endfunction()

function(mini_tune_llama_attention target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(cpu_source "ggml-cpu/ops.cpp")
    if(NOT cpu_source IN_LIST sources)
        message(FATAL_ERROR "Review the ggml CPU source list when updating llama.cpp.")
    endif()

    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${cpu_source}")
    file(READ "${source_dir}/${cpu_source}" code)

    set(kernel [=[
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__F16C__)
#define MINI_Q8_ATTENTION_KERNEL 1
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

static inline void mini_q8_accumulate_v(float * acc, const block_q8_0 * row, float weight) {
    const __m512 w = _mm512_set1_ps(weight);
    for (int block = 0; block < 4; ++block) {
        const __m512 scale = _mm512_set1_ps(GGML_CPU_FP16_TO_FP32(row[block].d));
        for (int lane = 0; lane < QK8_0; lane += 16) {
            const __m128i values = _mm_loadu_si128((const __m128i *) (row[block].qs + lane));
            const __m512 widened = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(values));
            const __m512 v = _mm512_mul_ps(widened, scale);
            float * out = acc + block * QK8_0 + lane;
            _mm512_storeu_ps(out, _mm512_fmadd_ps(v, w, _mm512_loadu_ps(out)));
        }
    }
}
#else
#define MINI_Q8_ATTENTION_KERNEL 0
#endif

extern "C" bool mini_cpu_supports_q8_attention(void);

extern "C" bool mini_cpu_supports_q8_attention(void) {
    return MINI_Q8_ATTENTION_KERNEL != 0;
}

]=])
    set(insert "// ggml_compute_forward_dup\n")
    mini_replace_attention_code(code "${insert}" "${kernel}${insert}")

    set(before [=[                if (v_to_float) {
                    v_to_float(v_data, V32, DV);]=])
    set(after [=[#if MINI_Q8_ATTENTION_KERNEL
                if (!params->use_ref && v->type == GGML_TYPE_Q8_0 && DV == 128) {
                    mini_q8_accumulate_v(VKQ32, (const block_q8_0 *) v_data, vs);
                } else
#endif
                if (v_to_float) {
                    v_to_float(v_data, V32, DV);]=])
    mini_replace_attention_code(code "${before}" "${after}")

    set(before "    const ggml_type kv_type = k->type;\n")
    set(after [=[    const ggml_type kv_type = k->type;
    const ggml_to_float_t expand_q8 =
        kv_type == GGML_TYPE_Q8_0 ? ggml_get_type_traits(kv_type)->to_float : nullptr;
    float expanded_k[128];
]=])
    mini_replace_attention_code(code "${before}" "${after}")

    set(before [=[                } else {
                    const float * k_f32_src = (const float *)k_data;]=])
    set(after [=[                } else if (expand_q8) {
                    expand_q8(k_data, expanded_k, DK);
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        K_f32[dk * KV_TILE_SZ + tk] = expanded_k[dk];
                    }
                } else {
                    const float * k_f32_src = (const float *)k_data;]=])
    mini_replace_attention_code(code "${before}" "${after}")

    set(before [=[                } else {
                    memcpy(V32 + tk * DV, v_data, DV * sizeof(float));]=])
    set(after [=[                } else if (expand_q8) {
                    expand_q8(v_data, V32 + tk * DV, DV);
                } else {
                    memcpy(V32 + tk * DV, v_data, DV * sizeof(float));]=])
    mini_replace_attention_code(code "${before}" "${after}")

    set(before [=[    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
    const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16]=])
    set(after [=[    const bool kv_supports_tiling = k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 ||
        (MINI_Q8_ATTENTION_KERNEL && k->type == GGML_TYPE_Q8_0 && DK == 128 && DV == 128);
    const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_supports_tiling]=])
    mini_replace_attention_code(code "${before}" "${after}")
    mini_replace_attention_code(code "                                kv_is_f32_or_f16 &&"
                                     "                                kv_supports_tiling &&")

    set(grouped_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/backend")
    set(insert "#include \"vec.h\"\n")
    mini_replace_attention_code(code "${insert}" "${insert}#include \"lfm3_q8_attention.h\"\n")

    set(before [=[        if (ic_start < nek1) {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                    params, dst, q_head, q_head + 1, ic_start, ic_end,
                    chunk_partials, partial_stride);
            }]=])
    set(after [=[        if (ic_start < nek1) {
            bool grouped = false;
#if MINI_Q8_GROUPED_ATTENTION
            grouped = k->type == GGML_TYPE_Q8_0 &&
                mini_q8_attention_group(dst, ic_start, ic_end, chunk_partials, partial_stride);
#endif
            if (!grouped) {
                for (int64_t q_head = 0; q_head < neq2; q_head++) {
                    ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                        params, dst, q_head, q_head + 1, ic_start, ic_end,
                        chunk_partials, partial_stride);
                }
            }]=])
    mini_replace_attention_code(code "${before}" "${after}")

    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-ops-lfm3.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${code}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${grouped_dir}")
    list(REMOVE_ITEM sources "${cpu_source}")
    list(APPEND sources "${generated_source}" "${grouped_dir}/lfm3_q8_attention.cpp")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()
