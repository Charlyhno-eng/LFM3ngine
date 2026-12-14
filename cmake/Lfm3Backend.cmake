# The pinned llama.cpp release builds every model implementation by default.
# Keep its shared loader and kernels and narrow its architecture dispatch.
function(mini_restrict_llama_to_lfm3 target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(model_source "${source_dir}/llama-model.cpp")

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
    if (arch != LLM_ARCH_LFM3) {
        throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }
    return new llama_model_lfm3(params);
}
]=])
    set(model_code "${before_factory}${factory}${after_factory}")
    set(memory_signature "llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {")
    set(graph_signature "\nggml_cgraph * llama_model::build_graph(")
    string(FIND "${model_code}" "${memory_signature}" memory_start)
    string(FIND "${model_code}" "${graph_signature}" memory_end)
    if(memory_start EQUAL -1 OR memory_end LESS_EQUAL memory_start OR
            NOT model_code MATCHES "res = new llama_memory_hybrid_iswa")
        message(FATAL_ERROR "Review LFM3 memory creation when updating llama.cpp.")
    endif()
    string(SUBSTRING "${model_code}" 0 ${memory_start} before_memory)
    string(SUBSTRING "${model_code}" ${memory_end} -1 after_memory)
    set(memory [=[
    // The non-causal decision graph processes the full prompt without state.
    if (!hparams.causal_attn) {
        return nullptr;
    }

    // LFM3 always combines sliding-window attention with short convolution.
    return new llama_memory_hybrid_iswa(
            /* model             */ *this,
            /* no_alloc          */ params.no_alloc,
            /* attn_type_k       */ params.type_k,
            /* attn_type_v       */ params.type_v,
            /* attn_v_trans      */ !cparams.flash_attn,
            /* attn_swa_full     */ params.swa_full,
            /* attn_kv_size      */ cparams.n_ctx_seq,
            /* attn_n_ubatch     */ cparams.n_ubatch,
            /* recurrent_type_r  */ GGML_TYPE_F32,
            /* recurrent_type_s  */ GGML_TYPE_F32,
            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
            /* n_seq_max         */ cparams.n_seq_max,
            /* n_rs_seq          */ cparams.n_rs_seq,
            /* offload           */ cparams.offload_kqv,
            /* unified           */ cparams.kv_unified,
            /* filter_attn       */ nullptr,
            /* filter_recr       */ nullptr);
}
]=])

    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/llama-model-lfm3.cpp")
    file(CONFIGURE OUTPUT "${generated_source}"
        CONTENT "${before_memory}${memory_signature}\n${memory}${after_memory}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    list(REMOVE_ITEM sources "llama-model.cpp")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_compact_llama_bpe target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(vocab_source "llama-vocab.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${vocab_source}")
    file(READ "${source_dir}/${vocab_source}" vocab_code)

    set(ranks_start "    struct pair_hash {")
    set(ranks_end "    std::unordered_map<std::pair<std::string, std::string>, int, pair_hash> bpe_ranks;\n")
    set(find_rank [=[    auto it = pimpl->bpe_ranks.find(std::make_pair(token_left, token_right));
    if (it == pimpl->bpe_ranks.end()) {
        return -1;
    }

    return it->second;]=])
    set(serialize_start "    int max_rank = -1;\n    for (const auto & pair : pimpl->bpe_ranks)")
    set(serialize_end "\n}\n\nstd::vector<char> llama_vocab::get_precompiled_charsmap")
    string(FIND "${vocab_code}" "${ranks_start}" start)
    string(FIND "${vocab_code}" "${ranks_end}" end)
    string(FIND "${vocab_code}" "${find_rank}" lookup)
    string(FIND "${vocab_code}" "${serialize_start}" serial_start)
    string(FIND "${vocab_code}" "${serialize_end}" serial_end)
    if(NOT vocab_source IN_LIST sources OR start EQUAL -1 OR end LESS_EQUAL start
            OR lookup EQUAL -1 OR serial_start EQUAL -1 OR serial_end LESS_EQUAL serial_start)
        message(FATAL_ERROR "Review BPE merge storage when updating llama.cpp.")
    endif()

    string(SUBSTRING "${vocab_code}" 0 ${serial_start} before)
    string(SUBSTRING "${vocab_code}" ${serial_end} -1 after)
    set(vocab_code "${before}    return pimpl->bpe_ranks.serialize();${after}")

    string(LENGTH "${ranks_end}" length)
    math(EXPR end "${end} + ${length}")
    string(SUBSTRING "${vocab_code}" 0 ${start} before)
    string(SUBSTRING "${vocab_code}" ${end} -1 after)
    set(vocab_code "${before}    mini_bpe_merges bpe_ranks;\n${after}")

    set(load_start "                const int n_merges = gguf_get_arr_n(ctx, merges_keyidx);")
    set(load_end "                    bpe_ranks.emplace(std::make_pair(std::move(first), std::move(second)), i);\n                }")
    foreach(block RANGE 1 2)
        string(FIND "${vocab_code}" "${load_start}" start)
        string(FIND "${vocab_code}" "${load_end}" end)
        if(start EQUAL -1 OR end LESS_EQUAL start)
            message(FATAL_ERROR "Review BPE merge loading when updating llama.cpp.")
        endif()
        string(LENGTH "${load_end}" length)
        math(EXPR end "${end} + ${length}")
        string(SUBSTRING "${vocab_code}" 0 ${start} before)
        string(SUBSTRING "${vocab_code}" ${end} -1 after)
        set(vocab_code "${before}                bpe_ranks.load(ctx, merges_keyidx);${after}")
    endforeach()
    string(REPLACE "${find_rank}" "    return pimpl->bpe_ranks.rank(token_left, token_right);" vocab_code "${vocab_code}")

    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/llama-vocab-mini.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "#include \"lfm3_bpe_merges.h\"\n${vocab_code}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
        INCLUDE_DIRECTORIES "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/backend")
    list(REMOVE_ITEM sources "${vocab_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_static_llama_metadata target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(arch_source "llama-arch.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${arch_source}")
    file(READ "${source_dir}/${arch_source}" code)
    if(NOT arch_source IN_LIST sources)
        message(FATAL_ERROR "Review the GGUF metadata tables when updating llama.cpp.")
    endif()

    mini_replace_pinned_source(code "static const std::map<llm_kv, const char *> LLM_KV_NAMES"
        "static constexpr mini_metadata_table<llm_kv, const char *, LLM_KV_DENSE_3_FEAT_OUT> LLM_KV_NAMES")
    mini_replace_pinned_source(code "static const std::map<llm_tensor, const char *> LLM_TENSOR_NAMES"
        "static constexpr mini_metadata_table<llm_tensor, const char *, LLM_TENSOR_ATTN_V_EXPS> LLM_TENSOR_NAMES")
    mini_replace_pinned_source(code "static const std::map<llm_tensor, llm_tensor_info> LLM_TENSOR_INFOS"
        "static constexpr mini_metadata_table<llm_tensor, llm_tensor_info, LLM_TENSOR_ATTN_V_EXPS> LLM_TENSOR_INFOS")
    mini_replace_pinned_source(code "LLM_TENSOR_NAMES.find(tensor) == LLM_TENSOR_NAMES.end()"
        "!LLM_TENSOR_NAMES.contains(tensor)")

    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/llama-arch-mini.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "#include \"lfm3_metadata_table.h\"\n${code}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
        INCLUDE_DIRECTORIES "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/backend")
    list(REMOVE_ITEM sources "${arch_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_size_optimize_model_loader target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    # Keep throughput-oriented settings for graph execution, sampling and the CPU kernels.
    set_source_files_properties(
        "${CMAKE_CURRENT_BINARY_DIR}/llama-model-lfm3.cpp"
        "${CMAKE_CURRENT_BINARY_DIR}/llama-arch-mini.cpp"
        "${source_dir}/llama-io.cpp"
        "${source_dir}/llama-mmap.cpp"
        "${source_dir}/llama-model-loader.cpp"
        TARGET_DIRECTORY ${target} PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Release>:-Os>")
endfunction()

function(mini_use_builtin_cpu_device target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(source "llama.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${source}")
    file(READ "${source_dir}/${source}" code)

    set(probe_start "bool llama_supports_gpu_offload(void) {")
    set(probe_end "const char * llama_version(void) {")
    string(FIND "${code}" "${probe_start}" start)
    string(FIND "${code}" "${probe_end}" end)
    if(NOT "${source}" IN_LIST sources OR start EQUAL -1 OR end LESS_EQUAL start)
        message(FATAL_ERROR "Review llama.cpp backend discovery when updating llama.cpp.")
    endif()
    string(SUBSTRING "${code}" 0 ${start} before)
    string(SUBSTRING "${code}" ${end} -1 after)
    set(code "${before}bool llama_supports_gpu_offload(void) { return false; }\nbool llama_supports_rpc(void) { return false; }\n\n${after}")
    mini_replace_pinned_source(code [=[

    if (!ggml_backend_reg_count()) {
        ggml_backend_load_all();
    }
]=] "")

    set(device_start "static bool llama_prepare_model_devices(")
    set(device_end "// Returns 0 on success, -1 on error, and -2 on cancellation via llama_progress_callback")
    string(FIND "${code}" "${device_start}" start)
    string(FIND "${code}" "${device_end}" end)
    if(start EQUAL -1 OR end LESS_EQUAL start)
        message(FATAL_ERROR "Review llama.cpp device selection when updating llama.cpp.")
    endif()
    string(SUBSTRING "${code}" 0 ${start} before)
    string(SUBSTRING "${code}" ${end} -1 after)
    set(selection [=[
static bool llama_prepare_model_devices(const llama_model_params & params, llama_model *) {
    // An empty model device list uses the CPU device registered by GGML.
    if ((params.devices && params.devices[0]) || params.split_mode == LLAMA_SPLIT_MODE_TENSOR ||
            !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        LLAMA_LOG_ERROR("%s: this build uses the built-in CPU device\n", __func__);
        return false;
    }
    return true;
}

]=])
    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/llama-cpu-only.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${before}${selection}${after}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    list(REMOVE_ITEM sources "${source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_expose_llama_scheduler target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(context_source "llama-context.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${context_source}")
    file(READ "${source_dir}/${context_source}" context_code)
    if(NOT context_source IN_LIST sources OR NOT context_code MATCHES "llama_context::get_sched")
        message(FATAL_ERROR "Review the context scheduler accessor when updating llama.cpp.")
    endif()
    set(accessor [=[
extern "C" LLAMA_API ggml_backend_sched_t mini_llama_get_scheduler(struct llama_context * ctx);

ggml_backend_sched_t mini_llama_get_scheduler(struct llama_context * ctx) {
    return ctx->get_sched();
}
]=])
    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/llama-context-mini.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${context_code}\n${accessor}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    list(REMOVE_ITEM sources "${context_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_configure_cpu_buffers target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(backend_source "ggml-backend.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${backend_source}")
    file(READ "${source_dir}/${backend_source}" backend_code)
    if(NOT backend_source IN_LIST sources)
        message(FATAL_ERROR "Review the GGML backend sources when updating llama.cpp.")
    endif()

    mini_replace_pinned_source(backend_code
        "if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0)" "if (buffer->size == 0)")
    mini_replace_pinned_source(backend_code [=[
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
]=] "")
    mini_replace_pinned_source(backend_code
        "GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||\n"
        "GGML_ASSERT(\n")

    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT GGML_CPU_HBM)
        mini_allocate_cpu_buffers_on_demand(backend_code)
    endif()
    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-backend-mini.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${backend_code}" @ONLY)
    list(REMOVE_ITEM sources "${backend_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_allocate_cpu_buffers_on_demand variable)
    set(backend_code "${${variable}}")
    set(allocator "static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {\n")
    set(unmap_buffer [=[
static void mini_unmap_cpu_buffer(ggml_backend_buffer_t buffer) {
    munmap(buffer->context, buffer->size);
}

]=])
    set(mapped_allocator [=[
    // Large CPU buffers include the attention cache. Keep untouched pages
    // backed by the kernel's zero page instead of faulting them in with memset.
    if (size >= 2 * 1024 * 1024) {
        void * data = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (data != MAP_FAILED) {
            auto iface = ggml_backend_cpu_buffer_i;
            iface.free_buffer = mini_unmap_cpu_buffer;
            iface.clear = [](ggml_backend_buffer_t buffer, uint8_t value) {
                if (value != 0 || madvise(buffer->context, buffer->size, MADV_DONTNEED) != 0) {
                    ggml_backend_cpu_buffer_clear(buffer, value);
                }
            };
            return ggml_backend_buffer_init(buft, iface, data, size);
        }
    }
]=])
    mini_replace_pinned_source(backend_code "${allocator}" "${unmap_buffer}${allocator}${mapped_allocator}")
    set(discard_scratch [=[
extern "C" {
GGML_API void mini_discard_cpu_compute_buffer(ggml_backend_buffer_t buffer);
void mini_discard_cpu_graph_buffers(ggml_gallocr_t allocator);
GGML_API void mini_discard_cpu_sched_buffers(ggml_backend_sched_t sched);

void mini_discard_cpu_compute_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE && buffer->iface.free_buffer == mini_unmap_cpu_buffer) {
        madvise(buffer->context, buffer->size, MADV_DONTNEED);
    }
}

void mini_discard_cpu_sched_buffers(ggml_backend_sched_t sched) {
    mini_discard_cpu_graph_buffers(sched->galloc);
}
}
]=])
    set(${variable} "#include <sys/mman.h>\n${backend_code}\n${discard_scratch}" PARENT_SCOPE)
endfunction()

function(mini_tune_cpu_graph_buffers target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(alloc_source "ggml-alloc.c")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${alloc_source}")
    file(READ "${source_dir}/${alloc_source}" alloc_code)
    set(inplace_check "        if (ggml_op_can_inplace(node->op)) {")
    string(FIND "${alloc_code}" "${inplace_check}" inplace_pos)
    if(NOT alloc_source IN_LIST sources OR inplace_pos EQUAL -1)
        message(FATAL_ERROR "Review CPU graph buffer reuse when updating llama.cpp.")
    endif()
    set(inplace_swiglu [=[        // The CPU split SwiGLU reads both values before writing each result.
        // The allocator's existing lifetime and layout checks still apply.
        const bool inplace_swiglu = node->op == GGML_OP_GLU && node->type == GGML_TYPE_F32 &&
                node->src[1] && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU &&
                galloc->bufts[buffer_id] == ggml_backend_cpu_buffer_type();
        if (inplace_swiglu || ggml_op_can_inplace(node->op)) {]=])
    string(REPLACE "${inplace_check}" "${inplace_swiglu}" alloc_code "${alloc_code}")
    set(discard_scratch [=[
GGML_API void mini_discard_cpu_compute_buffer(ggml_backend_buffer_t buffer);
void mini_discard_cpu_graph_buffers(ggml_gallocr_t allocator);

void mini_discard_cpu_graph_buffers(ggml_gallocr_t allocator) {
    for (int i = 0; i < allocator->n_buffers; ++i) {
        if (allocator->bufts[i] == ggml_backend_cpu_buffer_type() && allocator->buffers[i]) {
            struct vbuffer * buf = allocator->buffers[i];
            for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[c]; ++c) {
                mini_discard_cpu_compute_buffer(buf->chunks[c]);
            }
            // The allocator shares one buffer set for each buffer type.
            return;
        }
    }
}
]=])
    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-alloc-mini.c")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${alloc_code}\n${discard_scratch}" @ONLY)
    list(REMOVE_ITEM sources "${alloc_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_configure_cpu_dispatch target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(dispatch_source "ggml-cpu/ggml-cpu.c")
    set(device_source "ggml-cpu/ggml-cpu.cpp")
    if(NOT dispatch_source IN_LIST sources OR NOT device_source IN_LIST sources)
        message(FATAL_ERROR "Review GGML CPU dispatch when updating llama.cpp.")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${source_dir}/${dispatch_source}" "${source_dir}/${device_source}")
    file(READ "${source_dir}/${dispatch_source}" cpu_code)
    file(READ "${source_dir}/${device_source}" device_code)

    # LFM3 inference uses short convolution and attention. Training, vision
    # and other model families' sequence operators have no LFM3 graph nodes.
    set(unused_ops
        REPEAT_BACK SILU_BACK RMS_NORM_BACK GET_ROWS_BACK SOFT_MAX_BACK ROPE_BACK
        CONV_TRANSPOSE_1D IM2COL IM2COL_BACK IM2COL_3D COL2IM_1D CONV_2D CONV_3D
        CONV_2D_DW CONV_TRANSPOSE_2D POOL_1D POOL_2D POOL_2D_BACK UPSCALE
        PAD_REFLECT_1D TIMESTEP_EMBEDDING WIN_PART WIN_UNPART GET_REL_POS ADD_REL_POS
        FLASH_ATTN_BACK SSM_SCAN RWKV_WKV6 RWKV_WKV7 GATED_LINEAR_ATTN GATED_DELTA_NET
        LIGHTNING_INDEXER DSV4_HC_COMB DSV4_HC_PRE DSV4_HC_POST TOP_K_MASK
        CROSS_ENTROPY_LOSS CROSS_ENTROPY_LOSS_BACK OPT_STEP_ADAMW OPT_STEP_SGD)

    string(FIND "${cpu_code}" "static void ggml_compute_forward(" start)
    string(FIND "${cpu_code}" "// Android's libc implementation" end)
    if(start EQUAL -1 OR end LESS_EQUAL start)
        message(FATAL_ERROR "Review the GGML operator switch when updating llama.cpp.")
    endif()
    string(SUBSTRING "${cpu_code}" 0 ${start} before)
    math(EXPR length "${end} - ${start}")
    string(SUBSTRING "${cpu_code}" ${start} ${length} dispatch)
    string(SUBSTRING "${cpu_code}" ${end} -1 after)
    set(disabled_cases "")
    foreach(op IN LISTS unused_ops)
        set(case "        case GGML_OP_${op}:")
        string(REGEX MATCH "${case}\n +\\{[^}]*\\}[ \n]+break;\n" body "${dispatch}")
        if(NOT body)
            message(FATAL_ERROR "Review the GGML ${op} handler when updating llama.cpp.")
        endif()
        string(REPLACE "${body}" "" dispatch "${dispatch}")
        string(APPEND disabled_cases "${case}\n")
    endforeach()
    set(count_case "        case GGML_OP_COUNT:")
    mini_replace_pinned_source(dispatch "${count_case}"
        "${disabled_cases}            GGML_ABORT(\"operator %s is unavailable in the LFM3 CPU build\", ggml_op_name(tensor->op));\n${count_case}")
    set(cpu_code "${before}${dispatch}${after}")

    # Reject these operators in the device API before they can reach dispatch.
    set(supports "static bool ggml_backend_cpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {\n")
    mini_replace_pinned_source(device_code "${supports}"
        "${supports}    switch (op->op) {\n${disabled_cases}            return false;\n        default:\n            break;\n    }\n")

    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
        mini_tune_x86_cpu_dispatch(cpu_code)
        set(cpu_code "#include \"lfm3_matvec.h\"\n${cpu_code}")
    endif()
    set(generated_dispatch "${CMAKE_CURRENT_BINARY_DIR}/ggml-cpu-lfm3.c")
    set(generated_device "${CMAKE_CURRENT_BINARY_DIR}/ggml-cpu-device-lfm3.cpp")
    file(CONFIGURE OUTPUT "${generated_dispatch}" CONTENT "${cpu_code}" @ONLY)
    file(CONFIGURE OUTPUT "${generated_device}" CONTENT "${device_code}" @ONLY)
    set_source_files_properties("${generated_dispatch}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/backend")
    list(REMOVE_ITEM sources "${dispatch_source}" "${device_source}")
    list(APPEND sources "${generated_dispatch}" "${generated_device}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_tune_x86_cpu_dispatch variable)
    set(cpu_code "${${variable}}")
    set(stock_schedule "if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {")
    set(chunk_setup "    // Now select a reasonable chunk size.")
    set(row_tiling "    // block-tiling attempt")
    string(FIND "${cpu_code}" "${stock_schedule}" schedule_pos)
    string(FIND "${cpu_code}" "${chunk_setup}" chunk_pos)
    string(FIND "${cpu_code}" "${row_tiling}" tiling_pos)
    if(schedule_pos EQUAL -1 OR chunk_pos EQUAL -1 OR tiling_pos EQUAL -1)
        message(FATAL_ERROR "Review the single-token CPU projections when updating llama.cpp.")
    endif()

    set(prefetch_rows [=[#if defined(__AVX512F__)
    if (!params->use_ref && num_rows_per_vec_dot == 1 && ne11 == 1 && ne12 == 1 && ne13 == 1 &&
            (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)) {
        if (ir0_start >= ir0_end) {
            return;
        }
        const char * weights = src0->data;
        float * out = dst->data;
        const int64_t lookahead = MINI_K_PREFETCH_LOOKAHEAD;
        const int64_t prefetch_end = MIN(ir0_end, ne01 - lookahead);
#if MINI_X86_K_ROWS
        if (ggml_is_contiguous(src0)) {
            const int64_t rows = ir0_end - ir0_start;
            const int64_t prefetch_rows = MAX(0, prefetch_end - ir0_start);
            const char * first = weights + ir0_start * nb01;
            if (type == GGML_TYPE_Q4_K) {
                mini_q4_k_rows(ne00, out + ir0_start, first, wdata, nb01, rows, prefetch_rows);
            } else {
                mini_q6_k_rows(ne00, out + ir0_start, first, wdata, nb01, rows, prefetch_rows);
            }
            return;
        }
#endif
        const uintptr_t page_mask = ~(uintptr_t) (4096 - 1);
        uintptr_t next = (uintptr_t) weights + (ir0_start + lookahead) * nb01;
        uintptr_t prev_page = (next - nb01) & page_mask;
        int64_t row = ir0_start;

        // Start each new weight page ahead of the sequential reads within it.
        for (; row < prefetch_end; ++row, next += nb01) {
            const uintptr_t page = next & page_mask;
            if (page != prev_page) {
                _mm_prefetch((const char *) page, _MM_HINT_NTA);
                prev_page = page;
            }
            vec_dot(ne00, out + row, 0, weights + row * nb01, 0, wdata, 0, 1);
        }
        for (; row < ir0_end; ++row) {
            vec_dot(ne00, out + row, 0, weights + row * nb01, 0, wdata, 0, 1);
        }
        return;
    }
#endif

]=])
    string(REPLACE "${row_tiling}" "${prefetch_rows}${row_tiling}" cpu_code "${cpu_code}")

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

    set(pool_member "struct ggml_threadpool {\n")
    set(pool_tail "    enum ggml_status ec;\n};")
    set(pool_init "        threadpool->n_barrier_passed = 0;\n")
    set(matmul "void ggml_compute_forward_mul_mat(\n")
    foreach(anchor pool_member pool_tail pool_init matmul)
        string(FIND "${cpu_code}" "${${anchor}}" offset)
        string(FIND "${cpu_code}" "${${anchor}}" last REVERSE)
        if(offset EQUAL -1 OR NOT offset EQUAL last)
            message(FATAL_ERROR "Review the LFM3 CPU threadpool when updating llama.cpp.")
        endif()
    endforeach()
    string(REPLACE "${pool_tail}" "    enum ggml_status ec;\n    atomic_bool mini_short_decode;\n};"
        cpu_code "${cpu_code}")
    string(REPLACE "${pool_init}" "${pool_init}        atomic_init(&threadpool->mini_short_decode, true);\n"
        cpu_code "${cpu_code}")
    set(short_decode_accessors [=[#include "lfm3_short_decode.h"

void mini_cpu_set_short_decode(struct ggml_threadpool *pool, bool enabled) {
    if (atomic_load_explicit(&pool->mini_short_decode, memory_order_relaxed) != enabled) {
        atomic_store_explicit(&pool->mini_short_decode, enabled, memory_order_relaxed);
    }
}

bool mini_cpu_short_decode(const struct ggml_threadpool *pool) {
    return atomic_load_explicit(&pool->mini_short_decode, memory_order_relaxed);
}

]=])
    string(REPLACE "${matmul}" "${short_decode_accessors}${matmul}" cpu_code "${cpu_code}")

    if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        set(graph_fusion "static int ggml_cpu_try_fuse_ops(")
        string(REPLACE "${graph_fusion}" "#include \"lfm3_swiglu_matvec.h\"\n\n${graph_fusion}"
            cpu_code "${cpu_code}")
        set(rms_fusion "    if (node->op == GGML_OP_RMS_NORM) {\n        // RMS_NORM + MUL fusion")
        set(fusion_init "            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);")
        set(swiglu_init [=[
#if MINI_X86_K_ROWS
            // Leave explicitly forced tiled matmuls on the regular graph path.
            const char *tiled = getenv("GGML_CPU_TILED_MM_FORCE");
            mini_swiglu_matvec_enabled = !(tiled && atoi(tiled) == 1);
#endif]=])
        set(swiglu_fusion [=[#if MINI_X86_K_ROWS
    if (node->op == GGML_OP_GLU && mini_cpu_short_decode(params->threadpool) &&
        node_n + 1 < cgraph->n_nodes &&
        cgraph->nodes[node_n + 1]->op == GGML_OP_MUL_MAT) {
        const enum ggml_op ops[] = { GGML_OP_GLU, GGML_OP_MUL_MAT };
        const int outputs[] = { node_n + 1 };
        if (ggml_can_fuse_subgraph(cgraph, node_n, 2, ops, outputs, 1) &&
            mini_fuse_swiglu_matvec(params, node, cgraph->nodes[node_n + 1])) {
            return 1;
        }
    }
#endif
]=])
        foreach(anchor graph_fusion rms_fusion fusion_init)
            string(FIND "${cpu_code}" "${${anchor}}" offset)
            if(offset EQUAL -1)
                message(FATAL_ERROR "Review the LFM3 feed-forward graph fusion when updating llama.cpp.")
            endif()
        endforeach()
        string(REPLACE "${rms_fusion}" "${swiglu_fusion}${rms_fusion}" cpu_code "${cpu_code}")
        string(REPLACE "${fusion_init}" "${fusion_init}\n${swiglu_init}" cpu_code "${cpu_code}")

        set(pool_free "    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));")
        set(quantized "    ggml_barrier(params->threadpool);\n\n#if GGML_USE_LLAMAFILE")
        foreach(anchor pool_free quantized)
            string(FIND "${cpu_code}" "${${anchor}}" offset)
            string(FIND "${cpu_code}" "${${anchor}}" last REVERSE)
            if(offset EQUAL -1 OR NOT offset EQUAL last)
                message(FATAL_ERROR "Review the LFM3 output projection when updating llama.cpp.")
            endif()
        endforeach()
        string(REPLACE "${pool_member}" "${pool_member}    struct mini_fast_output * fast_output;\n" cpu_code "${cpu_code}")
        string(REPLACE "${pool_init}" "${pool_init}        threadpool->fast_output = NULL;\n" cpu_code "${cpu_code}")
        string(REPLACE "${pool_free}"
            "#if MINI_FAST_OUTPUT_KERNEL\n    mini_free_fast_output(threadpool->fast_output);\n#endif\n${pool_free}"
            cpu_code "${cpu_code}")
        string(REPLACE "${matmul}" "#include \"lfm3_output_cpu.h\"\n\n${matmul}" cpu_code "${cpu_code}")
        set(tiled_matmul "    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {")
        string(FIND "${cpu_code}" "${tiled_matmul}" offset)
        if(offset EQUAL -1)
            message(FATAL_ERROR "Review the LFM3 decode cache when updating llama.cpp.")
        endif()
        set(prepare_q3 [=[#if MINI_FAST_OUTPUT_KERNEL && MINI_Q3_DECODE
    struct mini_fast_output *output = params->threadpool->fast_output;
    const struct mini_q3_tile *tiles = output && output->q3 ?
        mini_q3_prepare(output->q3, params, src0, src1) : NULL;
#endif
]=])
        string(REPLACE "${tiled_matmul}" "${prepare_q3}${tiled_matmul}" cpu_code "${cpu_code}")
        set(fast_projection [=[    ggml_barrier(params->threadpool);

#if MINI_FAST_OUTPUT_KERNEL
#if MINI_Q3_DECODE
    if (tiles && ggml_is_vector(src1) && ggml_is_vector(dst) && ggml_is_contiguous(dst) &&
        vec_dot_type == GGML_TYPE_Q8_K && (src1->type != vec_dot_type || ggml_is_contiguous(src1))) {
        const int rows = ne0 / nth;
        const int blocks = ne00 / QK_K;
        const void *input = src1->type == vec_dot_type ? src1->data : params->wdata;
        const int stride = rows / 16 * blocks * MINI_Q3_TILES_PER_BLOCK;
        const float *bias = (const float *)(tiles + nth * stride);
        mini_q3_rows(tiles + ith * stride, input, blocks, bias + ith * rows, (float *)dst->data + ith * rows, rows);
        return;
    }
#endif
    if (mini_compute_fast_output(params, dst)) {
        return;
    }
#endif

#if GGML_USE_LLAMAFILE]=])
        string(REPLACE "${quantized}" "${fast_projection}" cpu_code "${cpu_code}")
    endif()
    set(${variable} "${cpu_code}" PARENT_SCOPE)
endfunction()

function(mini_vectorize_q4_k_scales variable kernel_start)
    set(code "${${variable}}")
    string(SUBSTRING "${code}" ${kernel_start} -1 kernel)
    string(FIND "${kernel}" "\n#elif defined __AVX__" avx_end)
    if(avx_end EQUAL -1)
        message(FATAL_ERROR "Review the Q4_K SIMD scale unpacking when updating llama.cpp.")
    endif()
    string(SUBSTRING "${kernel}" 0 ${avx_end} avx2)
    string(SUBSTRING "${kernel}" ${avx_end} -1 fallback)

    set(scalars [=[    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];]=])
    set(stock [=[        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));]=])
    set(vector [=[        // Bytes 0..7 contain the first scales/mins and the top two bits
        // of the rest. Bytes 8..11 contain the remaining low nibbles.
        // The unaligned load also reads the first four weight bytes.
        const __m128i packed = _mm_loadu_si128((const __m128i *) x[i].scales);
        const __m128i low_order = _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
        const __m128i high_order = _mm_setr_epi8(-1, -1, -1, -1, 0, 1, 2, 3, -1, -1, -1, -1, 4, 5, 6, 7);
        const __m128i low_packed = _mm_shuffle_epi8(packed, low_order);
        const __m128i low = _mm_blend_epi16(low_packed, _mm_srli_epi16(low_packed, 4), 0xc0);
        const __m128i high = _mm_shuffle_epi8(packed, high_order);
        const __m128i low_mask = _mm_setr_epi32(0x3f3f3f3f, 0x0f0f0f0f, 0x3f3f3f3f, 0x0f0f0f0f);
        const __m128i high_bits = _mm_and_si128(_mm_srli_epi16(high, 2), _mm_set1_epi8(0x30));
        const __m128i bytes = _mm_ternarylogic_epi32(low, low_mask, high_bits, 0xea); // (low & low_mask) | high_bits
        const uint8_t * GGML_RESTRICT q4 = x[i].qs;
        const int8_t  * GGML_RESTRICT q8 = y[i].qs;
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(bytes);]=])
    string(FIND "${avx2}" "${scalars}" scalars_pos)
    string(FIND "${avx2}" "${stock}" stock_pos)
    if(scalars_pos EQUAL -1 OR stock_pos EQUAL -1)
        message(FATAL_ERROR "Review the Q4_K SIMD scale unpacking when updating llama.cpp.")
    endif()
    string(REPLACE "${scalars}"
        "#if !defined(__AVX2__) || !defined(__AVX512VL__)\n${scalars}\n#endif" avx2 "${avx2}")
    string(REPLACE "${stock}" "#if defined(__AVX512VL__)\n${vector}\n#else\n${stock}\n#endif" avx2 "${avx2}")
    string(SUBSTRING "${code}" 0 ${kernel_start} before)
    set(${variable} "${before}${avx2}${fallback}" PARENT_SCOPE)
endfunction()

# Build a row loop around the same SIMD math as ggml's per-row entry point.
function(mini_inline_x86_k_rows variable quant kernel_start)
    set(code "${${variable}}")
    string(SUBSTRING "${code}" ${kernel_start} -1 kernel)
    set(count "    const int nb = n / QK_K;")
    set(avx2 "#if defined __AVX2__\n")
    string(FIND "${kernel}" "${count}" count_start)
    string(FIND "${kernel}" "${avx2}" avx2_start)
    string(FIND "${kernel}" "\n#elif defined __AVX__" avx2_end)
    if(count_start EQUAL -1 OR avx2_start LESS_EQUAL count_start OR avx2_end LESS_EQUAL avx2_start)
        message(FATAL_ERROR "Review the ${quant}_K row kernel when updating llama.cpp.")
    endif()
    math(EXPR setup_length "${avx2_start} - ${count_start}")
    string(LENGTH "${avx2}" avx2_length)
    math(EXPR body_start "${avx2_start} + ${avx2_length}")
    math(EXPR body_length "${avx2_end} - ${body_start}")
    string(SUBSTRING "${kernel}" ${count_start} ${setup_length} setup)
    string(SUBSTRING "${kernel}" ${body_start} ${body_length} body)
    string(FIND "${body}" "    *s = " result)
    if(result EQUAL -1)
        message(FATAL_ERROR "Review the ${quant}_K row reduction when updating llama.cpp.")
    endif()
    string(REPLACE "    *s = " "    return " body "${body}")

    # Only substitute the integer products. The bias and floating-point
    # operations keep the upstream order, including the horizontal reduction.
    if(quant STREQUAL "q4")
        set(masks "    const __m256i m4 = _mm256_set1_epi8(0xF);")
        set(first "        const __m128i sc128")
        set(last "        __m256 vd =")
        set(products "        const __m256i sumi = mini_q4_k_scaled_products(q4, q8, _mm256_castsi256_si128(mins_and_scales));")
    else()
        set(masks [=[    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);]=])
        set(first "        __m256i sumi =")
        set(last "        sumi = _mm256_sub_epi32")
        set(products "        __m256i sumi = mini_q6_k_scaled_products(q4, qh, q8, scales);")
    endif()
    string(FIND "${body}" "${masks}" masks_start)
    string(FIND "${body}" "${first}" products_start)
    string(FIND "${body}" "${last}" products_end)
    if(masks_start EQUAL -1 OR products_start LESS_EQUAL masks_start OR products_end LESS_EQUAL products_start)
        message(FATAL_ERROR "Review the ${quant}_K VNNI integration when updating llama.cpp.")
    endif()
    string(SUBSTRING "${body}" 0 ${products_start} before_products)
    math(EXPR products_length "${products_end} - ${products_start}")
    string(SUBSTRING "${body}" ${products_start} ${products_length} stock_products)
    string(SUBSTRING "${body}" ${products_end} -1 after_products)
    string(REPLACE "${masks}" "#if !MINI_X86_K_VNNI\n${masks}\n#endif" before_products "${before_products}")
    set(body "${before_products}#if MINI_X86_K_VNNI\n${products}\n#else\n${stock_products}#endif\n${after_products}")

    set(rows [=[
#if MINI_X86_K_ROWS
static inline __attribute__((always_inline)) float mini_@quant@_k_dot(
        int n, const block_@quant@_K * GGML_RESTRICT x, const block_q8_K * GGML_RESTRICT y) {
@setup@@body@
}

void mini_@quant@_k_rows(int n, float * out, const char * weights, const void * activation,
                         size_t stride, int64_t rows, int64_t prefetch_rows) {
    const uintptr_t page_mask = ~(uintptr_t) (4096 - 1);
    uintptr_t next = (uintptr_t) weights + MINI_K_PREFETCH_LOOKAHEAD * stride;
    uintptr_t prev_page = (next - stride) & page_mask;
    int64_t row = 0;
    for (; row < prefetch_rows; ++row, weights += stride, next += stride) {
        const uintptr_t page = next & page_mask;
        if (page != prev_page) {
            _mm_prefetch((const char *) page, _MM_HINT_NTA);
            prev_page = page;
        }
        out[row] = mini_@quant@_k_dot(n, (const block_@quant@_K *) weights, activation);
    }
    for (; row < rows; ++row, weights += stride) {
        out[row] = mini_@quant@_k_dot(n, (const block_@quant@_K *) weights, activation);
    }
}
#endif
]=])
    string(CONFIGURE "${rows}" rows @ONLY)
    set(${variable} "${code}\n${rows}" PARENT_SCOPE)
endfunction()

function(mini_tune_x86_k_quants target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(quant_dir "ggml-cpu/arch/x86")
    set(quant_source "${quant_dir}/quants.c")
    if(NOT quant_source IN_LIST sources)
        message(FATAL_ERROR "Review the x86 quantized kernels when updating llama.cpp.")
    endif()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${quant_source}")
    file(READ "${source_dir}/${quant_source}" quant_code)
    set(q8_reference "    quantize_row_q8_K_ref(x, y, k);")
    string(FIND "${quant_code}" "${q8_reference}" first)
    string(FIND "${quant_code}" "${q8_reference}" last REVERSE)
    if(first EQUAL -1 OR NOT first EQUAL last)
        message(FATAL_ERROR "Review Q8_K activation quantization when updating llama.cpp.")
    endif()
    set(q8_wrapper "void quantize_row_q8_K(")
    string(REPLACE "${q8_wrapper}" "#include \"lfm3_q8_k_quantize.h\"\n\n${q8_wrapper}" quant_code "${quant_code}")
    set(q8_dispatch [=[#if MINI_X86_K_ROWS && defined(__AVX512BW__)
    mini_quantize_q8_k(x, y, k);
#else
    quantize_row_q8_K_ref(x, y, k);
#endif]=])
    string(REPLACE "${q8_reference}" "${q8_dispatch}" quant_code "${quant_code}")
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
        if(quant STREQUAL "q4")
            mini_vectorize_q4_k_scales(quant_code ${kernel_start})
        endif()
        mini_inline_x86_k_rows(quant_code ${quant} ${kernel_start})
    endforeach()

    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-x86-quants-lfm3.c")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT
        "#include \"lfm3_matvec.h\"\n#include \"lfm3_matvec_vnni.h\"\n${quant_code}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${source_dir}/${quant_dir};${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/backend")
    set_source_files_properties("${generated_source}" "${CMAKE_CURRENT_BINARY_DIR}/ggml-cpu-lfm3.c"
        TARGET_DIRECTORY ${target} PROPERTIES COMPILE_DEFINITIONS MINI_GCC_K_QUANTS)
    list(REMOVE_ITEM sources "${quant_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()

function(mini_replace_pinned_source variable before after)
    string(FIND "${${variable}}" "${before}" position)
    if(position EQUAL -1)
        message(FATAL_ERROR "Review the pinned llama.cpp source replacement: ${before}")
    endif()
    string(REPLACE "${before}" "${after}" code "${${variable}}")
    set(${variable} "${code}" PARENT_SCOPE)
endfunction()

function(mini_tune_x86_tiled_offsets target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(tiled_dir "${source_dir}/ggml-cpu/tiled")
    set(tiled_source "ggml-cpu/tiled/tiled-kernel.cpp")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${tiled_source}")
    file(READ "${source_dir}/${tiled_source}" tiled_code)
    set(offset_loop "    if constexpr (HAS_MIN) {\n        for (int s = 0; s < NB; s++) {")
    string(FIND "${tiled_code}" "${offset_loop}" first)
    string(FIND "${tiled_code}" "${offset_loop}" last REVERSE)
    if(NOT tiled_source IN_LIST sources OR first EQUAL -1 OR NOT first EQUAL last)
        message(FATAL_ERROR "Review the tiled VNNI weight offsets when updating llama.cpp.")
    endif()

    set(paired_offsets [=[#if defined(__AVX512BW__)
    if constexpr (HAS_MIN && SUBBLK == 32) {
        // Q4_K and Q5_K offsets are unsigned six-bit values, and sums
        // of 32 signed activation bytes fit in signed 16 bits.
        for (int s = 0; s < NB; s += 2) {
            const int32_t *activation_sums = &bsums[(bs_off + s * NS) * bs_stride + j0];
            const __m512i lo = _mm512_add_epi32(_mm512_load_si512(activation_sums),
                                               _mm512_load_si512(activation_sums + bs_stride));
            const __m512i hi = _mm512_add_epi32(_mm512_load_si512(activation_sums + 2 * bs_stride),
                                               _mm512_load_si512(activation_sums + 3 * bs_stride));
            const __m512i pairs = _mm512_mask_blend_epi16(0xaaaaaaaa, lo, _mm512_slli_epi32(hi, 16));
            for (int t = 0; t < NUM_ROWS; t++) {
                const int32_t *mins = &src0.mins[(i0 + t) * nb_stride + nb_off + s];
                const __m512i offsets = _mm512_set1_epi32(mins[0]);
                s2_acc[t] = _mm512_dpwssd_epi32(s2_acc[t], pairs, offsets);
            }
        }
    } else
#endif
]=])
    string(REPLACE "${offset_loop}" "${paired_offsets}${offset_loop}" tiled_code "${tiled_code}")

    # The VNNI kernel consumes the original signed activations. It does
    # not need the per-row correction computed for the AVX2 kernel.
    set(repack [=[#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
    GGML_UNUSED(corr);
#if defined(__AVX512BW__)
    // Pack the Q4_K/Q5_K minima once for all 16-token bands. The
    // paired offset loop above reads only the even entries.
    if (SUBBLK == 32 && BIAS == 0) {
        for (int r = 0; r < n_rows * num_k; ++r) {
            int32_t *mins = tile->mins + r * 8;
            const __m256i m = _mm256_loadu_si256((const __m256i *)mins);
            _mm256_storeu_si256((__m256i *)mins, _mm256_or_si256(m, _mm256_srli_epi64(m, 16)));
        }
    }
#else
    GGML_UNUSED(tile); GGML_UNUSED(n_rows); GGML_UNUSED(num_k); GGML_UNUSED(BIAS);
#endif
#elif defined(__AVX2__)
    if (!corr) {]=])
    mini_replace_pinned_source(tiled_code "#if defined(__AVX2__)\n    if (!corr) {" "${repack}")

    # Start each integer dot product at the negative bias, shared by
    # all eight rows, to avoid subtracting the bias from every result.
    mini_replace_pinned_source(tiled_code "_mm512_set1_epi32(BIAS)" "_mm512_set1_epi32(-BIAS)")
    mini_replace_pinned_source(tiled_code "acc16[t] = _mm512_setzero_si512();" "acc16[t] = bias32;")
    mini_replace_pinned_source(tiled_code [=[            __m512i rawi = acc16[t];
            if constexpr (BIAS != 0) {
                rawi = _mm512_sub_epi32(rawi, bias32);
            }]=] "            const __m512i rawi = acc16[t];")

    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-tiled-kernel-lfm3.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${tiled_code}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${tiled_dir}")
    list(REMOVE_ITEM sources "${tiled_source}")
    list(APPEND sources "${generated_source}")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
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
    mini_replace_pinned_source(code "${insert}" "${kernel}${insert}")

    set(before [=[                if (v_to_float) {
                    v_to_float(v_data, V32, DV);]=])
    set(after [=[#if MINI_Q8_ATTENTION_KERNEL
                if (!params->use_ref && v->type == GGML_TYPE_Q8_0 && DV == 128) {
                    mini_q8_accumulate_v(VKQ32, (const block_q8_0 *) v_data, vs);
                } else
#endif
                if (v_to_float) {
                    v_to_float(v_data, V32, DV);]=])
    mini_replace_pinned_source(code "${before}" "${after}")

    set(before "    const ggml_type kv_type = k->type;\n")
    set(after [=[    const ggml_type kv_type = k->type;
    const ggml_to_float_t expand_q8 =
        kv_type == GGML_TYPE_Q8_0 ? ggml_get_type_traits(kv_type)->to_float : nullptr;
    float expanded_k[128];
]=])
    mini_replace_pinned_source(code "${before}" "${after}")

    set(before [=[                } else {
                    const float * k_f32_src = (const float *)k_data;]=])
    set(after [=[                } else if (expand_q8) {
                    expand_q8(k_data, expanded_k, DK);
                    for (int64_t dk = 0; dk < DK; ++dk) {
                        K_f32[dk * KV_TILE_SZ + tk] = expanded_k[dk];
                    }
                } else {
                    const float * k_f32_src = (const float *)k_data;]=])
    mini_replace_pinned_source(code "${before}" "${after}")

    set(before [=[                } else {
                    memcpy(V32 + tk * DV, v_data, DV * sizeof(float));]=])
    set(after [=[                } else if (expand_q8) {
                    expand_q8(v_data, V32 + tk * DV, DV);
                } else {
                    memcpy(V32 + tk * DV, v_data, DV * sizeof(float));]=])
    mini_replace_pinned_source(code "${before}" "${after}")

    set(before [=[    const bool kv_is_f32_or_f16 = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16);
    const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_is_f32_or_f16]=])
    set(after [=[    const bool kv_supports_tiling = k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 ||
        (MINI_Q8_ATTENTION_KERNEL && k->type == GGML_TYPE_Q8_0 && DK == 128 && DV == 128);
    const bool use_split_kv_path = !use_ref && (neq1 == 1 && neq3 == 1) && kv_supports_tiling]=])
    mini_replace_pinned_source(code "${before}" "${after}")
    mini_replace_pinned_source(code "                                kv_is_f32_or_f16 &&"
                                     "                                kv_supports_tiling &&")

    set(grouped_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../src/backend")
    set(insert "#include \"vec.h\"\n")
    mini_replace_pinned_source(code "${insert}"
        "${insert}#include \"lfm3_f16_attention.h\"\n#include \"lfm3_q8_attention.h\"\n#include \"lfm3_short_decode.h\"\n")

    set(before "    if (use_split_kv_path) {")
    set(after [=[#if MINI_Q8_GROUPED_ATTENTION
    // With one cache page, there is no split-KV reduction to preserve.
    if (!use_ref && neq1 == 1 && neq3 == 1 && q->type == GGML_TYPE_F32 &&
        k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 && nek1 < 512 &&
        mini_cpu_short_decode(params->threadpool) &&
        mini_q8_attention_short(dst, ith, nth, 0, nullptr)) {
        return;
    }
#endif

    if (use_split_kv_path) {]=])
    mini_replace_pinned_source(code "${before}" "${after}")

    set(before [=[        if (ic_start < nek1) {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                ggml_compute_forward_flash_attn_ext_f16_one_chunk(
                    params, dst, q_head, q_head + 1, ic_start, ic_end,
                    chunk_partials, partial_stride);
            }]=])
    set(after [=[        bool f16_grouped = false;
#if MINI_F16_GROUPED_ATTENTION
        f16_grouped = k->type == GGML_TYPE_F16 &&
            mini_f16_attention_group(dst, ith, nth, chunk_size, partials_base);
#endif
        bool q8_short = false;
#if MINI_Q8_GROUPED_ATTENTION
        // Padding and the sliding-window mask can leave whole KV chunks empty.
        q8_short = k->type == GGML_TYPE_Q8_0 && nek1 <= 1024 &&
            mini_cpu_short_decode(params->threadpool) &&
            mini_q8_attention_short(dst, ith, nth, chunk_size, partials_base);
#endif
        if (!f16_grouped && !q8_short && ic_start < nek1) {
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
    mini_replace_pinned_source(code "${before}" "${after}")
    set(before [=[        } else {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                float * q_partials = chunk_partials + q_head * partial_stride;]=])
    set(after [=[        } else if (!f16_grouped && !q8_short) {
            for (int64_t q_head = 0; q_head < neq2; q_head++) {
                float * q_partials = chunk_partials + q_head * partial_stride;]=])
    mini_replace_pinned_source(code "${before}" "${after}")

    set(insert "// Reduction function: combines partial results across KV chunks\n")
    mini_replace_pinned_source(code "${insert}"
        "#include \"lfm3_q8_prefill.inc\"\n\n${insert}")

    set(before [=[        // total rows in q
        const int64_t nr = neq1*neq2*neq3;]=])
    set(after [=[        const int64_t query_tiles = (neq1 + ggml_fa_tile_config::Q - 1) / ggml_fa_tile_config::Q;
        const int64_t grouped_tiles = query_tiles * nek2;
        const bool group_prefill = !use_ref && grouped_tiles >= nth && mini_q8_can_group_prefill(dst);
        const int64_t nr = group_prefill ? grouped_tiles : neq1*neq2*neq3;]=])
    mini_replace_pinned_source(code "${before}" "${after}")

    set(before [=[            if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);]=])
    set(after [=[            if (group_prefill) {
                mini_q8_group_prefill(params, dst, ir0, ir1);
            } else if (use_tiled) {
                ggml_compute_forward_flash_attn_ext_tiled(params, dst, ir0, ir1);]=])
    mini_replace_pinned_source(code "${before}" "${after}")

    set(generated_source "${CMAKE_CURRENT_BINARY_DIR}/ggml-ops-lfm3.cpp")
    file(CONFIGURE OUTPUT "${generated_source}" CONTENT "${code}" @ONLY)
    set_source_files_properties("${generated_source}" TARGET_DIRECTORY ${target}
        PROPERTIES INCLUDE_DIRECTORIES "${grouped_dir}")
    list(REMOVE_ITEM sources "${cpu_source}")
    list(APPEND sources "${generated_source}" "${grouped_dir}/lfm3_q8_attention.c"
        "${grouped_dir}/lfm3_f16_attention.c")
    set_property(TARGET ${target} PROPERTY SOURCES "${sources}")
endfunction()
