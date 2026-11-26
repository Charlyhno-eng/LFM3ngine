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

function(mini_tune_llama_cpu target)
    get_target_property(source_dir ${target} SOURCE_DIR)
    get_target_property(sources ${target} SOURCES)
    set(cpu_source "ggml-cpu/ggml-cpu.c")
    set(stock_schedule "if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source_dir}/${cpu_source}")
    file(READ "${source_dir}/${cpu_source}" cpu_code)
    string(FIND "${cpu_code}" "${stock_schedule}" schedule_pos)
    if(NOT cpu_source IN_LIST sources OR schedule_pos EQUAL -1)
        message(FATAL_ERROR "Review the single-token CPU schedule when updating llama.cpp.")
    endif()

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
