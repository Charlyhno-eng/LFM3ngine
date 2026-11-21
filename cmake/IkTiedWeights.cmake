# The pinned IK loader duplicates Qwen 3.5's tied embedding for the output,
# even when both tensors live in the same CPU buffer. The output repacker
# then makes its own packed copy. Share the embedding until that step.
set(ik_loader "${ik_SOURCE_DIR}/src/llama-load-tensors.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ik_loader}")
file(READ "${ik_loader}" ik_loader_source)
set(ik_tied_output [=[
        if (model.output == NULL) {
            model.output = create_tensor(ctx_output, tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab},
                    llama_model_loader::TENSOR_DUPLICATED);
        }
        int flags = llama_model_loader::TENSOR_NOT_REQUIRED;
]=])
string(FIND "${ik_loader_source}" "${ik_tied_output}" ik_tied_output_pos)
if(ik_tied_output_pos EQUAL -1)
    message(FATAL_ERROR "The ik_llama.cpp loader changed. Review the Qwen 3.5 tied weight fix.")
endif()
string(REPLACE "${ik_tied_output}" [=[
        if (model.output == NULL) {
            if (ml.repack_tensors && ctx_input == ctx_output && !ml.tensor_buft_overrides) {
                model.output = model.tok_embd;
            } else {
                model.output = create_tensor(ctx_output, tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab},
                        llama_model_loader::TENSOR_DUPLICATED);
            }
        }
        int flags = llama_model_loader::TENSOR_NOT_REQUIRED;
]=] ik_loader_source "${ik_loader_source}")
set(ik_patched_loader "${CMAKE_CURRENT_BINARY_DIR}/ik-llama-load-tensors.cpp")
file(CONFIGURE OUTPUT "${ik_patched_loader}" CONTENT "@ik_loader_source@" @ONLY)
set_property(SOURCE "${ik_loader}" TARGET_DIRECTORY llama PROPERTY HEADER_FILE_ONLY TRUE)
target_sources(llama PRIVATE "${ik_patched_loader}")
