#pragma once

#if MINI_X86_K_ROWS
static bool mini_swiglu_matvec_enabled = true;

static bool mini_fuse_swiglu_matvec(const struct ggml_compute_params *params,
                                   const struct ggml_tensor *glu, struct ggml_tensor *dst)
{
    enum { ffn_width = 7680, output_width = 2048, workers = 4 };
    const struct ggml_tensor *gate = glu->src[0];
    const struct ggml_tensor *up = glu->src[1];
    const struct ggml_tensor *weights = dst->src[0];
    if (!mini_swiglu_matvec_enabled || params->nth != workers || weights->extra ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || !up ||
        dst->src[1] != glu || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        glu->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        (weights->type != GGML_TYPE_Q4_K && weights->type != GGML_TYPE_Q6_K) ||
        weights->ne[0] != ffn_width || weights->ne[1] != output_width || !ggml_is_matrix(weights) ||
        glu->ne[0] != ffn_width || dst->ne[0] != output_width ||
        !ggml_is_vector(glu) || !ggml_is_vector(dst) ||
        !ggml_are_same_shape(gate, glu) || !ggml_are_same_shape(up, glu) ||
        !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_is_contiguous(weights) ||
        !ggml_is_contiguous(dst) || ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    enum { blocks = ffn_width / QK_K, worker_blocks = (blocks + workers - 1) / workers };
    const size_t bytes = blocks * sizeof(block_q8_K);
    if (params->wsize < bytes) {
        return false;
    }
    block_q8_K *quantized = params->wdata;
    const int start = (params->ith * blocks / workers) * QK_K;
    const int end = ((params->ith + 1) * blocks / workers) * QK_K;
    float activated[worker_blocks * QK_K];
    ggml_vec_swiglu_f32(end - start, activated, (const float *)gate->data + start,
                       (const float *)up->data + start);
    quantize_row_q8_K(activated, quantized + start / QK_K, end - start);

    // The matvec's existing barrier publishes the Q8_K blocks before reading them.
    struct ggml_tensor input = *glu;
    input.type = GGML_TYPE_Q8_K;
    input.data = quantized;
    input.nb[0] = sizeof(block_q8_K);
    input.nb[1] = input.nb[2] = input.nb[3] = bytes;
    struct ggml_tensor output = *dst;
    output.src[1] = &input;
    ggml_compute_forward_mul_mat(params, &output);
    return true;
}
#endif
