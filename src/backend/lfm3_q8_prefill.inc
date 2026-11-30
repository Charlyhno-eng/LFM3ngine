// llama.cpp's tiled attention owns the workspace and SIMD GEMM.
static constexpr int mini_q8_prefill_heads = 4;
static constexpr int mini_q8_prefill_dim = 128;

static bool mini_q8_can_group_prefill(const ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    return MINI_Q8_ATTENTION_KERNEL && q->type == GGML_TYPE_F32 &&
        k->type == GGML_TYPE_Q8_0 && v->type == GGML_TYPE_Q8_0 &&
        k->ne[0] == mini_q8_prefill_dim && v->ne[0] == mini_q8_prefill_dim &&
        k->ne[1] == v->ne[1] &&
        k->ne[2] == v->ne[2] && q->ne[2] == mini_q8_prefill_heads * k->ne[2] &&
        q->ne[3] == 1 && q->ne[1] >= (int64_t) ggml_fa_tile_config::Q &&
        !dst->src[4] && ggml_get_op_params_f32(dst, 1) == 0.0f &&
        ggml_get_op_params_f32(dst, 2) == 0.0f &&
        (!mask || (mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 &&
                   mask->nb[0] == sizeof(ggml_fp16_t)));
}

static void mini_q8_group_prefill(const ggml_compute_params * params, ggml_tensor * dst,
                                 int64_t start, int64_t end) {
    constexpr int heads = mini_q8_prefill_heads;
    constexpr int dim = mini_q8_prefill_dim;
    constexpr int q_size = ggml_fa_tile_config::Q;
    constexpr int kv_size = ggml_fa_tile_config::KV;

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const float scale = ggml_get_op_params_f32(dst, 0);
    const auto expand = ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float;

    // The ordinary tiled kernel already reserves these buffers per worker.
    // Reuse the shared tiles and keep one query and softmax state per head.
    constexpr size_t stride = 2*q_size*dim + 2*q_size*kv_size +
        2*kv_size*dim + CACHE_LINE_SIZE_F32;
    float * scores = (float *) params->wdata + params->ith * stride + q_size * dim;
    float * mask32 = scores + q_size * kv_size;
    float * values = mask32 + q_size * kv_size + q_size * dim;
    float * keys = values + kv_size * dim;
    alignas(64) float queries[heads][q_size * dim];
    alignas(64) float output[heads][q_size * dim];
    float row[dim];

    for (int64_t tile = start; tile < end; ++tile) {
        // Interleave KV heads when scheduling tiles with similar causal lengths.
        const int64_t group = tile % k->ne[2];
        const int64_t first = (tile / k->ne[2]) * q_size;
        const int rows = (int) std::min((int64_t) q_size, q->ne[1] - first);
        float maxima[heads][q_size];
        float sums[heads][q_size] = {};
        memset(output, 0, sizeof(output));

        for (int h = 0; h < heads; ++h) {
            const int64_t head = group * heads + h;
            std::fill_n(maxima[h], q_size, -INFINITY);
            for (int r = 0; r < rows; ++r) {
                const char * src = (const char *) q->data + head*q->nb[2] + (first + r)*q->nb[1];
                memcpy(queries[h] + r*dim, src, sizeof(row));
            }
            memset(queries[h] + rows*dim, 0, (q_size - rows) * sizeof(row));
        }

        memset(keys, 0, dim * kv_size * sizeof(float));
        memset(values, 0, dim * kv_size * sizeof(float));
        const char * key_head = (const char *) k->data + group*k->nb[2];
        const char * value_head = (const char *) v->data + group*v->nb[2];

        for (int64_t ic = 0; ic < k->ne[1]; ic += kv_size) {
            const int cols = (int) std::min((int64_t) kv_size, k->ne[1] - ic);
            if (mask) {
                bool masked = true;
                for (int r = 0; r < rows; ++r) {
                    const auto * src = (const ggml_fp16_t *) ((const char *) mask->data + (first + r)*mask->nb[1]);
                    float * dst_mask = mask32 + r*kv_size;
                    for (int c = 0; c < cols; ++c) {
                        dst_mask[c] = GGML_CPU_FP16_TO_FP32(src[ic + c]);
                        masked &= dst_mask[c] == -INFINITY;
                    }
                    std::fill(dst_mask + cols, dst_mask + kv_size, -INFINITY);
                }
                if (masked) {
                    continue;
                }
            }

            for (int c = 0; c < cols; ++c) {
                expand(key_head + (ic + c)*k->nb[1], row, dim);
                for (int d = 0; d < dim; ++d) {
                    keys[d*kv_size + c] = row[d];
                }
                expand(value_head + (ic + c)*v->nb[1], values + c*dim, dim);
            }

            for (int h = 0; h < heads; ++h) {
                memset(scores, 0, q_size * kv_size * sizeof(float));
                simd_gemm(scores, queries[h], keys, q_size, dim, kv_size);
                ggml_vec_scale_f32(q_size * kv_size, scores, scale);
                if (cols < kv_size) {
                    for (int r = 0; r < q_size; ++r) {
                        float * scores_row = scores + r*kv_size;
                        std::fill(scores_row + cols, scores_row + kv_size, -INFINITY);
                    }
                }
                if (mask) {
                    ggml_vec_add_f32(rows * kv_size, scores, scores, mask32);
                }
                for (int r = 0; r < q_size; ++r) {
                    float * scores_row = scores + r*kv_size;
                    float tile_max;
                    ggml_vec_max_f32(kv_size, &tile_max, scores_row);
                    if (tile_max == -INFINITY) {
                        memset(scores_row, 0, kv_size * sizeof(float));
                        continue;
                    }
                    const float old_max = maxima[h][r];
                    const float new_max = fmaxf(old_max, tile_max);
                    if (new_max > old_max) {
                        const float factor = expf(old_max - new_max);
                        ggml_vec_scale_f32(dim, output[h] + r*dim, factor);
                        sums[h][r] *= factor;
                    }
                    maxima[h][r] = new_max;
                    sums[h][r] += ggml_vec_soft_max_f32(kv_size, scores_row, scores_row, new_max);
                }
                simd_gemm(output[h], scores, values, q_size, kv_size, dim);
            }
        }

        for (int h = 0; h < heads; ++h) {
            const int64_t head = group * heads + h;
            for (int r = 0; r < rows; ++r) {
                const float sum = sums[h][r];
                ggml_vec_scale_f32(dim, output[h] + r*dim, sum == 0.0f ? 0.0f : 1.0f / sum);
                char * result = (char *) dst->data + (head + (first + r)*dst->ne[1])*dst->nb[1];
                memcpy(result, output[h] + r*dim, sizeof(row));
            }
        }
    }
}
