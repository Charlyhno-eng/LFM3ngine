#include "llama-context.h"

extern "C" {
GGML_API void mini_discard_cpu_sched_buffers(ggml_backend_sched_t sched);
LLAMA_API void mini_discard_compute_scratch(llama_context *context);

void mini_discard_compute_scratch(llama_context *context)
{
    // Called after synchronization. The arena holds temporary graph tensors.
    // The context's logits and attention and convolution state live separately.
    mini_discard_cpu_sched_buffers(context->get_sched());
}
}
