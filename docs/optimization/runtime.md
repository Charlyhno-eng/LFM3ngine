# Active CPU optimizations

## Worker scheduling and compact projections

The IK backend prioritizes distinct physical cores within the process's
allowed CPU set. With AVX-512 VBMI and four available cores, the repacked model
uses four workers. Flash Attention keeps the three-worker reduction order.
Machines with fewer available cores and builds without this SIMD path use up
to three workers automatically.

The compact layout reads 28 bytes per 128 weights in the tied output
projection, the FFN gate and up projections, and the recurrent block's joint
QKV projection. The IK R8 layout uses 34 bytes. The runtime packing retains
the original ternary values and FP16 scales.

Compact projections share loaded weight codes across prompt rows. The IK
single-token path can dynamically assign 64-row tiles for compact internal
projections. The striped output matrix keeps contiguous ranges per worker.
On Linux x86-64, the four-worker OpenMP graph barrier publishes arrivals
on separate cache lines.

The CPU graph fuses signs into the forward Hadamard rotation when the input
layout supports it. The AVX-512 recurrent fast path updates each 128-element
head directly from the previous state during single-token, single-sequence
decode.

## CPU prompt lookup

The IK backend automatically checks for repeated passages in both GTK and
terminal conversations. This accelerates editing, copying and responses that reuse
long passages from the conversation. When the latest five token IDs match
an earlier passage, Bonsai evaluates the pending token and four candidate
successors in one batch. The normal sampler selects each output token from
the corresponding Bonsai logits. The compact CPU projections reuse each
weight load and sign mask across all five rows in a single pass.
On a mismatch the engine restores the recurrent state, replays the accepted
inputs and continues with the selected token. IK copies the recurrent tensors
into backend-local checkpoint buffers. The serialized CPU checkpoint is
available if allocating those buffers fails. The engine also allocates a
token history and additional verification buffers.

## Output shortlist

GTK and the terminal use the shortlist by default with the IK backend,
AVX-512 VBMI, and the repacked Bonsai 2 2B PQ2_0 model. For single output
rows, the CPU scores the vocabulary using the first half of the projection.
Each worker ranks groups of 64 tokens by their highest partial score and
completes the top eighth of its groups, resuming the original floating-point
accumulation. The CPU stores the prefix in stripes of 32 groups, with the
weights for each 128-column block adjacent within a stripe. The worker
reuses one block's lookup while the stripe's partial logits are in cache.
The final 512 token IDs, which include the end-of-generation tokens, are
always scored in full. Batched prompt-lookup verification uses the full
vocabulary.

The shortlist can change replies because the sampler only sees the completed
scores. On other configurations, the engine scores the full vocabulary.
