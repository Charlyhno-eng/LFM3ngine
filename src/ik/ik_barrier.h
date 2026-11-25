#pragma once

#if defined(GGML_USE_OPENMP) && defined(__linux__) && defined(__x86_64__)
#define MINI_IK_DECODE_BARRIER

#include <immintrin.h>
#include <sched.h>
#include <stdatomic.h>

// Small, pinned decode teams meet at every graph node. Give each worker
// its own cache line so publishing an arrival requires only one writer.
typedef struct {
    _Alignas(64) atomic_uint epoch;
} MiniWorkerArrival;

static inline void mini_decode_barrier(MiniWorkerArrival arrival[4], int worker)
{
    const unsigned previous = atomic_load_explicit(&arrival[worker].epoch, memory_order_relaxed);
    atomic_store_explicit(&arrival[worker].epoch, previous + 1, memory_order_release);
    for (int i = 1; i < 4; ++i) {
        const int peer = (worker + i) % 4;
        // On entry all peers have reached the previous epoch. A fast peer
        // may publish the next arrival before we finish observing this one.
        unsigned spins = 0;
        while (atomic_load_explicit(&arrival[peer].epoch, memory_order_acquire) == previous) {
            _mm_pause();
            if (++spins == 4096) {
                sched_yield();
                spins = 0;
            }
        }
    }
}
#endif
