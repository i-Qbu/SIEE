#include "cuda/siee_decoder.cuh"

#include <stdexcept>

// Link-only stubs for CPU-only builds so that src/arena/siee_agent.hpp can be
// compiled unmodified without requiring the CUDA toolkit or an NVIDIA GPU.
extern "C" {

static void fail_cpu_only() {
    throw std::runtime_error("CUDA decoder not linked; rebuild with `make cuda`");
}

void* siee_cuda_create(int, int, double) {
    fail_cpu_only();
    return nullptr;
}

void siee_cuda_destroy(void*) {}
void siee_cuda_resident_start(void*) { fail_cpu_only(); }
void siee_cuda_resident_stop(void*) { fail_cpu_only(); }
void siee_cuda_step_predict(void*, const field::MultiWire*, double*) { fail_cpu_only(); }
void siee_cuda_step_observe(void*, uint8_t, double*) { fail_cpu_only(); }

size_t siee_cuda_snapshot_bytes(void*) {
    fail_cpu_only();
    return 0;
}

void siee_cuda_save(void*, void*, size_t) { fail_cpu_only(); }
void siee_cuda_restore(void*, const void*, size_t) { fail_cpu_only(); }
void siee_cuda_reset(void*, double) { fail_cpu_only(); }
int siee_cuda_is_resident(void*) { return 0; }
int siee_cuda_occupancy_info(void*, int*, int*) { return 0; }

}  // extern "C"
