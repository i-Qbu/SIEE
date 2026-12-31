#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <sstream>
#include <stdexcept>
#include <string>

namespace siee_cuda {

inline void throw_cuda_error(cudaError_t err, const char* expr, const char* file, int line) {
    std::ostringstream oss;
    oss << "CUDA error at " << file << ":" << line << " (" << expr << "): "
        << cudaGetErrorName(err) << " - " << cudaGetErrorString(err);
    throw std::runtime_error(oss.str());
}

#define SIEE_CUDA_CHECK(expr)                                                     \
    do {                                                                          \
        cudaError_t _err = (expr);                                                \
        if (_err != cudaSuccess) {                                                \
            ::siee_cuda::throw_cuda_error(_err, #expr, __FILE__, __LINE__);       \
        }                                                                         \
    } while (0)

struct DeviceInfo {
    int gpu_id{};
    int major{};
    int minor{};
    int sm_count{};
    int coop_launch{};
    int can_map_host{};
    int ecc_enabled{};
    size_t total_mem_bytes{};
    char name[256]{};
};

inline DeviceInfo verify_sm61_device(int gpu_id) {
    int count = 0;
    SIEE_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (gpu_id < 0 || gpu_id >= count) {
        std::ostringstream oss;
        oss << "Invalid gpu_id=" << gpu_id << " (device count=" << count << ")";
        throw std::runtime_error(oss.str());
    }
    SIEE_CUDA_CHECK(cudaSetDevice(gpu_id));

    cudaDeviceProp prop{};
    SIEE_CUDA_CHECK(cudaGetDeviceProperties(&prop, gpu_id));
    if (prop.major != 6 || prop.minor != 1) {
        std::ostringstream oss;
        oss << "Expected sm_61 device on gpu_id=" << gpu_id << ", got sm_"
            << prop.major << prop.minor << " (" << prop.name << ")";
        throw std::runtime_error(oss.str());
    }

    int coop = 0;
    SIEE_CUDA_CHECK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, gpu_id));


    int can_map = 0;
    SIEE_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, gpu_id));
    if (can_map == 0) {
        throw std::runtime_error("Device does not support cudaDevAttrCanMapHostMemory");
    }

    DeviceInfo info{};
    info.gpu_id = gpu_id;
    info.major = prop.major;
    info.minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.coop_launch = coop;
    info.can_map_host = can_map;
    info.ecc_enabled = prop.ECCEnabled;
    info.total_mem_bytes = prop.totalGlobalMem;
    std::snprintf(info.name, sizeof(info.name), "%s", prop.name);
    return info;
}

inline int verify_occupancy(const void* kernel_ptr,
                                        int block_threads,
                                        size_t dynamic_smem_bytes,
                                        int required_grid_blocks,
                                        int sm_count) {
    int blocks_per_sm = 0;
    SIEE_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, kernel_ptr, block_threads, dynamic_smem_bytes));
    if (blocks_per_sm < 1) {
        throw std::runtime_error("CUDA kernel occupancy is 0 blocks/SM");
    }
    if (required_grid_blocks > blocks_per_sm * sm_count) {
        std::ostringstream oss;
        oss << "CUDA launch grid (" << required_grid_blocks
            << " blocks) exceeds max active blocks (" << (blocks_per_sm * sm_count) << ")";
        throw std::runtime_error(oss.str());
    }
    return blocks_per_sm;
}

}  // namespace siee_cuda
