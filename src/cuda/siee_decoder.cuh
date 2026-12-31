#pragma once
#include <cstddef>
#include <cstdint>
#include "../core/siee_types.hpp"

#ifdef __cplusplus
extern "C" {
#endif

void* siee_cuda_create(int gpu_id, int use_resident, double lambda_dec);
void siee_cuda_destroy(void* handle);

void siee_cuda_resident_start(void* handle);
void siee_cuda_resident_stop(void* handle);

void siee_cuda_step_predict(void* handle, const field::MultiWire* wire, double* out_p_final);
void siee_cuda_step_observe(void* handle, uint8_t y_obs, double* out_receipts);

size_t siee_cuda_snapshot_bytes(void* handle);
void siee_cuda_save(void* handle, void* dst, size_t bytes);
void siee_cuda_restore(void* handle, const void* src, size_t bytes);
void siee_cuda_reset(void* handle, double lambda_dec);

int siee_cuda_is_resident(void* handle);
int siee_cuda_occupancy_info(void* handle, int* out_sync_blocks_per_sm, int* out_resident_blocks_per_sm);

#ifdef __cplusplus
}
#endif
