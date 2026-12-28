/*
 * CUDA backend for builds without the CUDA toolkit (HOOMINER_DISABLE_CUDA):
 * reports no devices, so the miner uses OpenCL GPUs and the CPU. Builds with
 * CUDA compile cuda-host.cu instead, and this file is empty.
 */
#ifdef HOOMINER_DISABLE_CUDA
#include "cuda-host.h"

CudaResources *initialize_all_cuda_gpus(unsigned int *device_count, int selected_gpus[256], int selected_gpus_num)
{
  (void)selected_gpus;
  (void)selected_gpus_num;
  *device_count = 0;
  return NULL;
}

bool load_cuda_kernel_binary(CudaResources *resource, const char *cubin_filename, const char *kernel_name, int work_multiplier)
{
  (void)resource;
  (void)cubin_filename;
  (void)kernel_name;
  (void)work_multiplier;
  return false;
}

bool cuda_module_has_function(CudaResources *resource, const char *name)
{
  (void)resource;
  (void)name;
  return false;
}

void cleanup_cuda_resources(CudaResources *resource)
{
  (void)resource;
}

void cleanup_all_cuda_gpus(CudaResources *resources, unsigned int device_count)
{
  (void)resources;
  (void)device_count;
}

cudaError_t cudaSetDevice(int device)
{
  (void)device;
  return cudaErrorNoDevice;
}

cudaError_t run_cuda_hoohash_kernel(CudaResources *resource, unsigned char *previous_header, unsigned char *target, double matrix[64][64],
                                    int64_t timestamp, uint64_t start_nonce, CudaResult *result)
{
  (void)resource;
  (void)previous_header;
  (void)target;
  (void)matrix;
  (void)timestamp;
  (void)start_nonce;
  (void)result;
  return cudaErrorNoDevice;
}

cudaError_t run_cuda_pepepow_kernel(CudaResources *resource, const unsigned char header[CUDA_HEADER_BYTES],
                                    unsigned char *target, double matrix[64][64], uint64_t start_nonce,
                                    CudaResult *result)
{
  (void)resource;
  (void)header;
  (void)target;
  (void)matrix;
  (void)start_nonce;
  (void)result;
  return cudaErrorNoDevice;
}
#else
typedef int cuda_stub_unused; /* ISO C forbids an empty translation unit */
#endif
