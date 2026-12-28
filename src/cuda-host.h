#ifndef CUDA_H
#define CUDA_H

#ifdef __cplusplus
extern "C"
{
#endif

#ifndef _WIN32
#include <dlfcn.h> // For dynamic loading on Linux
#include <fcntl.h>
#include <unistd.h>
#else
#include <windows.h>
#endif
#ifndef HOOMINER_DISABLE_CUDA
#include <cuda_runtime.h>
#include <cuda.h>
#endif
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>

// Constants
#define DOMAIN_HASH_SIZE 32
#define RANDOM_TYPE_XOSHIRO 1
#define RANDOM_TYPE_LEAN 0
#define PRINTF_BUFFER_SIZE (1024 * 1024) // 1MB printf buffer
#define CUDA_HEADER_BYTES 80              // device header buffer: PEPEPOW block header

#ifdef HOOMINER_DISABLE_CUDA
  // Built without the CUDA toolkit: just enough of its types for the shared
  // host code to compile. cuda-stub.c reports no devices.
  typedef enum
  {
    cudaSuccess = 0,
    cudaErrorNoDevice = 100
  } cudaError_t;
  typedef void *cudaStream_t;
  typedef void *CUmodule;
  typedef void *CUfunction;
  struct cudaDeviceProp
  {
    int major;
    int minor;
    int maxGridSize[3];
  };
  cudaError_t cudaSetDevice(int device);
#endif

  // Forward declarations
  typedef struct CudaResult CudaResult;
  typedef struct CudaResources CudaResources;
  typedef struct cudaDeviceProp cudaDeviceProp;

  // Struct holding results from CUDA kernel
  struct CudaResult
  {
    uint64_t nonce;
    unsigned char hash[32];
  };

  // Struct holding CUDA resources and device state
  struct CudaResources
  {
    cudaDeviceProp device_prop;
    cudaStream_t stream;
    CUmodule module;
    CUfunction kernel;
    unsigned char *previous_header; // CUDA_HEADER_BYTES: Hoohash's 32-byte header or PEPEPOW's 80-byte one
    int64_t *timestamp;
    double *matrix;
    unsigned char *target;
    char *printf_buffer;       // Device printf buffer
    size_t optimal_block_size; // Optimal threads per block
    size_t optimal_grid_size;  // Optimal blocks in grid
    int device_id;             // Store device ID for cudaSetDevice
    char device_name[256];
    unsigned int pci_bus_id;
    int usegpu;
    CudaResult *result;
    uint64_t *nonces_processed;
    int hoohash_fast; // Hoohash_hash of a fast cubin: approximate, hits re-checked on the CPU

    // Host-side copies of what is on the device; inputs are only re-uploaded
    // when they change (new job or new difficulty).
    unsigned char cache_header[DOMAIN_HASH_SIZE];
    int cache_header_valid;
    unsigned char cache_header80[CUDA_HEADER_BYTES]; // PEPEPOW header (same device buffer)
    int cache_header80_valid;
    int64_t cache_timestamp;
    int cache_timestamp_valid;
    unsigned char cache_target[DOMAIN_HASH_SIZE];
    int cache_target_valid;
    double cache_matrix[64 * 64];
    int cache_matrix_valid;
  };

  // Function declarations
  CudaResources *initialize_all_cuda_gpus(unsigned int *device_count, int selected_gpus[256], int selected_gpus_num);
  bool load_cuda_kernel_binary(CudaResources *resource, const char *cubin_filename, const char *kernel_name, int work_multiplier);
  // Whether the loaded module has a kernel of this name.
  bool cuda_module_has_function(CudaResources *resource, const char *name);
  void cleanup_cuda_resources(CudaResources *resource);
  void cleanup_all_cuda_gpus(CudaResources *resources, unsigned int device_count);
  cudaError_t run_cuda_hoohash_kernel(CudaResources *resource, unsigned char *previous_header, unsigned char *target, double matrix[64][64],
                                      int64_t timestamp, uint64_t start_nonce, CudaResult *result);
  // PEPEPOW: header is the 80-byte block header (its nonce field is ignored),
  // start_nonce the first 32-bit nonce; result->hash as the OpenCL kernel reports it.
  cudaError_t run_cuda_pepepow_kernel(CudaResources *resource, const unsigned char header[CUDA_HEADER_BYTES],
                                      unsigned char *target, double matrix[64][64], uint64_t start_nonce,
                                      CudaResult *result);
  cudaError_t retrieve_kernel_printf(CudaResources *resource);

#ifdef __cplusplus
}
#endif

#endif // CUDA_H