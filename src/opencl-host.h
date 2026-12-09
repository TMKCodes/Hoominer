#ifndef OPENCL_HOST_H
#define OPENCL_HOST_H
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>
#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#include <pciaccess.h>
#endif
#include "stratum.h"

#define DOMAIN_HASH_SIZE 32
#define RANDOM_TYPE_XOSHIRO 1
#define RANDOM_TYPE_LEAN 0
#define MAX_GLOBAL_SIZE 524288

typedef struct OpenCLResult OpenCLResult;
typedef struct OpenCLResources OpenCLResources;
typedef struct StratumContext StratumContext;

struct OpenCLResult
{
  cl_ulong nonce;
  cl_uchar hash[32];
  cl_uchar first_pass[32];
  cl_uchar vector[64];
  cl_double product[64];
};

// Structure for OpenCL resources
struct OpenCLResources
{
  cl_platform_id platform;
  cl_device_id device;
  cl_context context;
  cl_command_queue queue;
  cl_program program;
  cl_kernel kernel;
  cl_command_queue queue2;
  cl_mem previous_header_buf;
  cl_mem timestamp_buf;
  cl_mem matrix_buf;
  cl_mem matrix_scaled_buf; /* (matrix * 0.0001) * v for v = 0..15, read on the kernel hot path */
  cl_mem target_buf;
  cl_mem random_state_buf;
  cl_mem result_buf;
  cl_mem nonces_buf;
  size_t max_work_group_size;
  size_t preferred_multiple;
  size_t max_global_work_size;
  cl_ulong4 random_state;
  char device_name[256];
  cl_uint pci_bus_id;
  cl_mem pepepow_header_buf;  /* 80-byte header template buffer for PEPEPOW */
  int debug_telemetry;        /* Emit memory/refcount telemetry (only with --debug) */

  /* Host-side copies of what is currently on the device. Inputs are only
   * re-uploaded when they change (new job or new difficulty), instead of on
   * every kernel launch. Invalidated by cleanup_opencl_resources(). */
  cl_uchar cache_prev_header[32];
  int cache_prev_header_valid;
  cl_uchar cache_pepepow_header[80];
  int cache_pepepow_header_valid;
  cl_long cache_timestamp;
  int cache_timestamp_valid;
  cl_uchar cache_target[32];
  int cache_target_valid;
  double cache_matrix[64 * 64];
  double cache_matrix_scaled[64 * 64 * 16]; /* [k][v] = (matrix[k] * 0.0001) * v */
  int cache_matrix_valid;
};

/* Bytes of OpenCLResult the kernels actually write: nonce + hash. */
#define OPENCL_RESULT_WIRE_SIZE (sizeof(cl_ulong) + 32)

OpenCLResources *initalize_all_opencl_gpus(StratumContext *ctx, cl_uint *device_count);
cl_int compile_opencl_kernel_from_xxd_header(StratumContext *ctx, OpenCLResources *resource, const unsigned char *kernel, unsigned int kernel_length, const char *kernel_name, const char **required_extensions, size_t num_required_extensions);
cl_int load_opencl_kernel_binary(StratumContext *ctx, OpenCLResources *resource, const char *binary_filename, const char *kernel_name);
cl_int opencl_reinit_device(StratumContext *ctx, OpenCLResources *resource, const unsigned char *kernel, unsigned int kernel_length, const char *kernel_name, const char **required_extensions, size_t num_required_extensions);
void cleanup_opencl_resources(OpenCLResources *resource);
void cleanup_all_opencl_gpus(OpenCLResources *resources, cl_uint device_count);

// Move to hoohash-miner?
cl_int run_opencl_hoohash_kernel(OpenCLResources *resource, cl_ulong global_work_size, cl_ulong local_work_size,
                                 unsigned char *previous_header, unsigned char *target, double matrix[64][64],
                                 cl_long timestamp, cl_ulong start_nonce, OpenCLResult *result);

cl_int run_opencl_pepepow_kernel(OpenCLResources *resource, cl_ulong global_work_size, cl_ulong local_work_size,
                                 unsigned char *header_template, unsigned char *target, double matrix[64][64],
                                 cl_ulong start_nonce, OpenCLResult *result);
#endif