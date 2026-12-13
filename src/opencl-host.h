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
/* Linear-term table of the HOOHASH_R4 kernel: 1152 columns (1024, then
 * columns 0..127 again for the fix-up pass) plus one zero column, each
 * 16 nibbles x 4 rows. */
#define HOOHASH_R4_TAB_UINTS (1153 * 16 * 4)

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
  size_t wg_limit; /* Hoohash: largest work-group the kernel's work-group path was built for (0 = no limit) */
  /* Hoohash auto-tuner results, kept across opencl_reinit_device(): */
  char tune_options[256]; /* -D options added to the build (before the host defaults, so they win) */
  cl_uint nl_batch_wg;    /* kernel argument 8; 0 = the kernel's compiled NL_BATCH_WG */
  cl_uint kernel_num_args; /* kernels from older .cl files have no argument 8 */
  int hoohash_fast;       /* built with HOOHASH_FAST=1: approximate step, cl_uint linear-term table */
  int hoohash_r4;         /* built with HOOHASH_R4=1: the four-row table layout (HOOHASH_R4_TAB_UINTS) */
  int quiet_build;        /* suppress per-build messages (auto-tuner) */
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
  /* [k][v] = (matrix[k] * 0.0001) * v, plus one zero row read (never used) by
   * the Hoohash kernel's prefetch after the last step. */
  double cache_matrix_scaled[64 * 64 * 16 + 16];
  /* HOOHASH_FAST kernel: the same terms in units of 2^-22, rounded, mod 2^32;
   * 64 * 64 * 16 + 16 of them, or HOOHASH_R4_TAB_UINTS in the four-row layout
   * (see upload_matrix_if_changed). Either fits the device buffer, which is
   * sized for cache_matrix_scaled. */
  cl_uint cache_matrix_fixed[HOOHASH_R4_TAB_UINTS];
  int cache_matrix_valid;
};

/* Bytes of OpenCLResult the kernels actually write: nonce + hash. */
#define OPENCL_RESULT_WIRE_SIZE (sizeof(cl_ulong) + 32)

OpenCLResources *initalize_all_opencl_gpus(StratumContext *ctx, cl_uint *device_count);
/* Finds -D<name>[=<value>] in OpenCL build options; returns 1 and the value
 * (1 when none is given) if defined, else 0. */
int opencl_build_option_define(const char *opts, const char *name, long *value);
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