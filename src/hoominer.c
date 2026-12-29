#define CL_TARGET_OPENCL_VERSION 200
#include <stdio.h>
#include <signal.h>
#include <pthread.h>
#include <stdbool.h>
#ifndef _WIN32
#include <libgen.h>
#endif
#include <time.h> // Added for time tracking
#include <inttypes.h>
#include <blake3.h>
#include "config.h"
#include "opencl-host.h"
#include "cuda-host.h"
#include "stratum.h"
#include "reporting.h"
#include "miner-hoohash.h"
#include "miner-pepepow.h"
#include "hoohash_cl.h"
#include "api.h"
#include "platform_compat.h"

static void apply_opencl_cache_env(const struct HoominerConfig *config)
{
  if (!config || !config->disable_opencl_cache)
    return;

#ifdef _WIN32
  _putenv_s("CL_CACHE_DISABLE", "1");
  _putenv_s("POCL_CACHE_DISABLE", "1");
  _putenv_s("POCL_CACHE", "0");
  _putenv_s("AMD_OCL_CACHE_DISABLE", "1");
#else
  setenv("CL_CACHE_DISABLE", "1", 1);
  setenv("CL_CACHE_DIR", "/tmp/hoominer_cl_cache", 1);
  setenv("POCL_CACHE_DISABLE", "1", 1);
  setenv("POCL_CACHE", "0", 1);
  setenv("POCL_CACHE_DIR", "/tmp/hoominer_pocl_cache", 1);
  setenv("AMD_OCL_CACHE_DISABLE", "1", 1);
  setenv("OCL_CACHE_DISABLE", "1", 1);
#endif
  printf("OpenCL cache disabled (best-effort via environment variables)\n");
}

#ifdef _WIN32
#include <windows.h>
int get_cpu_threads()
{
  SYSTEM_INFO sysInfo;
  GetSystemInfo(&sysInfo);
  return sysInfo.dwNumberOfProcessors;
}
#elif __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#include <csignal>
int get_cpu_threads()
{
  int ncpu;
  size_t len = sizeof(ncpu);
  sysctlbyname("hw.logicalcpu", &ncpu, &len, NULL, 0);
  return ncpu;
}
#else
int get_cpu_threads()
{
  long n = sysconf(_SC_NPROCESSORS_ONLN);
  return (n > 0) ? (int)n : 4;
}
#endif

#define HASH_SIZE 32

/*
 * Developer fee: DEVFEE_PERCENT of mining time goes to the developer address
 * of the mined coin (DEVFEE_ADDRESS_HOOHASH or DEVFEE_ADDRESS_PEPEPOW).
 * The miner keeps a balance of time mined for the user and for the developer.
 * Once the developer is owed DEVFEE_SESSION_SECONDS, it reconnects to the
 * user's current pool as the developer address, mines off the balance, and
 * switches back. Sessions are long enough for pool vardiff to settle and short
 * enough not to be noticed: 2 minutes after every 198 minutes at 1%.
 */
#define DEVFEE_PERCENT 1.0
#define DEVFEE_ADDRESS_HOOHASH "hoosat:qzemxtcz54tvjcd5pwvh8d494997k762md4t8q9aw3kxjy4qjtmtsqtdlw3gh"
#define DEVFEE_ADDRESS_PEPEPOW "PQiPkLJF4qe3DEPK71HCvt1D6gQNi24GFf"
#define DEVFEE_SESSION_SECONDS 120.0
#define DEVFEE_RETRY_SECONDS 600.0 // after a developer session fails

static double devfee_owed_seconds(double user_seconds, double dev_seconds)
{
  return user_seconds * DEVFEE_PERCENT / (100.0 - DEVFEE_PERCENT) - dev_seconds;
}

char *exe_path = NULL;
StratumContext *ctx = NULL;

static void cleanup_stratum_connection(StratumContext *ctx)
{
  if (!ctx)
    return;

  // Ask threads to exit their loops.
  ctx->running = false;
  ctx->pool_connected = 0;

  // Join (do not cancel) so threads can run their own cleanup sections.
  if (ctx->recv_thread_created)
  {
    pthread_join(ctx->recv_thread, NULL);
    ctx->recv_thread_created = 0;
  }

  if (ctx->hd && ctx->hd->display_thread_created)
  {
    pthread_join(ctx->hd->display_thread, NULL);
    ctx->hd->display_thread_created = 0;
  }

  // Mining threads also use ctx->running; join them here to avoid leaking
  // joinable thread resources across reconnect cycles.
  if (ctx->ms)
  {
    if (ctx->ms->mining_cpu_threads)
    {
      for (int i = 0; i < ctx->ms->num_cpu_threads; i++)
      {
        pthread_join(ctx->ms->mining_cpu_threads[i], NULL);
      }
      free(ctx->ms->mining_cpu_threads);
      ctx->ms->mining_cpu_threads = NULL;
      // Keep num_cpu_threads: it is the configured thread count, and
      // start_mining_threads() uses it on the next connection. (GPU thread
      // counts are rebuilt from the device counts there.)
    }
    if (ctx->ms->mining_opencl_threads)
    {
      for (int i = 0; i < ctx->ms->num_opencl_threads; i++)
      {
        pthread_join(ctx->ms->mining_opencl_threads[i], NULL);
      }
      free(ctx->ms->mining_opencl_threads);
      ctx->ms->mining_opencl_threads = NULL;
      ctx->ms->num_opencl_threads = 0;
    }
    if (ctx->ms->mining_cuda_threads)
    {
      for (int i = 0; i < ctx->ms->num_cuda_threads; i++)
      {
        pthread_join(ctx->ms->mining_cuda_threads[i], NULL);
      }
      free(ctx->ms->mining_cuda_threads);
      ctx->ms->mining_cuda_threads = NULL;
      ctx->ms->num_cuda_threads = 0;
    }

    // Clear job queue to prevent memory leaks on reconnection
    pthread_mutex_lock(&ctx->ms->job_queue.queue_mutex);
    for (int i = 0; i < JOB_QUEUE_SIZE; i++)
    {
      if (ctx->ms->job_queue.jobs[i].job_id)
      {
        free(ctx->ms->job_queue.jobs[i].job_id);
        ctx->ms->job_queue.jobs[i].job_id = NULL;
      }
      ctx->ms->job_queue.jobs[i].running = 0;
      ctx->ms->job_queue.jobs[i].completed = 0;
    }
    ctx->ms->job_queue.head = 0;
    ctx->ms->job_queue.tail = 0;
    ctx->ms->new_job_available = 0;
    ctx->ms->claimed_count = 0; // the next pool may use the same job IDs
    pthread_mutex_unlock(&ctx->ms->job_queue.queue_mutex);

    // Clear extranonce on reconnection to avoid stale data
    if (ctx->ms->extranonce)
    {
      free(ctx->ms->extranonce);
      ctx->ms->extranonce = NULL;
    }
    ctx->ms->extranonce2_size = 0;
    memset(ctx->ms->current_en2, 0, sizeof(ctx->ms->current_en2));
  }

  // As a safety net, close SSL/socket here too (thread normally does SSL cleanup).
  if (ctx->ssl)
  {
    SSL_shutdown(ctx->ssl);
    SSL_free(ctx->ssl);
    ctx->ssl = NULL;
  }
  if (ctx->ssl_ctx)
  {
    SSL_CTX_free(ctx->ssl_ctx);
    ctx->ssl_ctx = NULL;
  }
  if (ctx->sockfd >= 0)
  {
    socket_close_portable(ctx->sockfd);
    ctx->sockfd = -1;
  }
}
static void self_test_hash_endianness(void)
{
#ifdef _WIN32
  printf("[self-test] Verifying header endianness on Windows...\n");
  uint64_t ids[4] = {0x0102030405060708ULL, 0x1112131415161718ULL, 0x2122232425262728ULL, 0x3132333435363738ULL};
  uint8_t header_le[32] = {0};
  uint8_t header_memcpy[32] = {0};
  // Variant A: current little-endian staging
  smallJobHeader(ids, header_le);
  // Variant B: memcpy without swapping
  memcpy(header_memcpy + 0, &ids[0], 8);
  memcpy(header_memcpy + 8, &ids[1], 8);
  memcpy(header_memcpy + 16, &ids[2], 8);
  memcpy(header_memcpy + 24, &ids[3], 8);

  State s1 = {0};
  memcpy(s1.PrevHeader, header_le, 32);
  s1.Timestamp = 0;
  s1.Nonce = 0;
  generateHoohashMatrix(s1.PrevHeader, s1.mat);
  uint8_t out1[32] = {0};
  CalculateProofOfWorkValue(&s1, out1);

  State s2 = {0};
  memcpy(s2.PrevHeader, header_memcpy, 32);
  s2.Timestamp = 0;
  s2.Nonce = 0;
  generateHoohashMatrix(s2.PrevHeader, s2.mat);
  uint8_t out2[32] = {0};
  CalculateProofOfWorkValue(&s2, out2);

  printf("[self-test] Variant A (LE swap) header: ");
  print_hex("", header_le, 32);
  printf("[self-test] Variant A hash: ");
  print_hex("", out1, 32);
  printf("[self-test] Variant B (memcpy) header: ");
  print_hex("", header_memcpy, 32);
  printf("[self-test] Variant B hash: ");
  print_hex("", out2, 32);
  if (memcmp(out1, out2, 32) != 0)
  {
    printf("[self-test] Hashes differ. If pool accepts only one variant, we will align header staging accordingly.\n");
  }
#endif
}

static void self_test_from_main_vectors(void)
{
  // Two vectors adapted from algorithms/hoohash/main_test.c
  {
    printf("[self-test] --------------------------------------------------------------\n");
    State state = (State){0};
    uint8_t result[DOMAIN_HASH_SIZE] = {0};
    uint8_t PrevHeader[DOMAIN_HASH_SIZE] = {
        0xa4, 0x9d, 0xbc, 0x7d, 0x44, 0xae, 0x83, 0x25,
        0x38, 0x23, 0x59, 0x2f, 0xd3, 0x88, 0xf2, 0x19,
        0xf3, 0xcb, 0x83, 0x63, 0x9d, 0x54, 0xc9, 0xe4,
        0xc3, 0x15, 0x4d, 0xb3, 0x6f, 0x2b, 0x51, 0x57};
    memcpy(state.PrevHeader, PrevHeader, DOMAIN_HASH_SIZE);
    state.Timestamp = 1725374568455ULL;
    state.Nonce = 7598630810654817703ULL;
    generateHoohashMatrix(state.PrevHeader, state.mat);
    CalculateProofOfWorkValue(&state, result);
    printf("[self-test] Vector1 PrevHeader: ");
    print_hex("", PrevHeader, DOMAIN_HASH_SIZE);
    printf("[self-test] Vector1 Timestamp: %" PRId64 ", Nonce: %" PRIu64 "\n", state.Timestamp, state.Nonce);
    printf("[self-test] Vector1 Output: ");
    print_hex("", result, DOMAIN_HASH_SIZE);
  }
  {
    printf("[self-test] --------------------------------------------------------------\n");
    State state = (State){0};
    uint8_t result[DOMAIN_HASH_SIZE] = {0};
    uint8_t PrevHeader[DOMAIN_HASH_SIZE] = {
        0xb7, 0xc8, 0xf4, 0x3d, 0x8a, 0x99, 0xae, 0xcd,
        0xd3, 0x79, 0x12, 0xc9, 0xad, 0x4f, 0x2e, 0x51,
        0xc8, 0x00, 0x9f, 0x7c, 0xe1, 0xcd, 0xf6, 0xe3,
        0xbe, 0x27, 0x67, 0x97, 0x2c, 0xc6, 0x8a, 0x1c};
    memcpy(state.PrevHeader, PrevHeader, DOMAIN_HASH_SIZE);
    state.Timestamp = 1725374568234ULL;
    state.Nonce = 14449448288038978941ULL;
    generateHoohashMatrix(state.PrevHeader, state.mat);
    CalculateProofOfWorkValue(&state, result);
    printf("[self-test] Vector2 PrevHeader: ");
    print_hex("", PrevHeader, DOMAIN_HASH_SIZE);
    printf("[self-test] Vector2 Timestamp: %" PRId64 ", Nonce: %" PRIu64 "\n", state.Timestamp, state.Nonce);
    printf("[self-test] Vector2 Output: ");
    print_hex("", result, DOMAIN_HASH_SIZE);
  }
}

/*
 * PEPEPOW self-test: exercise hoohashv110_compute() (the PEPEPOW hash
 * function) against a synthetic 80-byte header.  The test exercises the
 * complete code path (BLAKE3 first-pass, matrix generation from masked
 * header, matrix multiplication) and prints the output so that it can be
 * compared against a reference implementation.
 */
static void self_test_pepepow(void)
{
  printf("[pepepow-self-test] --------------------------------------------------\n");
  printf("[pepepow-self-test] Testing PEPEPOW (hoohashv110) hash function\n");

  /* Construct a deterministic 80-byte test header where each byte equals
   * its index.  Bytes [76..79] (nonce field) are explicitly zeroed so the
   * matrix seed is computed for nonce=0 as the mining loop would do. */
  uint8_t test_header[PEPEPOW_HEADER_SIZE] = {0};
  for (int i = 0; i < PEPEPOW_NONCE_OFFSET; i++)
    test_header[i] = (uint8_t)(i & 0xFF);
  /* test_header[76..79] remain 0 (nonce-zeroed template). */

  /* Build the nonce-masked header and derive the matrix seed. */
  uint8_t masked[PEPEPOW_HEADER_SIZE];
  memcpy(masked, test_header, PEPEPOW_HEADER_SIZE);
  /* nonce bytes [76..79] are already 0 */

  blake3_hasher hasher;
  uint8_t matrix_seed[DOMAIN_HASH_SIZE];
  blake3_hasher_init(&hasher);
  blake3_hasher_update(&hasher, masked, PEPEPOW_HEADER_SIZE);
  blake3_hasher_finalize(&hasher, matrix_seed, DOMAIN_HASH_SIZE);

  double mat[64][64];
  generateHoohashMatrix(matrix_seed, mat);

  /* Test with nonce = 1: write as big-endian at offset 76 */
  uint8_t hdr_n1[PEPEPOW_HEADER_SIZE];
  memcpy(hdr_n1, test_header, PEPEPOW_HEADER_SIZE);
  /* BE nonce=1: bytes [0x00, 0x00, 0x00, 0x01] */
  hdr_n1[76] = 0x00;
  hdr_n1[77] = 0x00;
  hdr_n1[78] = 0x00;
  hdr_n1[79] = 0x01;

  /* Compute first-pass hash and final PoW hash using hoohashv110 logic. */
  uint8_t first_pass[DOMAIN_HASH_SIZE];
  blake3_hasher_init(&hasher);
  blake3_hasher_update(&hasher, hdr_n1, PEPEPOW_HEADER_SIZE);
  blake3_hasher_finalize(&hasher, first_pass, DOMAIN_HASH_SIZE);

  uint8_t output[DOMAIN_HASH_SIZE];
  HoohashMatrixMultiplication(mat, first_pass, output, 1ULL);

  printf("[pepepow-self-test] Header (first 16 bytes): ");
  print_hex("", test_header, 16);
  printf("[pepepow-self-test] MatrixSeed: ");
  print_hex("", matrix_seed, DOMAIN_HASH_SIZE);
  printf("[pepepow-self-test] FirstPass (nonce=1): ");
  print_hex("", first_pass, DOMAIN_HASH_SIZE);
  printf("[pepepow-self-test] Output (nonce=1): ");
  print_hex("", output, DOMAIN_HASH_SIZE);
  printf("[pepepow-self-test] --------------------------------------------------\n");
}

void cleanup(int sig)
{
  printf("Cleanup initiated due to signal %d\n", sig);

  if (ctx == NULL)
  {
    free(exe_path);
    fflush(stdout);
    exit(sig == SIGINT || sig == SIGTERM ? EXIT_FAILURE : EXIT_SUCCESS);
  }

  // Stop and join connection/display threads
  cleanup_stratum_connection(ctx);

  if (ctx->ms)
  {
    // Clear job queue
    // printf("Cleaning jobs\n");
    pthread_mutex_destroy(&ctx->ms->job_queue.queue_mutex);
    pthread_cond_destroy(&ctx->ms->job_queue.queue_cond);
    for (int i = 0; i < JOB_QUEUE_SIZE; i++)
    {
      if (ctx->ms->job_queue.jobs[i].job_id)
      {
        free(ctx->ms->job_queue.jobs[i].job_id);
        ctx->ms->job_queue.jobs[i].job_id = NULL;
      }
      ctx->ms->job_queue.jobs[i].running = 0;
      ctx->ms->job_queue.jobs[i].completed = 0;
    }
    ctx->ms->job_queue.head = 0;
    ctx->ms->job_queue.tail = 0;

    for (int i = 0; i < JOB_QUEUE_SIZE; i++)
    {
      if (ctx->ms->job_queue.jobs[i].job_id)
      {
        free(ctx->ms->job_queue.jobs[i].job_id);
        ctx->ms->job_queue.jobs[i].job_id = NULL;
      }
    }

    // Clean up other mining state resources
    if (ctx->ms->global_target)
    {
      free(ctx->ms->global_target);
      ctx->ms->global_target = NULL;
    }
    ctx->ms->share_difficulty = 0.0;
    if (ctx->ms->extranonce)
    {
      free(ctx->ms->extranonce);
      ctx->ms->extranonce = NULL;
    }
    pthread_mutex_destroy(&ctx->ms->job_mutex);
    pthread_mutex_destroy(&ctx->ms->target_mutex);
    free(ctx->ms);
    ctx->ms = NULL;
  }

  // Clean up OpenCL resources
  if (ctx->opencl_resources)
  {
    for (cl_uint i = 0; i < ctx->opencl_device_count; i++)
      cleanup_opencl_resources(&ctx->opencl_resources[i]);
    free(ctx->opencl_resources);
    ctx->opencl_resources = NULL;
    ctx->opencl_device_count = 0;
  }

  // Clean up CUDA resources
  cleanup_all_cuda_gpus(ctx->cuda_resources, ctx->cuda_device_count);

  // Clean up hashrate display
  if (ctx->hd)
  {
    free_hashrate_display(ctx->hd);
    ctx->hd = NULL;
  }

  // Close socket
  if (ctx->sockfd >= 0)
  {
    close(ctx->sockfd);
    ctx->sockfd = -1;
  }

  // Free config and its members
  if (ctx->config)
  {
    // Free stratum pool IPs
    for (int i = 0; i < ctx->config->stratum_urls_num; i++)
    {
      if (ctx->config->stratum_urls[i].pool_ip)
      {
        free(ctx->config->stratum_urls[i].pool_ip);
        ctx->config->stratum_urls[i].pool_ip = NULL;
      }
    }
    free(ctx->config->full_username);
    ctx->config->full_username = NULL;
    // Free build options if allocated
    if (ctx->config->build_options)
    {
      free(ctx->config->build_options);
      ctx->config->build_options = NULL;
    }
    free(ctx->config);
    ctx->config = NULL;
  }

  // Free context
  free(ctx);
  ctx = NULL;

  // Free global resources
  free(exe_path);
  exe_path = NULL;

  fflush(stdout);
  exit(sig == SIGINT || sig == SIGTERM ? EXIT_FAILURE : EXIT_SUCCESS);
}

/*
 * Load the best available CUDA kernel image for a device:
 *   1. cubins/hoohash_sm_XY.cubin for the exact compute capability,
 *   2. a cubin for the same major and a lower minor (SASS is forward
 *      compatible within a major version, e.g. sm_86 runs on sm_89),
 *   3. cubins/hoohash.ptx, JIT-compiled by the driver (any newer GPU).
 */
/*
 * The CUDA image has two kernels per algorithm: <name> (Hoohash_hash or
 * Pepepow_hash), the fast fixed-point matrix step (approximate, about 1 hash
 * in 6000 wrong; every hit is re-checked on the CPU), and <name>_exact, the
 * exact FP64 step (--hoohash-exact). Images built before the fast step have
 * only Hoohash_hash, which is exact, and no Pepepow kernels.
 */
static const char *cuda_kernel_name(StratumContext *ctx)
{
  return algorithm_is_pepepow(ctx->config->algorithm) ? "Pepepow_hash" : "Hoohash_hash";
}

static bool load_cuda_hoohash(StratumContext *ctx, CudaResources *resource, const char *path)
{
  const char *name = cuda_kernel_name(ctx);
  char exact[64];
  snprintf(exact, sizeof(exact), "%s_exact", name);
  if (ctx->config->hoohash_exact &&
      load_cuda_kernel_binary(resource, path, exact, ctx->config->gpu_work_multiplier))
  {
    resource->hoohash_fast = 0;
    return true;
  }
  if (!load_cuda_kernel_binary(resource, path, name, ctx->config->gpu_work_multiplier))
    return false;
  // Here <name>_exact is absent or not asked for, so <name> is the fast
  // kernel exactly when the image also carries the exact one.
  resource->hoohash_fast = cuda_module_has_function(resource, exact);
  return true;
}

static bool load_best_cuda_kernel(StratumContext *ctx, CudaResources *resource, const char *exe_dir)
{
  const int major = resource->device_prop.major;
  const int minor = resource->device_prop.minor;
  char path[1024];

  for (int m = minor; m >= 0; m--)
  {
    snprintf(path, sizeof(path), "%s/cubins/hoohash_sm_%d%d.cubin", exe_dir, major, m);
    FILE *f = fopen(path, "rb");
    if (!f)
      continue;
    fclose(f);
    if (m != minor)
      printf("No cubin for sm_%d%d, trying compatible sm_%d%d\n", major, minor, major, m);
    if (load_cuda_hoohash(ctx, resource, path))
    {
      printf("Loaded CUDA %s kernel %s for %s (%s)\n", cuda_kernel_name(ctx), path, resource->device_name,
             resource->hoohash_fast ? "fast" : "exact");
      return true;
    }
  }

  snprintf(path, sizeof(path), "%s/cubins/hoohash.ptx", exe_dir);
  FILE *f = fopen(path, "rb");
  if (f)
  {
    fclose(f);
    printf("JIT-compiling CUDA kernel from %s for sm_%d%d (first start can take a while)\n", path, major, minor);
    if (load_cuda_hoohash(ctx, resource, path))
    {
      printf("Loaded CUDA %s kernel %s for %s (%s)\n", cuda_kernel_name(ctx), path, resource->device_name,
             resource->hoohash_fast ? "fast" : "exact");
      return true;
    }
  }

  fprintf(stderr, "No usable CUDA kernel for %s (compute %d.%d) in %s/cubins\n",
          resource->device_name, major, minor, exe_dir);
  return false;
}

int initialize_mining(StratumContext *ctx, const char *username, const char *algorithm, char *exe_dir)
{
  ctx->worker = username;
  ctx->ms->num_cpu_threads = get_cpu_threads();
  if (ctx->config->cpu_threads > 0)
    ctx->ms->num_cpu_threads = ctx->config->cpu_threads;
  // printf("CPU threads %d\n", ctx->ms->num_cpu_threads);
  ctx->ms->num_opencl_threads = 0;
  ctx->ms->num_cuda_threads = 0;

  if (ctx->config->disable_gpu == false)
  {
    if (ctx->config->disable_opencl == false)
    {
      ctx->opencl_resources = initalize_all_opencl_gpus(ctx, &ctx->opencl_device_count);
      if (ctx->config->list_gpus == false)
      {
        printf("OpenCL devices found: %d\n", ctx->opencl_device_count);
        const char *kernel_name = algorithm_opencl_kernel(algorithm);
        const char *required_extensions[] = {"cl_khr_fp64"};
        cl_uint kept = 0;
        for (cl_uint i = 0; i < ctx->opencl_device_count; i++)
        {
          OpenCLResources *r = &ctx->opencl_resources[i];
          cl_int compile_kernel_error = compile_opencl_kernel_from_xxd_header(ctx, r, hoohash_cl_source, hoohash_cl_source_len, kernel_name, required_extensions, 1);
          if (compile_kernel_error != CL_SUCCESS)
          {
            // One broken driver/device must not stop the others from mining.
            fprintf(stderr, "Disabling OpenCL device %s (PCI-BUS-ID: %u): %s kernel failed to build, error %d\n",
                    r->device_name, r->pci_bus_id, kernel_name, compile_kernel_error);
            cleanup_opencl_resources(r);
            continue;
          }
          printf("Loaded OpenCL %s kernel for %s (PCI-BUS-ID: %u)\n", kernel_name, r->device_name, r->pci_bus_id);
          opencl_autotune_hoohash(ctx, r, exe_dir); /* both kernels share the tuned matrix step */
          if (kept != i)
            ctx->opencl_resources[kept] = *r;
          kept++;
        }
        ctx->opencl_device_count = kept;
      }
    }
    /* CUDA is not supported for Hoohash v2. */
    if (ctx->config->disable_cuda == false && algorithm_has_cuda(algorithm))
    {
      ctx->cuda_resources = initialize_all_cuda_gpus(&ctx->cuda_device_count, ctx->config->selected_gpus, ctx->config->selected_gpus_num);
      if (ctx->cuda_resources != NULL && ctx->config->list_gpus == false)
      {
        printf("CUDA devices found: %d\n", ctx->cuda_device_count);
        if (strcmp(algorithm, "hoohash") == 0 || algorithm_is_pepepow(algorithm))
        {
          unsigned int kept = 0;
          for (unsigned int i = 0; i < ctx->cuda_device_count; i++)
          {
            CudaResources *r = &ctx->cuda_resources[i];
            printf("CUDA device %u: %s, compute capability %d.%d\n", i, r->device_name, r->device_prop.major, r->device_prop.minor);
            if (!load_best_cuda_kernel(ctx, r, exe_dir))
            {
              fprintf(stderr, "Disabling CUDA device %s (PCI-BUS-ID: %u)\n", r->device_name, r->pci_bus_id);
              cleanup_cuda_resources(r);
              continue;
            }
            if (kept != i)
              ctx->cuda_resources[kept] = *r;
            kept++;
          }
          ctx->cuda_device_count = kept;
        }
      }
    }
  }
  return 0;
}

void initialize_reporting_devices(StratumContext *ctx)
{
  if (ctx->config->disable_cpu == false)
  {
    ReportingDevice *cpu_reporting_device = init_reporting_device(0, "CPU");
    add_reporting_device(ctx->hd, cpu_reporting_device);
  }
  if (ctx->config->disable_gpu == false)
  {
    if (ctx->config->disable_opencl == false)
    {
      for (unsigned int i = 0; i < ctx->opencl_device_count; i++)
      {
        char device_name[64];
        snprintf(device_name, sizeof(device_name), "GPU[BUS_ID: %d]", ctx->opencl_resources[i].pci_bus_id);
        ReportingDevice *opencl_reporting_device = init_reporting_device(ctx->cpu_device_count + i, device_name);
        add_reporting_device(ctx->hd, opencl_reporting_device);
      }
    }
    if (ctx->config->disable_cuda == false)
    {
      for (unsigned int i = 0; i < ctx->cuda_device_count; i++)
      {
        char device_name[64];
        snprintf(device_name, sizeof(device_name), "GPU[BUS_ID: %d]", ctx->cuda_resources[i].pci_bus_id);
        ReportingDevice *cuda_reporting_device = init_reporting_device(ctx->cpu_device_count + ctx->opencl_device_count + i, device_name);
        add_reporting_device(ctx->hd, cuda_reporting_device);
      }
    }
  }
}

int main(int argc, char **argv)
{
  // Unbuffered stdout: when output goes to a pipe (GUI launcher, HiveOS log),
  // full buffering would hold back log lines and reorder them against stderr.
  setvbuf(stdout, NULL, _IONBF, 0);
  signal(SIGINT, cleanup);
  signal(SIGTERM, cleanup);
#ifndef _WIN32
  signal(SIGPIPE, SIG_IGN);
#endif

  struct HoominerConfig *config = calloc(1, sizeof(struct HoominerConfig));
  config->username = "user";
  config->password = "x";
  config->algorithm = "hoohash";

  // Initialize context
  ctx = init_stratum_context();
  if (!ctx)
  {
    printf("Failed to allocate StratumContext\n");
    free(config);
    return 1;
  }
  ctx->config = config;
  ctx->version = HOOMINER_VERSION;
  printf("Welcome to Hoominer v%s\n", ctx->version);

  // Parse arguments
  parse_args(argc, argv, config);
  // Run a quick endianness self-test on Windows to aid debugging
  self_test_hash_endianness();
  if (config->debug == 1)
  {
    if (strcmp(config->algorithm, "pepepow") == 0)
    {
      printf("[self-test] Running PEPEPOW test vectors...\n");
      self_test_pepepow();
    }
    else
    {
      printf("[self-test] Running hoohash test vectors...\n");
      self_test_from_main_vectors();
    }
  }

  if (config->list_gpus == false && config->benchmark == false)
  {
    if (!config->username)
    {
      printf("--user required.\n");
      cleanup(1);
      return 1;
    }
    if (config->stratum_urls_num == 0)
    {
      printf("--stratum required, e.g. --stratum stratum+tcp://pool.example.com:5555\n");
      cleanup(1);
      return 1;
    }
  }

  ctx->ms = init_mining_state();
  if (!ctx->ms)
  {
    printf("Failed to initialize mining state\n");
    cleanup(1);
    return 1;
  }
  ctx->cpu_device_count = 0;
  if (ctx->config->disable_cpu == 0)
  {
    ctx->cpu_device_count = 1;
  }
  int display_devices_length = ctx->cpu_device_count + ctx->opencl_device_count + ctx->cuda_device_count;
  ctx->hd = init_hashrate_display(display_devices_length);
  if (!ctx->hd)
  {
    printf("Failed to initialize hashrate display\n");
    cleanup(1);
    return 1;
  }
  // printf("Initialized Hashrate calculation for %d\n", display_devices_length);

  // Get executable's directory
#ifdef _WIN32
  char exe_dir_buf[1024] = {0};
  get_exe_dir(exe_dir_buf, sizeof(exe_dir_buf));
  char *exe_dir = exe_dir_buf;
#else
  // The real location: argv[0] is only "hoominer" when started through PATH,
  // and a symlink's folder has no cubins.
  exe_path = realpath("/proc/self/exe", NULL);
  if (!exe_path)
    exe_path = strdup(argv[0]);
  if (!exe_path)
  {
    fprintf(stderr, "Failed to allocate memory for executable path\n");
    cleanup(1);
    return 1;
  }
  char *exe_dir = dirname(exe_path);
#endif
  printf("Executable directory: %s\n", exe_dir);

  // Initialize mining resources
  apply_opencl_cache_env(config);
  if (config->opencl_kernel_path && hoohash_cl_load_file(config->opencl_kernel_path) != 0)
  {
    cleanup(1);
    return 1;
  }
  if (initialize_mining(ctx, config->username, config->algorithm, exe_dir) != 0)
  {
    printf("Failed to initialize mining resources.\n");
    cleanup(1);
    return 1;
  }

  if (config->list_gpus == true)
  {
    list_gpus(ctx);
    cleanup(1);
    return 1;
  }

  if (config->benchmark == true)
  {
    if (strcmp(config->algorithm, "hoohash") != 0 && !algorithm_is_hoohash_v2(config->algorithm) &&
        !algorithm_is_pepepow(config->algorithm))
    {
      printf("--benchmark supports --algorithm hoohash, hoohashv2 and pepepow.\n");
      cleanup(1);
      return 1;
    }
    int bench_status = run_hoohash_benchmark(ctx, config->benchmark_seconds, config->benchmark_json);
    fflush(stdout);
    // cleanup() always exits; report a failed GPU check via the exit code.
    if (bench_status != 0)
      exit(2);
    cleanup(0);
    return 0;
  }

  initialize_reporting_devices(ctx);

  struct MHD_Daemon *daemon = NULL;
  if (config->api_enabled)
  {
    daemon = start_api(ctx, config);
  }

  /*
   * Connection loop. The miner never gives up: pool maintenance or a network
   * outage should not need a manual restart. Each failure moves on to the next
   * configured pool; after a full round of failures the delay doubles, up to
   * RECONNECT_MAX_DELAY_MS, so a dead pool is not hammered. A connection that
   * stayed up for RECONNECT_STABLE_SECONDS resets the delay.
   */
  const int RECONNECT_MIN_DELAY_MS = 1000;
  const int RECONNECT_MAX_DELAY_MS = 60000;
  const int RECONNECT_STABLE_SECONDS = 60;
  int reconnect_delay_ms = RECONNECT_MIN_DELAY_MS;
  int failed_attempts = 0;

  // Developer fee state, see DEVFEE_* above. Each coin has its own address;
  // an algorithm without one pays no fee.
  const char *devfee_address = NULL;
  if (strcmp(config->algorithm, "hoohash") == 0)
    devfee_address = DEVFEE_ADDRESS_HOOHASH;
  else if (strcmp(config->algorithm, "pepepow") == 0)
    devfee_address = DEVFEE_ADDRESS_PEPEPOW;
  const bool devfee_enabled = devfee_address != NULL;
  double user_seconds = 0.0; // time mined for the user
  double dev_seconds = 0.0;  // time mined for the developer
  double dev_retry_at = 0.0; // after a failed developer session, wait until this monotonic time
  int user_pool_index = 0;   // pool of the last successful user connection
  bool dev_session = false;
  bool ever_connected = false;
  const double failback_seconds = config->failback_minutes * 60.0;

  if (devfee_enabled)
    printf("Developer fee: %.0f%% of mining time (%.0f s after every %.0f min of mining) goes to %s\n",
           DEVFEE_PERCENT, DEVFEE_SESSION_SECONDS,
           DEVFEE_SESSION_SECONDS * (100.0 - DEVFEE_PERCENT) / DEVFEE_PERCENT / 60.0, devfee_address);

  while (true)
  {
    ctx->running = true;
    // A developer session mines on the pool the user was last mining on.
    if (dev_session)
      ctx->current_stratum_index = user_pool_index;
    const int pool_index = ctx->current_stratum_index % config->stratum_urls_num;
    const char *username = dev_session ? devfee_address : config->username;
    // A developer session pays off the whole balance owed (at least one session).
    const double dev_target = dev_session ? devfee_owed_seconds(user_seconds, dev_seconds) : 0.0;
    time_t connected_at = time(NULL);
    double mined = 0.0;     // seconds this connection was mining
    bool switching = false; // planned switch between user and developer mining
    bool failing_back = false; // planned return from a backup pool to the first pool

    ctx->devfee_active = dev_session;
    if (start_stratum_connection(ctx, config, username) == 0)
    {
      if (ever_connected)
        ctx->reconnects++;
      ever_connected = true;
      if (!dev_session)
        user_pool_index = pool_index;
      const double started = monotonic_seconds();
      // Run until disconnection or until it is time to switch.
      while (ctx->running)
      {
        sleep_ms(100); // Check running status periodically
        mined = monotonic_seconds() - started;
        if (!dev_session && pool_index != 0 && failback_seconds > 0 && mined >= failback_seconds)
        {
          printf("Failback: mined %.0f minutes on backup pool %d, trying the first pool again.\n",
                 mined / 60.0, pool_index + 1);
          failing_back = true;
          ctx->running = false;
          break;
        }
        if (!devfee_enabled)
          continue;
        bool switch_now = dev_session
                              ? mined >= dev_target
                              : devfee_owed_seconds(user_seconds + mined, dev_seconds) >= DEVFEE_SESSION_SECONDS &&
                                    monotonic_seconds() >= dev_retry_at;
        if (switch_now)
        {
          switching = true;
          ctx->running = false;
        }
      }
      mined = monotonic_seconds() - started;
      if (!switching && !failing_back)
        printf("Disconnected from stratum server.\n");
    }
    cleanup_stratum_connection(ctx);

    if (dev_session)
    {
      dev_seconds += mined;
      dev_session = false;
      if (switching)
      {
        printf("Developer fee: done, mining for %s again.\n", config->username);
      }
      else
      {
        printf("Developer fee: session ended early, retrying in %.0f minutes.\n", DEVFEE_RETRY_SECONDS / 60.0);
        dev_retry_at = monotonic_seconds() + DEVFEE_RETRY_SECONDS;
      }
      // Straight back to the user's pool; this is not a failure of that pool.
      ctx->current_stratum_index = user_pool_index;
      continue;
    }

    user_seconds += mined;
    if (failing_back)
    {
      // Not a failure: go straight to the first pool. If it is still down the
      // normal rotation brings us back to the backups.
      ctx->current_stratum_index = 0;
      failed_attempts = 0;
      reconnect_delay_ms = RECONNECT_MIN_DELAY_MS;
      continue;
    }
    if (switching)
    {
      printf("Developer fee: mining %.0f s for the developer (%.0f%%).\n",
             devfee_owed_seconds(user_seconds, dev_seconds), DEVFEE_PERCENT);
      dev_session = true;
      continue;
    }

    if (time(NULL) - connected_at >= RECONNECT_STABLE_SECONDS)
    {
      failed_attempts = 0;
      reconnect_delay_ms = RECONNECT_MIN_DELAY_MS;
    }
    else
    {
      failed_attempts++;
    }

    int delay_ms = RECONNECT_MIN_DELAY_MS;
    if (failed_attempts > 0 && failed_attempts % config->stratum_urls_num == 0)
    {
      // Every configured pool failed in a row: back off 2, 4, 8 ... 60 s.
      reconnect_delay_ms = reconnect_delay_ms * 2 > RECONNECT_MAX_DELAY_MS ? RECONNECT_MAX_DELAY_MS : reconnect_delay_ms * 2;
      delay_ms = reconnect_delay_ms;
    }
    printf("Reconnecting in %.1f seconds...\n", delay_ms / 1000.0);
    sleep_ms(delay_ms);
  }
  if (daemon)
  {
    stop_api(daemon);
  }
  cleanup(0); // Unreachable due to infinite loop, kept for completeness
  return 0;
}
