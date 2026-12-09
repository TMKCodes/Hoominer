#include "miner-hoohash.h"
#include <time.h>
#include <stdint.h>
#include <inttypes.h>
#ifndef _WIN32
#include <malloc.h>
#endif
#include "platform_compat.h"
#include "hoohash_cl.h"
#include "miner-pepepow.h"

#ifdef _WIN32
#include <windows.h>
// Simple CLOCK_MONOTONIC shim using QPC
static void clock_gettime_monotonic(struct timespec *ts)
{
  static LARGE_INTEGER freq = {0};
  LARGE_INTEGER now;
  if (!freq.QuadPart)
  {
    QueryPerformanceFrequency(&freq);
  }
  QueryPerformanceCounter(&now);
  long double seconds = (long double)now.QuadPart / (long double)freq.QuadPart;
  ts->tv_sec = (time_t)seconds;
  ts->tv_nsec = (long)((seconds - ts->tv_sec) * 1e9);
}
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
#define clock_gettime(id, ts) clock_gettime_monotonic(ts)

// endian helpers for Windows
static inline uint64_t __byte_swap_u64(uint64_t x)
{
  return ((x & 0x00000000000000FFULL) << 56) |
         ((x & 0x000000000000FF00ULL) << 40) |
         ((x & 0x0000000000FF0000ULL) << 24) |
         ((x & 0x00000000FF000000ULL) << 8) |
         ((x & 0x000000FF00000000ULL) >> 8) |
         ((x & 0x0000FF0000000000ULL) >> 24) |
         ((x & 0x00FF000000000000ULL) >> 40) |
         ((x & 0xFF00000000000000ULL) >> 56);
}
static inline uint64_t htole64(uint64_t x)
{
  // Windows is little-endian; keep x
  return x;
}
static inline uint64_t le64toh(uint64_t x)
{
  return x;
}
#endif

static uint64_t make_session_nonce_base(const void *salt);

MiningState *init_mining_state()
{
  MiningState *state = calloc(1, sizeof(MiningState));
  if (!state)
  {
    fprintf(stderr, "Failed to allocate memory for MiningState\n");
    exit(1);
  }
  state->num_cpu_threads = 0;
  state->num_opencl_threads = 0;
  state->num_cuda_threads = 0;
  state->global_target = NULL;
  state->extranonce = NULL;
  state->extranonce2_size = 0;
  state->job = NULL;
  state->mining_cpu_threads = NULL;
  state->mining_opencl_threads = NULL;
  state->mining_cuda_threads = NULL;
  state->new_job_available = 0;
  state->job_generation = 0;
  state->target_generation = 0;
  state->nonce_session_base = make_session_nonce_base(state);
  pthread_mutex_init(&state->job_mutex, NULL);
  pthread_mutex_init(&state->target_mutex, NULL);

  state->job_queue.head = 0;
  state->job_queue.tail = 0;
  pthread_mutex_init(&state->job_queue.queue_mutex, NULL);
  pthread_cond_init(&state->job_queue.queue_cond, NULL);
  for (int i = 0; i < JOB_QUEUE_SIZE; i++)
  {
    state->job_queue.jobs[i].job_id = NULL;
    state->job_queue.jobs[i].running = 0;
    state->job_queue.jobs[i].completed = 0;
  }

  return state;
}

void uint64_to_little_endian(uint64_t value, uint8_t *buffer)
{
  value = htole64(value);
  memcpy(buffer, &value, sizeof(uint64_t));
}

uint64_t little_endian_to_uint64(const uint8_t *buffer)
{
  uint64_t value;
  memcpy(&value, buffer, sizeof(uint64_t));
  return le64toh(value);
}

void smallJobHeader(const uint64_t *ids, uint8_t *headerData)
{
  for (size_t i = 0; i < 4; i++)
  {
    uint64_to_little_endian(ids[i], headerData + i * 8);
  }
}

int hex_to_bytes(const char *hex, uint8_t *bytes, size_t len)
{
  if (strlen(hex) != len * 2)
    return -1;
  for (size_t i = 0; i < len; i++)
  {
    if (sscanf(hex + i * 2, "%2hhx", &bytes[i]) != 1)
      return -1;
  }
  return 0;
}

void print_hex(const char *label, const uint8_t *data, size_t len)
{
  printf("%s: 0x", label);
  for (size_t i = 0; i < len; i++)
    printf("%02x", data[i]);
  printf("\n");
}

static int encode_hex_into(const uint8_t *bytes, size_t length, char *out, size_t out_size)
{
  if (!bytes || !out || out_size < (length * 2 + 1))
  {
    return -1;
  }
  for (size_t i = 0; i < length; i++)
  {
    snprintf(out + i * 2, 3, "%02x", bytes[i]);
  }
  out[length * 2] = '\0';
  return 0;
}

int submit_mining_solution(const char *worker, const char *job_id, uint64_t nonce, uint8_t *hash, MiningState *ms, StratumContext *ctx, int reporting_index)
{
  (void)ms;
  // A share does not end the job: keep hashing it until the pool sends a new one.
  if (!worker || !job_id || !hash)
  {
    fprintf(stderr, "submit_mining_solution: invalid parameters\n");
    return -1;
  }

  char nonce_hex[17];
  snprintf(nonce_hex, sizeof(nonce_hex), "%016" PRIx64, nonce);
  char hash_hex[DOMAIN_HASH_SIZE * 2 + 1];
  if (encode_hex_into(hash, DOMAIN_HASH_SIZE, hash_hex, sizeof(hash_hex)) != 0)
  {
    fprintf(stderr, "submit_mining_solution: failed to encode hash\n");
    return -1;
  }

  printf("Solution found, Nonce: %" PRIu64 ", PoW hash: %s\n", (uint64_t)nonce, hash_hex);

  char submission_buffer[4096];
  int written = snprintf(submission_buffer, sizeof(submission_buffer),
                         "{\"id\":1,\"method\":\"mining.submit\",\"params\":[\"%s\",\"%s\",\"%s\",\"%s\"]}\n",
                         worker, job_id, nonce_hex, hash_hex);
  if (written < 0 || (size_t)written >= sizeof(submission_buffer))
  {
    fprintf(stderr, "submit_mining_solution: JSON buffer too small\n");
    return -1;
  }

  int ret = stratum_send(ctx, submission_buffer, (size_t)written);
  if (ret != 0)
  {
    fprintf(stderr, "submit_mining_solution: failed to send share to pool\n");
    return -1;
  }
  enqueue_int_fifo(&ctx->mining_submit_fifo, reporting_index);
  return 0;
}

/* CPU threads add to the shared hashrate counter once per this many hashes. */
#define CPU_HASHRATE_FLUSH 64

/* Upper bound for one GPU launch: kernels index work items with a 32-bit int. */
#define GPU_MAX_WORK_ITEMS ((uint64_t)1 << 30)

static uint64_t splitmix64(uint64_t *x)
{
  uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/* Per-process random value; mixes wall clock, high-resolution clock and ASLR. */
static uint64_t make_session_nonce_base(const void *salt)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  uint64_t seed = (uint64_t)time(NULL);
  seed ^= ((uint64_t)ts.tv_sec << 32) ^ (uint64_t)ts.tv_nsec;
  seed ^= (uint64_t)(uintptr_t)salt;
  seed ^= (uint64_t)(uintptr_t)&seed << 16;
  seed ^= (uint64_t)clock();
  splitmix64(&seed);
  return splitmix64(&seed);
}

double mining_now_ms(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

/* Copy the current share target. Returns 0 if the pool has not sent one yet. */
int mining_snapshot_target(MiningState *ms, uint8_t out[DOMAIN_HASH_SIZE], unsigned int *generation)
{
  int ok = 0;
  pthread_mutex_lock(&ms->target_mutex);
  *generation = ms->target_generation;
  if (ms->global_target)
  {
    memcpy(out, ms->global_target, DOMAIN_HASH_SIZE);
    ok = 1;
  }
  pthread_mutex_unlock(&ms->target_mutex);
  return ok;
}

/* Parse a pool extranonce (hex, at most 32 bits) used as the nonce prefix. */
static int parse_extranonce_prefix(const char *hex, uint64_t *value, int *bits)
{
  size_t len = strlen(hex);
  if (len == 0 || len > 8)
    return 0;
  uint64_t v = 0;
  for (size_t i = 0; i < len; i++)
  {
    char c = hex[i];
    int d;
    if (c >= '0' && c <= '9')
      d = c - '0';
    else if (c >= 'a' && c <= 'f')
      d = c - 'a' + 10;
    else if (c >= 'A' && c <= 'F')
      d = c - 'A' + 10;
    else
      return 0;
    v = (v << 4) | (uint64_t)d;
  }
  *value = v;
  *bits = (int)len * 4;
  return 1;
}

static uint64_t device_slot_count(StratumContext *ctx)
{
  return (ctx->hd && ctx->hd->device_count > 0) ? (uint64_t)ctx->hd->device_count : 1;
}

/*
 * A device's private slice of the 64-bit Hoohash nonce space.
 * Every reporting device (CPU = slot 0, then OpenCL, then CUDA) owns a
 * disjoint region, so local devices never hash the same nonce. When the pool
 * assigns an extranonce it becomes the high bits of the nonce; a random
 * per-process start inside each region keeps separate rigs apart even if the
 * pool hands everyone the same extranonce (or none).
 */
NonceRegion mining_nonce_region(StratumContext *ctx, int slot)
{
  MiningState *ms = ctx->ms;
  uint64_t slots = device_slot_count(ctx);
  if (slot < 0)
    slot = 0;

  uint64_t prefix = 0;
  int prefix_bits = 0;
  pthread_mutex_lock(&ms->target_mutex);
  if (ms->extranonce)
    parse_extranonce_prefix(ms->extranonce, &prefix, &prefix_bits);
  pthread_mutex_unlock(&ms->target_mutex);

  NonceRegion region;
  if (prefix_bits == 0)
  {
    /* Whole 64-bit space; the session base randomizes where it sits. */
    region.size = UINT64_MAX / slots;
    region.base = ms->nonce_session_base + (uint64_t)slot * region.size;
    region.start = 0;
    return region;
  }

  int free_bits = 64 - prefix_bits; /* 32..60 */
  region.size = ((uint64_t)1 << free_bits) / slots;
  region.base = (prefix << free_bits) | ((uint64_t)slot * region.size);
  region.start = (region.size >= 2) ? (ms->nonce_session_base % (region.size / 2)) : 0;
  return region;
}

/* A device's private slice of the 32-bit PEPEPOW nonce space. */
NonceRegion mining_nonce_region32(StratumContext *ctx, int slot)
{
  uint64_t slots = device_slot_count(ctx);
  if (slot < 0)
    slot = 0;
  NonceRegion region;
  region.size = 0x100000000ULL / slots;
  region.base = (uint64_t)slot * region.size;
  region.start = 0;
  return region;
}

/*
 * Keep a device's scan position across jobs. Only when its region changes
 * (the pool assigned a new extranonce) does it start over. A new job ID often
 * carries the same header (e.g. a re-notify after a share); restarting at the
 * region start would rehash nonces that were already submitted and find the
 * same share again before any new one.
 * Returns 1 if the position was reset.
 */
int mining_nonce_follow(NonceRegion *current, int *have_region, uint64_t *pos,
                        NonceRegion fresh, uint64_t first_offset)
{
  if (*have_region && current->base == fresh.base && current->size == fresh.size)
    return 0;
  *current = fresh;
  *have_region = 1;
  *pos = (fresh.start + first_offset) % fresh.size;
  return 1;
}

/*
 * Reserve `count` consecutive nonces at *pos and return the first one. Wraps
 * to the region start rather than running past the end, so a batch never
 * spills into another device's region or into the extranonce bits.
 */
uint64_t mining_nonce_take(const NonceRegion *region, uint64_t *pos, uint64_t count)
{
  if (count > region->size)
    count = region->size;
  if (*pos > region->size - count)
    *pos = 0;
  uint64_t first = region->base + *pos;
  *pos += count;
  return first;
}

/*
 * Scale a GPU batch size so one launch takes about target_ms. Small launches
 * waste time on launch/sync overhead; very long ones mine stale work after a
 * job change. The result is a multiple of `granularity` in [granularity, max].
 */
uint64_t mining_autotune_batch(uint64_t current, uint64_t granularity, uint64_t max_size,
                               double elapsed_ms, int target_ms)
{
  if (target_ms <= 0 || elapsed_ms <= 0.0 || granularity == 0 || current == 0)
    return current;
  double ratio = (double)target_ms / elapsed_ms;
  if (ratio > 0.9 && ratio < 1.1)
    return current;
  if (ratio > 2.0)
    ratio = 2.0;
  if (ratio < 0.5)
    ratio = 0.5;
  uint64_t next = (uint64_t)((double)current * ratio / (double)granularity) * granularity;
  uint64_t max_aligned = (max_size / granularity) * granularity;
  if (max_aligned < granularity)
    max_aligned = granularity;
  if (next < granularity)
    next = granularity;
  if (next > max_aligned)
    next = max_aligned;
  return next;
}

/* Copy the newest job. Returns 0 if there is none or it is not runnable. */
static int get_current_job(MiningState *ms, QueuedJob *job, char **current_job_id, unsigned int *generation)
{
  pthread_mutex_lock(&ms->job_queue.queue_mutex);
  *generation = ms->job_generation;
  if (ms->job_queue.head == ms->job_queue.tail)
  {
    // Queue is empty
    pthread_mutex_unlock(&ms->job_queue.queue_mutex);
    return 0;
  }
  // Get the most recent job (at tail - 1)
  int tail_idx = (ms->job_queue.tail - 1 + JOB_QUEUE_SIZE) % JOB_QUEUE_SIZE;
  *job = ms->job_queue.jobs[tail_idx];
  if (*current_job_id == NULL || strcmp(*current_job_id, job->job_id) != 0)
  {
    free(*current_job_id);
    *current_job_id = strdup(job->job_id);
    if (!*current_job_id)
    {
      pthread_mutex_unlock(&ms->job_queue.queue_mutex);
      fprintf(stderr, "Memory allocation failed for job_id\n");
      return 0;
    }
  }
  int job_valid = job->running && !job->completed;
  pthread_mutex_unlock(&ms->job_queue.queue_mutex);
  return job_valid;
}

static void add_nonces_processed(StratumContext *ctx, ReportingDevice *device, uint64_t count)
{
  if (count == 0)
    return;
  pthread_mutex_lock(&ctx->hd->hashrate_mutex);
  device->nonces_processed += count;
  pthread_mutex_unlock(&ctx->hd->hashrate_mutex);
}

void *mining_cpu_thread(void *arg)
{
  MiningThread *mt = (MiningThread *)arg;
  StratumContext *ctx = mt->ctx;
  const int thread_index = mt->threadIndex;
  free(mt);
  MiningState *ms = ctx->ms;
  State state = {0};
  char *current_job_id = NULL;
  int reporting_index = 0;
  if (reporting_index >= ctx->hd->device_count)
  {
    fprintf(stderr, "CPU reporting index %d exceeds device count %d\n", reporting_index, ctx->hd->device_count);
    return NULL;
  }
  ReportingDevice *cpu_reporting_device = ctx->hd->devices[reporting_index];

  const uint64_t step = (uint64_t)ms->num_cpu_threads;
  uint8_t target[DOMAIN_HASH_SIZE];
  unsigned int target_gen = 0;
  NonceRegion region = {0};
  int have_region = 0;
  uint64_t pos = 0;

  while (ctx->running)
  {
    QueuedJob current_job = {0};
    unsigned int job_gen = 0;
    if (!get_current_job(ms, &current_job, &current_job_id, &job_gen) ||
        !mining_snapshot_target(ms, target, &target_gen))
    {
      sleep_ms(100);
      continue;
    }

    memcpy(state.PrevHeader, current_job.header, DOMAIN_HASH_SIZE);
    state.Timestamp = current_job.timestamp;
    memcpy(state.mat, current_job.matrix, sizeof(double) * 64 * 64);
    struct timespec start_time, end_time;
    if (ctx->config->debug == 1)
    {
      clock_gettime(CLOCK_MONOTONIC, &start_time);
      printf("Starting job %s\n", current_job_id);
    }

    // Continue from this device's previous position (see mining_nonce_follow);
    // only a new extranonce restarts it.
    // CPU threads interleave inside the CPU's nonce region.
    mining_nonce_follow(&region, &have_region, &pos, mining_nonce_region(ctx, reporting_index),
                        (uint64_t)thread_index);
    uint64_t nonces_processed_for_job = 0;
    unsigned int unflushed = 0;

    // No locks in the hot loop: a new job or difficulty bumps a generation counter.
    while (ctx->running && ms->job_generation == job_gen)
    {
      if (ms->target_generation != target_gen)
        mining_snapshot_target(ms, target, &target_gen);

      state.Nonce = region.base + pos;
      uint8_t result[DOMAIN_HASH_SIZE];
      CalculateProofOfWorkValue(&state, result);
      nonces_processed_for_job++;
      if (++unflushed >= CPU_HASHRATE_FLUSH)
      {
        add_nonces_processed(ctx, cpu_reporting_device, unflushed);
        unflushed = 0;
      }

      if (compare_target(result, target, DOMAIN_HASH_SIZE) <= 0)
      {
        if (ctx->config->debug == 1)
          printf("Submitting solution for job %s\n", current_job_id);
        submit_mining_solution(ctx->worker, current_job_id, state.Nonce, result, ms, ctx, reporting_index);
        // Keep mining this job; more shares may follow.
      }
      pos += step;
      if (pos >= region.size)
        pos = (uint64_t)thread_index % region.size; // wrap inside the CPU's region
    }
    add_nonces_processed(ctx, cpu_reporting_device, unflushed);

    if (ctx->config->debug == 1)
    {
      clock_gettime(CLOCK_MONOTONIC, &end_time);
      long elapsed_ns = (end_time.tv_sec - start_time.tv_sec) * 1000000000L +
                        (end_time.tv_nsec - start_time.tv_nsec);
      double elapsed_ms = elapsed_ns / 1e6;
      printf("Job %s: runtime: %.3f ms, and nonces processed %" PRIu64 "\n", current_job_id, elapsed_ms, nonces_processed_for_job);
    }
  }

  free(current_job_id);
  return NULL;
}

void *mining_opencl_thread(void *arg)
{
  MiningThread *mt = (MiningThread *)arg;
  StratumContext *ctx = mt->ctx;
  const int thread_index = mt->threadIndex;
  free(mt);
  MiningState *ms = ctx->ms;
  State state = {0};
  char *current_job_id = NULL;
  unsigned int trim_counter = 0;
  OpenCLResources *resource = &ctx->opencl_resources[thread_index];
  cl_ulong local_work_size = resource->max_work_group_size;
  cl_ulong global_work_size = resource->max_global_work_size;
  time_t last_opencl_reset = time(NULL);
  int reporting_index = ctx->cpu_device_count + thread_index;
  if (reporting_index >= ctx->hd->device_count)
  {
    fprintf(stderr, "OpenCL reporting index %d exceeds device count %d\n", reporting_index, ctx->hd->device_count);
    return NULL;
  }
  ReportingDevice *opencl_reporting_device = ctx->hd->devices[reporting_index];
  uint8_t target[DOMAIN_HASH_SIZE];
  unsigned int target_gen = 0;
  NonceRegion region = {0};
  int have_region = 0;
  uint64_t pos = 0;

  while (ctx->running)
  {
    QueuedJob current_job = {0};
    unsigned int job_gen = 0;
    if (!get_current_job(ms, &current_job, &current_job_id, &job_gen) ||
        !mining_snapshot_target(ms, target, &target_gen))
    {
      sleep_ms(100);
      continue;
    }

    memcpy(state.PrevHeader, current_job.header, DOMAIN_HASH_SIZE);
    state.Timestamp = current_job.timestamp;
    memcpy(state.mat, current_job.matrix, sizeof(double) * 64 * 64);
    struct timespec start_time, end_time;
    if (ctx->config->debug == 1)
    {
      clock_gettime(CLOCK_MONOTONIC, &start_time);
      printf("Starting job %s\n", current_job_id);
    }
    // Continue from this device's previous position (see mining_nonce_follow);
    // only a new extranonce restarts it.
    mining_nonce_follow(&region, &have_region, &pos, mining_nonce_region(ctx, reporting_index), 0);
    cl_ulong nonces_processed_for_job = 0;

    while (ctx->running && ms->job_generation == job_gen)
    {
      if (ctx->config->opencl_reset_interval > 0 && time(NULL) - last_opencl_reset >= ctx->config->opencl_reset_interval)
      {
        const char *required_extensions[] = {"cl_khr_fp64"};
        printf("Resetting OpenCL device %d (interval %d s)\n", thread_index, ctx->config->opencl_reset_interval);
        cl_int reset_err = opencl_reinit_device(ctx, resource, hoohash_cl_source, hoohash_cl_source_len, "Hoohash_hash", required_extensions, 1);
        if (reset_err != CL_SUCCESS)
        {
          fprintf(stderr, "OpenCL reset failed for device %d: %d\n", thread_index, reset_err);
          sleep_ms(1000);
        }
        local_work_size = resource->max_work_group_size;
        global_work_size = resource->max_global_work_size;
        last_opencl_reset = time(NULL);
      }

      if (ms->target_generation != target_gen)
        mining_snapshot_target(ms, target, &target_gen);

      cl_ulong start_nonce = mining_nonce_take(&region, &pos, global_work_size);
      OpenCLResult result = {0};
      double launch_start = mining_now_ms();
      cl_int status = run_opencl_hoohash_kernel(resource, global_work_size, local_work_size,
                                                state.PrevHeader, target, state.mat, state.Timestamp,
                                                start_nonce, &result);
      double launch_ms = mining_now_ms() - launch_start;

#ifndef _WIN32
      if (++trim_counter >= 1000)
      {
        malloc_trim(0);
        trim_counter = 0;
      }
#endif

      if (status != CL_SUCCESS)
      {
        if (status == CL_INVALID_WORK_GROUP_SIZE && local_work_size > 1)
        {
          fprintf(stderr, "Device %d: Kernel execution failed: CL_INVALID_WORK_GROUP_SIZE. Reducing local work size by half.\n", thread_index);
          local_work_size /= 2;
        }
        else
        {
          fprintf(stderr, "Device %d: Kernel execution failed: %d\n", thread_index, status);
        }
        break;
      }

      add_nonces_processed(ctx, opencl_reporting_device, global_work_size);
      nonces_processed_for_job += global_work_size;

      if (result.nonce != 0 && compare_target(result.hash, target, DOMAIN_HASH_SIZE) <= 0)
      {
        if (ctx->config->debug == 1)
          printf("Submitting solution for job %s\n", current_job_id);
        submit_mining_solution(ctx->worker, current_job_id, result.nonce, result.hash, ms, ctx, reporting_index);
        // Keep mining this job from the next nonce range.
      }
      global_work_size = mining_autotune_batch(global_work_size, local_work_size, GPU_MAX_WORK_ITEMS,
                                               launch_ms, ctx->config->gpu_batch_ms);
    }
    if (ctx->config->debug == 1)
    {
      clock_gettime(CLOCK_MONOTONIC, &end_time);
      long elapsed_ns = (end_time.tv_sec - start_time.tv_sec) * 1000000000L +
                        (end_time.tv_nsec - start_time.tv_nsec);
      double elapsed_ms = elapsed_ns / 1e6;
      printf("Job %s: runtime: %.3f ms, nonces processed %" PRIu64 ", batch %" PRIu64 "\n",
             current_job_id, elapsed_ms, (uint64_t)nonces_processed_for_job, (uint64_t)global_work_size);
    }
  }

  free(current_job_id);
  return NULL;
}

void *mining_cuda_thread(void *arg)
{
  MiningThread *mt = (MiningThread *)arg;
  StratumContext *ctx = mt->ctx;
  const int thread_index = mt->threadIndex;
  free(mt);
  MiningState *ms = ctx->ms;
  State state = {0};
  char *current_job_id = NULL;

  // Validate thread index and CUDA resources
  if (!ctx || !ctx->cuda_resources || thread_index >= (int)ctx->cuda_device_count)
  {
    fprintf(stderr, "Invalid CUDA thread parameters: ctx=%p, threadIndex=%d, device_count=%u\n",
            ctx, thread_index, ctx ? ctx->cuda_device_count : 0);
    return NULL;
  }
  CudaResources *resource = &ctx->cuda_resources[thread_index];
  const uint64_t block_size = resource->optimal_block_size > 0 ? resource->optimal_block_size : 1;
  uint64_t max_grid = GPU_MAX_WORK_ITEMS / block_size;
  if (max_grid > (uint64_t)resource->device_prop.maxGridSize[0])
    max_grid = (uint64_t)resource->device_prop.maxGridSize[0];

  int reporting_index = ctx->cpu_device_count + ctx->opencl_device_count + thread_index;
  if (reporting_index >= ctx->hd->device_count || reporting_index < 0)
  {
    fprintf(stderr, "CUDA reporting index %d exceeds device count %d or is negative\n", reporting_index, ctx->hd->device_count);
    return NULL;
  }

  // Additional validation for reporting device
  if (!ctx->hd->devices || !ctx->hd->devices[reporting_index])
  {
    fprintf(stderr, "Invalid reporting device at index %d\n", reporting_index);
    return NULL;
  }

  ReportingDevice *cuda_reporting_device = ctx->hd->devices[reporting_index];
  cuda_reporting_device->nonces_processed = 0;
  uint8_t target[DOMAIN_HASH_SIZE];
  unsigned int target_gen = 0;
  NonceRegion region = {0};
  int have_region = 0;
  uint64_t pos = 0;

  while (ctx->running)
  {
    QueuedJob current_job = {0};
    unsigned int job_gen = 0;
    if (!get_current_job(ms, &current_job, &current_job_id, &job_gen) ||
        !mining_snapshot_target(ms, target, &target_gen))
    {
      sleep_ms(100);
      continue;
    }

    memcpy(state.PrevHeader, current_job.header, DOMAIN_HASH_SIZE);
    state.Timestamp = current_job.timestamp;
    memcpy(state.mat, current_job.matrix, sizeof(double) * 64 * 64);
    struct timespec start_time, end_time;
    if (ctx->config->debug == 1)
    {
      clock_gettime(CLOCK_MONOTONIC, &start_time);
      printf("Starting job %s\n", current_job_id);
    }
    // Continue from this device's previous position (see mining_nonce_follow);
    // only a new extranonce restarts it.
    mining_nonce_follow(&region, &have_region, &pos, mining_nonce_region(ctx, reporting_index), 0);
    uint64_t nonces_processed_for_job = 0;

    while (ctx->running && ms->job_generation == job_gen)
    {
      if (ms->target_generation != target_gen)
        mining_snapshot_target(ms, target, &target_gen);

      const uint64_t batch = (uint64_t)resource->optimal_grid_size * block_size;
      uint64_t start_nonce = mining_nonce_take(&region, &pos, batch);
      CudaResult result = {0};
      double launch_start = mining_now_ms();
      int error = run_cuda_hoohash_kernel(resource, state.PrevHeader, target, state.mat,
                                          (long long)state.Timestamp, start_nonce, &result);
      double launch_ms = mining_now_ms() - launch_start;

      if (error != 0)
      {
        fprintf(stderr, "Device %d: Kernel execution failed: %d\n", thread_index, error);
        break;
      }

      add_nonces_processed(ctx, cuda_reporting_device, batch);
      nonces_processed_for_job += batch;

      if (result.nonce != 0 && compare_target(result.hash, target, DOMAIN_HASH_SIZE) <= 0)
      {
        uint8_t cpu_result[DOMAIN_HASH_SIZE];
        state.Nonce = result.nonce;
        CalculateProofOfWorkValue(&state, cpu_result);
        if (memcmp(cpu_result, result.hash, DOMAIN_HASH_SIZE) != 0)
        {
          printf("Warning: Mismatch between CPU and GPU result for nonce %" PRIu64 "\n", result.nonce);
          print_hex("CPU Result", cpu_result, DOMAIN_HASH_SIZE);
          print_hex("GPU Result", result.hash, DOMAIN_HASH_SIZE);
        }
        else
        {
          if (ctx->config->debug == 1)
            printf("Submitting solution for job %s\n", current_job_id);
          submit_mining_solution(ctx->worker, current_job_id, result.nonce, result.hash, ms, ctx, reporting_index);
          // Keep mining this job from the next nonce range.
        }
      }

      resource->optimal_grid_size = (size_t)mining_autotune_batch(resource->optimal_grid_size, 1, max_grid,
                                                                  launch_ms, ctx->config->gpu_batch_ms);
    }

    if (ctx->config->debug == 1)
    {
      clock_gettime(CLOCK_MONOTONIC, &end_time);
      long elapsed_ns = (end_time.tv_sec - start_time.tv_sec) * 1000000000L +
                        (end_time.tv_nsec - start_time.tv_nsec);
      double elapsed_ms = elapsed_ns / 1e6;
      printf("Job %s: runtime: %.3f ms, nonces processed %" PRIu64 ", grid %zu\n",
             current_job_id, elapsed_ms, nonces_processed_for_job, resource->optimal_grid_size);
    }
  }

  free(current_job_id);
  return NULL;
}

int start_mining_threads(StratumContext *ctx, MiningState *ms)
{
  if (ctx->config->disable_cpu == false)
  {
    ms->mining_cpu_threads = malloc(ms->num_cpu_threads * sizeof(pthread_t));
    if (!ms->mining_cpu_threads)
    {
      printf("start_mining_threads: Failed to allocate mining_threads\n");
      return 1;
    }
    if (ctx->config->debug == 1)
      printf("Starting %d CPU threads\n", ms->num_cpu_threads);

    /* Select the CPU thread function based on the configured algorithm. */
    void *(*mining_thread_fn)(void *) = mining_cpu_thread;
    if (strcmp(ctx->config->algorithm, "pepepow") == 0)
      mining_thread_fn = mining_cpu_thread_pepepow;

    for (int i = 0; i < ms->num_cpu_threads; i++)
    {
      MiningThread *mt = malloc(sizeof(MiningThread));
      if (!mt)
      {
        printf("start_mining_threads: Failed to allocate MiningThread\n");
        return 1;
      }
      mt->threadIndex = i;
      mt->ctx = ctx;
      if (pthread_create(&ms->mining_cpu_threads[i], NULL, mining_thread_fn, mt) != 0)
      {
        printf("start_mining_threads: Failed to create thread %d\n", i);
        free(mt);
        return 1;
      }
    }
  }
  /* GPU (OpenCL) threads: supported for both hoohash and pepepow.
   * CUDA is not supported for pepepow. */
  if (ctx->config->disable_gpu == false)
  {
    if (ctx->config->disable_opencl == false)
    {
      ms->num_opencl_threads = ctx->opencl_device_count;
      ms->mining_opencl_threads = malloc(ms->num_opencl_threads * sizeof(pthread_t));
      if (!ms->mining_opencl_threads)
      {
        printf("start_mining_threads: Failed to allocate mining_threads\n");
        return 1;
      }
      if (ctx->config->debug == 1)
        printf("Starting %d OpenCL threads\n", ms->num_opencl_threads);

      void *(*opencl_thread_fn)(void *) = mining_opencl_thread;
      if (strcmp(ctx->config->algorithm, "pepepow") == 0)
        opencl_thread_fn = mining_opencl_thread_pepepow;

      for (int i = 0; i < ms->num_opencl_threads; i++)
      {
        MiningThread *mt = malloc(sizeof(MiningThread));
        if (!mt)
        {
          printf("start_mining_threads: Failed to allocate MiningThread\n");
          return 1;
        }
        mt->threadIndex = i;
        mt->ctx = ctx;
        if (pthread_create(&ms->mining_opencl_threads[i], NULL, opencl_thread_fn, mt))
        {
          printf("start_mining_threads: Failed to create thread %d\n", i);
          free(mt);
          return 1;
        }
      }
    }
    if (ctx->config->disable_cuda == false &&
        strcmp(ctx->config->algorithm, "pepepow") != 0)
    {
      ms->num_cuda_threads = ctx->cuda_device_count;
      ms->mining_cuda_threads = malloc(ms->num_cuda_threads * sizeof(pthread_t));
      if (!ms->mining_cuda_threads)
      {
        printf("start_mining_threads: Failed to allocate mining_threads\n");
        return 1;
      }
      if (ctx->config->debug == 1)
        printf("Starting %d CUDA threads\n", ms->num_cuda_threads);
      for (int i = 0; i < ms->num_cuda_threads; i++)
      {
        MiningThread *mt = malloc(sizeof(MiningThread));
        if (!mt)
        {
          printf("start_mining_threads: Failed to allocate MiningThread\n");
          return 1;
        }
        mt->threadIndex = i;
        mt->ctx = ctx;
        if (pthread_create(&ms->mining_cuda_threads[i], NULL, mining_cuda_thread, mt))
        {
          printf("start_mining_threads: Failed to create thread %d\n", i);
          free(mt);
          return 1;
        }
      }
    }
  }
  return 0;
}

/* ------------------------------------------------------------------------- */
/* Offline benchmark and GPU self-check (--benchmark)                         */
/* ------------------------------------------------------------------------- */

#define BENCH_VERIFY_JOBS 4
#define BENCH_VERIFY_STARTS 4
#define BENCH_MAX_WARMUP_MS 3000.0

typedef struct
{
  const char *backend; /* "opencl", "cuda" or "cpu" */
  char name[320];
  int bus;             /* PCI bus id, -1 for the CPU */
  int verified;        /* 1 passed, 0 failed, -1 not checked (the CPU is the reference) */
  int checks;          /* verification checks passed */
  uint64_t hashes;     /* hashes in the measured window (after warm-up) */
  double seconds;      /* length of the measured window */
  double hashrate;     /* H/s */
  uint64_t batch;      /* work items per launch at the end of the run */
  uint64_t local;      /* OpenCL work-group size / CUDA block size */
  uint64_t launches;   /* kernel launches in the measured window */
  double verify_seconds; /* time spent in the single-nonce check */
  char error[512];
} BenchResult;

/* Deterministic synthetic jobs so runs are comparable between machines and
 * builds. The hashrate is measured on job 0; the others widen the check. */
static void benchmark_make_job(State *state, int job)
{
  memset(state, 0, sizeof(*state));
  for (int i = 0; i < DOMAIN_HASH_SIZE; i++)
    state->PrevHeader[i] = (uint8_t)(i * 37 + 11 + job * 101);
  state->Timestamp = 1700000000000LL + job * 1000LL;
  generateHoohashMatrix(state->PrevHeader, state->mat);
}

static const uint64_t bench_verify_starts[BENCH_VERIFY_STARTS] = {
    0x0000000000001000ULL, 0x00000123456789ABULL, 0x7FFFFFFFFFFF0000ULL, 0xFEDCBA9876540000ULL};

typedef struct
{
  OpenCLResources *cl;
  cl_ulong cl_local;
  CudaResources *cuda;
  int verify_count; /* nonces to check one by one (--benchmark-verify) */
} BenchDevice;

/* One launch of about `want` work items from `start`. *items receives the
 * number actually launched. Returns 0 on success, the backend error otherwise. */
static int bench_launch(BenchDevice *d, State *s, uint8_t *target, uint64_t start, uint64_t want,
                        uint64_t *items, uint64_t *nonce, uint8_t *hash)
{
  if (d->cuda)
  {
    CudaResult r = {0};
    int err = run_cuda_hoohash_kernel(d->cuda, s->PrevHeader, target, s->mat, (long long)s->Timestamp, start, &r);
    uint64_t block = d->cuda->optimal_block_size > 0 ? d->cuda->optimal_block_size : 1;
    *items = (uint64_t)d->cuda->optimal_grid_size * block;
    *nonce = r.nonce;
    memcpy(hash, r.hash, DOMAIN_HASH_SIZE);
    return err;
  }
  for (;;)
  {
    uint64_t groups = (want + d->cl_local - 1) / d->cl_local;
    *items = (groups > 0 ? groups : 1) * d->cl_local;
    OpenCLResult r = {0};
    cl_int err = run_opencl_hoohash_kernel(d->cl, *items, d->cl_local, s->PrevHeader, target, s->mat,
                                           s->Timestamp, start, &r);
    if (err == CL_INVALID_WORK_GROUP_SIZE && d->cl_local > 1)
    {
      d->cl_local /= 2;
      continue;
    }
    *nonce = r.nonce;
    memcpy(hash, r.hash, DOMAIN_HASH_SIZE);
    return err;
  }
}

/* Checks one reported result against the CPU reference: it must exist, lie in
 * the launched nonce range, match the CPU hash and meet the target. */
static int bench_check(const char *what, State *state, uint8_t *target, uint64_t start, uint64_t items,
                       uint64_t nonce, const uint8_t *gpu_hash, BenchResult *res)
{
  uint8_t cpu_hash[DOMAIN_HASH_SIZE];
  if (nonce == 0)
  {
    snprintf(res->error, sizeof(res->error), "%s: kernel reported no result although the target guarantees one", what);
    return 0;
  }
  if (nonce < start || nonce - start >= items)
  {
    snprintf(res->error, sizeof(res->error), "%s: reported nonce %" PRIu64 " is outside the launched range [%" PRIu64 ", %" PRIu64 ")",
             what, nonce, start, start + items);
    return 0;
  }
  state->Nonce = nonce;
  CalculateProofOfWorkValue(state, cpu_hash);
  if (memcmp(cpu_hash, gpu_hash, DOMAIN_HASH_SIZE) != 0)
  {
    snprintf(res->error, sizeof(res->error), "%s: hash mismatch at nonce %" PRIu64 " (GPU results would be rejected)", what, nonce);
    print_hex("    CPU", cpu_hash, DOMAIN_HASH_SIZE);
    print_hex("    GPU", gpu_hash, DOMAIN_HASH_SIZE);
    return 0;
  }
  if (compare_target(cpu_hash, target, DOMAIN_HASH_SIZE) > 0)
  {
    snprintf(res->error, sizeof(res->error), "%s: reported nonce %" PRIu64 " does not meet the target", what, nonce);
    return 0;
  }
  return 1;
}

#define BENCH_CONTIGUOUS_START 0x10000ULL

/* Launches exactly one work item, so the result is the hash of `nonce` itself
 * (with a target every hash meets). */
static int bench_launch_one(BenchDevice *d, State *s, uint8_t *easy, uint64_t nonce, uint64_t *found, uint8_t *hash)
{
  if (d->cuda)
  {
    const size_t grid = d->cuda->optimal_grid_size, block = d->cuda->optimal_block_size;
    d->cuda->optimal_grid_size = 1;
    d->cuda->optimal_block_size = 1;
    CudaResult r = {0};
    int err = run_cuda_hoohash_kernel(d->cuda, s->PrevHeader, easy, s->mat, (long long)s->Timestamp, nonce, &r);
    d->cuda->optimal_grid_size = grid;
    d->cuda->optimal_block_size = block;
    *found = r.nonce;
    memcpy(hash, r.hash, DOMAIN_HASH_SIZE);
    return err;
  }
  OpenCLResult r = {0};
  cl_int err = run_opencl_hoohash_kernel(d->cl, 1, 1, s->PrevHeader, easy, s->mat, s->Timestamp, nonce, &r);
  *found = r.nonce;
  memcpy(hash, r.hash, DOMAIN_HASH_SIZE);
  return err;
}

static uint64_t bench_splitmix64(uint64_t *x)
{
  uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

/*
 * The batch checks above see only the one winning nonce per launch, so a bug
 * that breaks 1 hash in a few thousand slips through them. Here every nonce is
 * launched on its own and compared with the CPU: half of them one contiguous
 * range (any pattern in the low nonce bits), half pseudo-random 64-bit nonces
 * spread over all jobs (high bits, other matrices).
 */
static int benchmark_verify_each(BenchDevice *d, BenchResult *res)
{
  const int count = d->verify_count;
  if (count <= 0)
    return 1;
  uint8_t easy[DOMAIN_HASH_SIZE], gpu_hash[DOMAIN_HASH_SIZE], cpu_hash[DOMAIN_HASH_SIZE];
  memset(easy, 0xFF, sizeof(easy));
  const int contiguous = count / 2, scattered = count - contiguous;
  uint64_t rng = 0x5EEDB0B5ULL, first_bad = 0;
  int wrong = 0, done = 0, first_bad_job = 0;
  State state;
  double start = mining_now_ms();

  for (int job = 0; job < BENCH_VERIFY_JOBS; job++)
  {
    benchmark_make_job(&state, job);
    int n = scattered / BENCH_VERIFY_JOBS + (job < scattered % BENCH_VERIFY_JOBS);
    if (job == 0)
      n += contiguous;
    for (int i = 0; i < n; i++)
    {
      uint64_t nonce, found = 0;
      if (job == 0 && i < contiguous)
        nonce = BENCH_CONTIGUOUS_START + (uint64_t)i;
      else
        do
          nonce = bench_splitmix64(&rng);
        while (nonce == 0);
      int err = bench_launch_one(d, &state, easy, nonce, &found, gpu_hash);
      if (err != 0)
      {
        snprintf(res->error, sizeof(res->error), "single-nonce check: kernel launch failed: %d", err);
        return 0;
      }
      state.Nonce = nonce;
      CalculateProofOfWorkValue(&state, cpu_hash);
      done++;
      if (found != nonce || memcmp(cpu_hash, gpu_hash, DOMAIN_HASH_SIZE) != 0)
      {
        if (wrong < 3)
        {
          printf("  [FAIL] %s: nonce %" PRIu64 " (job %d): %s\n", res->name, nonce, job,
                 found != nonce ? "kernel reported a different nonce" : "hash mismatch");
          print_hex("    CPU", cpu_hash, DOMAIN_HASH_SIZE);
          print_hex("    GPU", gpu_hash, DOMAIN_HASH_SIZE);
        }
        if (wrong == 0)
        {
          first_bad = nonce;
          first_bad_job = job;
        }
        wrong++;
      }
    }
  }
  res->verify_seconds = (mining_now_ms() - start) / 1000.0;
  if (wrong > 0)
  {
    snprintf(res->error, sizeof(res->error), "%d of %d nonces checked one by one are wrong (first: nonce %" PRIu64 ", job %d)",
             wrong, done, first_bad, first_bad_job);
    return 0;
  }
  res->checks += done;
  return 1;
}

/*
 * Verification, done before measuring so a fast but wrong kernel never gets a
 * hashrate:
 *   - every-hash-wins target on several jobs and nonce ranges: hash correctness,
 *   - 1-in-256 target: the in-kernel target comparison and nonce bookkeeping,
 *   - impossible target: no false positives,
 *   - then benchmark_verify_each(): every nonce of a sample checked on its own.
 */
static int benchmark_verify(BenchDevice *d, BenchResult *res)
{
  State state;
  uint8_t easy[DOMAIN_HASH_SIZE], sparse[DOMAIN_HASH_SIZE], none[DOMAIN_HASH_SIZE], hash[DOMAIN_HASH_SIZE];
  memset(easy, 0xFF, sizeof(easy));
  memset(none, 0x00, sizeof(none));
  memset(sparse, 0xFF, sizeof(sparse));
  sparse[0] = 0x00; /* most significant byte zero: about 1 in 256 hashes meet it */
  const uint64_t unit = d->cuda ? 1 : d->cl_local;
  uint64_t items = 0, nonce = 0;
  char what[64];
  int err;

  res->checks = 0;
  for (int job = 0; job < BENCH_VERIFY_JOBS; job++)
  {
    benchmark_make_job(&state, job);
    for (int r = 0; r < BENCH_VERIFY_STARTS; r++)
    {
      snprintf(what, sizeof(what), "job %d, range %d", job, r);
      if ((err = bench_launch(d, &state, easy, bench_verify_starts[r], unit * 4, &items, &nonce, hash)) != 0)
        goto launch_failed;
      if (!bench_check(what, &state, easy, bench_verify_starts[r], items, nonce, hash, res))
        return 0;
      res->checks++;
    }
  }

  benchmark_make_job(&state, 0);
  for (int r = 0; r < BENCH_VERIFY_STARTS; r++)
  {
    snprintf(what, sizeof(what), "1/256 target, range %d", r);
    /* 64 work groups of >= 64 items: ~16+ expected hits, a miss is practically impossible. */
    if ((err = bench_launch(d, &state, sparse, bench_verify_starts[r], unit * 64 < 4096 ? 4096 : unit * 64,
                            &items, &nonce, hash)) != 0)
      goto launch_failed;
    if (!bench_check(what, &state, sparse, bench_verify_starts[r], items, nonce, hash, res))
      return 0;
    res->checks++;
  }

  snprintf(what, sizeof(what), "impossible target");
  if ((err = bench_launch(d, &state, none, bench_verify_starts[0], unit * 64, &items, &nonce, hash)) != 0)
    goto launch_failed;
  if (nonce != 0)
  {
    snprintf(res->error, sizeof(res->error), "%s: kernel reported nonce %" PRIu64 " although no hash can meet it (false positive)",
             what, nonce);
    return 0;
  }
  res->checks++;
  return benchmark_verify_each(d, res);

launch_failed:
  snprintf(res->error, sizeof(res->error), "%s: kernel launch failed: %d", what, err);
  return 0;
}

static double benchmark_warmup_ms(int seconds)
{
  double ms = seconds * 1000.0 / 5.0;
  return ms > BENCH_MAX_WARMUP_MS ? BENCH_MAX_WARMUP_MS : ms;
}

static void benchmark_print_rate(const BenchResult *res)
{
  double rate = res->hashrate;
  const char *unit = "H/s";
  if (rate >= 1e9)
  {
    rate /= 1e9;
    unit = "GH/s";
  }
  else if (rate >= 1e6)
  {
    rate /= 1e6;
    unit = "MH/s";
  }
  else if (rate >= 1e3)
  {
    rate /= 1e3;
    unit = "kH/s";
  }
  printf("  %-40s %10.2f %s  (%" PRIu64 " hashes in %.1f s", res->name, rate, unit, res->hashes, res->seconds);
  if (res->batch > 0)
    printf(", batch %" PRIu64 " x %" PRIu64 ", %" PRIu64 " launches", res->batch, res->local, res->launches);
  printf(")\n");
}

static void benchmark_report_verify(const BenchResult *res)
{
  if (res->verified)
    printf("  [ OK ] %s: GPU hashes match the CPU reference (%d checks, single-nonce check %.1f s)\n", res->name, res->checks,
           res->verify_seconds);
  else
    printf("  [FAIL] %s: %s\n", res->name, res->error);
}

/* Shared measuring loop. The first part of the run is a warm-up that is not
 * counted, so batch auto-tuning and GPU clocks settle before timing starts. */
static int benchmark_measure(StratumContext *ctx, BenchDevice *d, int seconds, BenchResult *res)
{
  State state;
  benchmark_make_job(&state, 0);
  uint8_t impossible_target[DOMAIN_HASH_SIZE], hash[DOMAIN_HASH_SIZE];
  memset(impossible_target, 0x00, sizeof(impossible_target));
  const int target_ms = ctx->config->gpu_batch_ms > 0 ? ctx->config->gpu_batch_ms : 50;

  uint64_t global = 0, max_grid = 0;
  if (d->cuda)
  {
    const uint64_t block = d->cuda->optimal_block_size > 0 ? d->cuda->optimal_block_size : 1;
    max_grid = GPU_MAX_WORK_ITEMS / block;
    if (max_grid > (uint64_t)d->cuda->device_prop.maxGridSize[0])
      max_grid = (uint64_t)d->cuda->device_prop.maxGridSize[0];
  }
  else
    global = d->cl->max_global_work_size > 0 ? d->cl->max_global_work_size : d->cl_local * 1024;

  const double warmup_ms = benchmark_warmup_ms(seconds);
  uint64_t hashes = 0, launches = 0, nonce = 1, items = 0, found = 0;
  double begin = mining_now_ms(), start = begin, now = begin;
  int measuring = 0;
  while (ctx->running)
  {
    if (!measuring && now - begin >= warmup_ms)
    {
      measuring = 1;
      start = now;
      hashes = launches = 0;
    }
    if (measuring && now - start >= seconds * 1000.0)
      break;
    double t0 = mining_now_ms();
    int err = bench_launch(d, &state, impossible_target, nonce, global, &items, &found, hash);
    now = mining_now_ms();
    if (err != 0)
    {
      snprintf(res->error, sizeof(res->error), "kernel launch failed while measuring: %d", err);
      return 0;
    }
    if (measuring)
    {
      hashes += items;
      launches++;
    }
    nonce += items;
    if (d->cuda)
      d->cuda->optimal_grid_size = (size_t)mining_autotune_batch(d->cuda->optimal_grid_size, 1, max_grid, now - t0, target_ms);
    else
      global = mining_autotune_batch(global, d->cl_local, GPU_MAX_WORK_ITEMS, now - t0, target_ms);
  }
  res->hashes = hashes;
  res->launches = launches;
  res->seconds = measuring ? (now - start) / 1000.0 : 0.0;
  res->hashrate = res->seconds > 0 ? hashes / res->seconds : 0.0;
  res->batch = items;
  res->local = d->cuda ? (uint64_t)d->cuda->optimal_block_size : d->cl_local;
  return 1;
}

static int benchmark_opencl(StratumContext *ctx, OpenCLResources *resource, int seconds, BenchResult *res)
{
  res->backend = "opencl";
  res->bus = (int)resource->pci_bus_id;
  snprintf(res->name, sizeof(res->name), "OpenCL %s (bus %u)", resource->device_name, resource->pci_bus_id);
  BenchDevice d = {resource, resource->max_work_group_size > 0 ? resource->max_work_group_size : 64, NULL,
                   ctx->config->benchmark_verify};

  res->verified = benchmark_verify(&d, res);
  benchmark_report_verify(res);
  if (!res->verified)
    return 0;
  if (!benchmark_measure(ctx, &d, seconds, res))
  {
    res->verified = 0;
    printf("  [FAIL] %s: %s\n", res->name, res->error);
    return 0;
  }
  benchmark_print_rate(res);
  return 1;
}

static int benchmark_cuda(StratumContext *ctx, CudaResources *resource, int seconds, BenchResult *res)
{
  res->backend = "cuda";
  res->bus = (int)resource->pci_bus_id;
  snprintf(res->name, sizeof(res->name), "CUDA %s (bus %u)", resource->device_name, resource->pci_bus_id);
  BenchDevice d = {NULL, 0, resource, ctx->config->benchmark_verify};

  res->verified = benchmark_verify(&d, res);
  benchmark_report_verify(res);
  if (!res->verified)
    return 0;
  if (!benchmark_measure(ctx, &d, seconds, res))
  {
    res->verified = 0;
    printf("  [FAIL] %s: %s\n", res->name, res->error);
    return 0;
  }
  benchmark_print_rate(res);
  return 1;
}

typedef struct
{
  StratumContext *ctx;
  volatile int *stop;
  uint64_t first_nonce;
  uint64_t hashes;
} BenchCpuThread;

static void *benchmark_cpu_worker(void *arg)
{
  BenchCpuThread *t = (BenchCpuThread *)arg;
  State state;
  benchmark_make_job(&state, 0);
  uint8_t out[DOMAIN_HASH_SIZE];
  state.Nonce = t->first_nonce;
  while (!*t->stop && t->ctx->running)
  {
    CalculateProofOfWorkValue(&state, out);
    state.Nonce++;
    t->hashes++;
  }
  return NULL;
}

static void benchmark_cpu(StratumContext *ctx, int threads, int seconds, BenchResult *res)
{
  if (threads < 1)
    threads = 1;
  res->backend = "cpu";
  res->bus = -1;
  res->verified = -1;
  pthread_t *ids = calloc((size_t)threads, sizeof(pthread_t));
  BenchCpuThread *work = calloc((size_t)threads, sizeof(BenchCpuThread));
  if (!ids || !work)
  {
    free(ids);
    free(work);
    snprintf(res->name, sizeof(res->name), "CPU");
    snprintf(res->error, sizeof(res->error), "out of memory");
    printf("  CPU benchmark: out of memory\n");
    return;
  }
  volatile int stop = 0;
  int started = 0;
  double start = mining_now_ms();
  for (int i = 0; i < threads; i++)
  {
    work[i].ctx = ctx;
    work[i].stop = &stop;
    work[i].first_nonce = (uint64_t)i << 40;
    if (pthread_create(&ids[i], NULL, benchmark_cpu_worker, &work[i]) != 0)
      break;
    started++;
  }
  while (ctx->running && mining_now_ms() - start < seconds * 1000.0)
    sleep_ms(50);
  stop = 1;
  uint64_t hashes = 0;
  for (int i = 0; i < started; i++)
  {
    pthread_join(ids[i], NULL);
    hashes += work[i].hashes;
  }
  snprintf(res->name, sizeof(res->name), "CPU (%d threads)", started);
  res->hashes = hashes;
  res->seconds = (mining_now_ms() - start) / 1000.0;
  res->hashrate = res->seconds > 0 ? hashes / res->seconds : 0.0;
  benchmark_print_rate(res);
  free(ids);
  free(work);
}

static void benchmark_write_json(StratumContext *ctx, const char *path, int seconds,
                                 const BenchResult *results, int count, int failures)
{
  struct HoominerConfig *cfg = ctx->config;
  json_object *root = json_object_new_object();
  json_object_object_add(root, "seconds_per_device", json_object_new_int(seconds));
  json_object_object_add(root, "warmup_seconds", json_object_new_double(benchmark_warmup_ms(seconds) / 1000.0));
  json_object_object_add(root, "opencl_kernel",
                         json_object_new_string(cfg->opencl_kernel_path ? cfg->opencl_kernel_path : "embedded"));
  json_object_object_add(root, "opencl_build_options",
                         cfg->build_options ? json_object_new_string(cfg->build_options) : NULL);
  json_object_object_add(root, "opencl_optimization_level", json_object_new_int(cfg->opencl_optimization_level));
  json_object_object_add(root, "gpu_batch_ms", json_object_new_int(cfg->gpu_batch_ms));
  json_object_object_add(root, "failures", json_object_new_int(failures));

  json_object *devices = json_object_new_array();
  for (int i = 0; i < count; i++)
  {
    const BenchResult *r = &results[i];
    json_object *d = json_object_new_object();
    json_object_object_add(d, "backend", json_object_new_string(r->backend ? r->backend : "unknown"));
    json_object_object_add(d, "name", json_object_new_string(r->name));
    json_object_object_add(d, "bus", json_object_new_int(r->bus));
    json_object_object_add(d, "verified", r->verified < 0 ? NULL : json_object_new_boolean(r->verified));
    json_object_object_add(d, "checks", json_object_new_int(r->checks));
    json_object_object_add(d, "verify_seconds", json_object_new_double(r->verify_seconds));
    json_object_object_add(d, "hashes", json_object_new_int64((int64_t)r->hashes));
    json_object_object_add(d, "seconds", json_object_new_double(r->seconds));
    json_object_object_add(d, "hashrate", json_object_new_double(r->hashrate));
    json_object_object_add(d, "batch", json_object_new_int64((int64_t)r->batch));
    json_object_object_add(d, "local", json_object_new_int64((int64_t)r->local));
    json_object_object_add(d, "launches", json_object_new_int64((int64_t)r->launches));
    json_object_object_add(d, "error", r->error[0] ? json_object_new_string(r->error) : NULL);
    json_object_array_add(devices, d);
  }
  json_object_object_add(root, "devices", devices);

  if (json_object_to_file_ext(path, root, JSON_C_TO_STRING_PRETTY) != 0)
    fprintf(stderr, "Failed to write benchmark results to %s\n", path);
  json_object_put(root);
}

int run_hoohash_benchmark(StratumContext *ctx, int seconds, const char *json_path)
{
  if (seconds < 1)
    seconds = 1;
  ctx->running = true;
  printf("\nHoohash benchmark: %d s per device (+%.1f s warm-up on GPUs), offline synthetic job.\n",
         seconds, benchmark_warmup_ms(seconds) / 1000.0);
  printf("Each GPU is first checked against the CPU reference implementation.\n\n");

  int capacity = (int)ctx->opencl_device_count + (int)ctx->cuda_device_count + 1;
  BenchResult *results = calloc((size_t)capacity, sizeof(BenchResult));
  if (!results)
  {
    printf("  Benchmark: out of memory\n");
    return 1;
  }

  int failures = 0, devices = 0;
  if (!ctx->config->disable_gpu)
  {
    for (cl_uint i = 0; i < ctx->opencl_device_count && ctx->running; i++, devices++)
      failures += !benchmark_opencl(ctx, &ctx->opencl_resources[i], seconds, &results[devices]);
    for (unsigned int i = 0; i < ctx->cuda_device_count && ctx->running; i++, devices++)
      failures += !benchmark_cuda(ctx, &ctx->cuda_resources[i], seconds, &results[devices]);
  }
  if (!ctx->config->disable_cpu && ctx->running)
  {
    benchmark_cpu(ctx, ctx->ms->num_cpu_threads, seconds, &results[devices]);
    devices++;
  }

  if (devices == 0)
    printf("  No devices to benchmark.\n");
  if (json_path)
    benchmark_write_json(ctx, json_path, seconds, results, devices, failures);
  free(results);

  if (failures > 0)
  {
    printf("\n%d device(s) FAILED verification. Do not mine with them until fixed: their shares would be rejected.\n", failures);
    return 1;
  }
  printf("\nBenchmark finished.\n");
  return 0;
}
