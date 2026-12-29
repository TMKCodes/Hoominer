#include "miner-hoohash.h"
#include <time.h>
#include <math.h>
#include <stdint.h>
#include <inttypes.h>
#ifndef _WIN32
#include <malloc.h>
#endif
#include "platform_compat.h"
#include "hoohash_cl.h"
#include "hoohash_v2.h"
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

int submit_mining_solution(const char *worker, const char *job_id, uint64_t nonce, uint8_t *hash, MiningState *ms, StratumContext *ctx, int reporting_index, unsigned int job_gen)
{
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

  char submission_buffer[4096];
  int written = snprintf(submission_buffer, sizeof(submission_buffer),
                         "{\"id\":1,\"method\":\"mining.submit\",\"params\":[\"%s\",\"%s\",\"%s\",\"%s\"]}\n",
                         worker, job_id, nonce_hex, hash_hex);
  if (written < 0 || (size_t)written >= sizeof(submission_buffer))
  {
    fprintf(stderr, "submit_mining_solution: JSON buffer too small\n");
    return -1;
  }

  if (!mining_claim_job(ms, job_id, job_gen))
    return 1;
  int ret = stratum_send_share(ctx, submission_buffer, (size_t)written, reporting_index);
  /* One write, after sending: stdout is unbuffered, and printf then writes
   * piecemeal, which on Windows takes ~0.4 ms. */
  char line[160];
  int line_len = snprintf(line, sizeof(line), "Solution found, Nonce: %" PRIu64 ", PoW hash: %s\n", nonce, hash_hex);
  fwrite(line, 1, (size_t)line_len, stdout);
  if (ret != 0)
  {
    fprintf(stderr, "submit_mining_solution: failed to send share to pool\n");
    return -1;
  }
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

/*
 * Duty-cycle throttle for --cpu-intensity / --gpu-intensity. After each slice
 * of work the thread idles so the device works `percent` of the wall time.
 * Sleep overshoot (Windows timers tick at ~15 ms) is carried over as debt and
 * taken off the next idle period, so the long-run ratio stays accurate.
 */
void mining_throttle_restart(MiningThrottle *t)
{
  t->slice_start = mining_now_ms();
  t->debt_ms = 0.0;
}

void mining_throttle_step(StratumContext *ctx, MiningThrottle *t, int percent, double min_slice_ms)
{
  const double now = mining_now_ms();
  if (percent >= 100)
  {
    t->slice_start = now;
    t->debt_ms = 0.0;
    return;
  }
  const double busy = now - t->slice_start;
  if (busy < min_slice_ms)
    return;
  if (percent < 1)
    percent = 1;
  double want = busy * (100 - percent) / percent + t->debt_ms;
  if (want > 10000.0)
    want = 10000.0; // stay responsive to stop requests and new jobs
  const double idle_start = mining_now_ms();
  const double until = idle_start + want;
  while (ctx->running)
  {
    const double left = until - mining_now_ms();
    if (left < 1.0)
      break;
    sleep_ms(left > 50.0 ? 50u : (unsigned int)left);
  }
  const double end = mining_now_ms();
  t->debt_ms = want - (end - idle_start);
  if (t->debt_ms < -200.0)
    t->debt_ms = -200.0;
  if (t->debt_ms > 200.0)
    t->debt_ms = 200.0;
  t->slice_start = end;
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
                               double elapsed_ms, double target_ms)
{
  if (target_ms <= 0.0 || elapsed_ms <= 0.0 || granularity == 0 || current == 0)
    return current;
  double ratio = target_ms / elapsed_ms;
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

/*
 * Batch size for the next GPU launch, after one of `launched` work items that
 * took `launch_ms`. Launches aim at --gpu-batch-ms (0 = keep the size), or less
 * when that would waste more than the extra launches cost:
 * - At most half the time between jobs, so the miner keeps up with fast networks.
 * - A job takes one submission, so what a launch hashes after its first winner
 *   is lost. The size that solves the most jobs per second is the n with the
 *   highest (1 - e^(-p n)) / (fixed_ms + n / rate), where p is the chance that a
 *   hash meets the target. For x = p n that is e^x - 1 - x = p * rate * fixed_ms.
 */
uint64_t mining_next_batch(StratumContext *ctx, LaunchModel *model, const uint8_t target[DOMAIN_HASH_SIZE],
                           uint64_t launched, uint64_t granularity, uint64_t max_size, double launch_ms)
{
  if (ctx->config->gpu_batch_ms <= 0 || launched == 0 || launch_ms <= 0.0 || granularity == 0)
    return launched;

  /* A launch takes fixed_ms (start, read back, kernel latency) + n / rate. The
   * rate is the best one seen; fixed_ms is a moving average of the rest that
   * rises slowly, so a launch delayed by other programs hardly counts. */
  if ((double)launched / launch_ms > model->rate)
    model->rate = (double)launched / launch_ms;
  const double fixed = launch_ms - (double)launched / model->rate;
  model->fixed_ms += (fixed - model->fixed_ms) * (fixed > model->fixed_ms ? 0.05 : 0.3);
  const double fixed_ms = model->fixed_ms > 0.2 ? model->fixed_ms : 0.2;

  double want_ms = ctx->ms->job_interval_ms / 2.0;
  if (want_ms < 5.0)
    want_ms = 5.0;
  if (want_ms > ctx->config->gpu_batch_ms)
    want_ms = ctx->config->gpu_batch_ms;
  uint64_t next = mining_autotune_batch(launched, granularity, max_size,
                                        model->fixed_ms + (double)launched / model->rate, want_ms);

  double chance = 0.0; /* the target is big-endian */
  for (int i = DOMAIN_HASH_SIZE - 1; i >= 0; i--)
    chance = (chance + target[i]) / 256.0;
  if (chance > 0.0)
  {
    const double c = chance * model->rate * fixed_ms;
    double x = sqrt(2.0 * c); /* above the root, so Newton's method closes in from one side */
    if (x > 30.0)
      x = 30.0;
    for (int i = 0; i < 40; i++)
      x -= (exp(x) - 1.0 - x - c) / (exp(x) - 1.0);
    const double best = x / chance;
    if (best < (double)next)
      next = best > (double)granularity ? (uint64_t)(best / (double)granularity) * granularity : granularity;
  }
  return next;
}

/* A new job is in the queue: wake the waiting threads. Call under queue_mutex. */
void mining_job_arrived(MiningState *ms)
{
  const double now = mining_now_ms();
  double gap = now - ms->last_job_ms; /* the first gap is huge: counts as 1 s */
  if (gap > 1000.0)
    gap = 1000.0;
  ms->job_interval_ms = ms->last_job_ms > 0.0 ? ms->job_interval_ms * 0.9 + gap * 0.1 : 1000.0;
  ms->last_job_ms = now;
  ms->new_job_available = 1;
  ms->job_generation++;
  pthread_cond_broadcast(&ms->job_queue.queue_cond);
}

/*
 * One submission per job, over all devices: several blocks from one job are
 * siblings that only burden the network. Returns 1 for the first caller with
 * this job ID and 0 for all others. Goes by ID, not generation, because a pool
 * may announce a job again.
 */
int mining_claim_job(MiningState *ms, const char *job_id, unsigned int job_gen)
{
  uint64_t key = 0xCBF29CE484222325ULL; /* FNV-1a */
  for (const char *c = job_id; *c; c++)
    key = (key ^ (uint8_t)*c) * 0x100000001B3ULL;

  int first = 1;
  pthread_mutex_lock(&ms->job_queue.queue_mutex);
  for (unsigned int i = 0; i < ms->claimed_count && i < CLAIMED_JOBS; i++)
    if (ms->claimed_jobs[i] == key)
      first = 0;
  if (first)
    ms->claimed_jobs[ms->claimed_count++ % CLAIMED_JOBS] = key;
  if (ms->job_generation == job_gen)
    ms->claimed_generation = job_gen;
  pthread_mutex_unlock(&ms->job_queue.queue_mutex);
  return first;
}

/* The job is current and nothing was submitted for it yet: keep hashing it. */
int mining_job_open(const MiningState *ms, unsigned int job_gen)
{
  return ms->job_generation == job_gen && ms->claimed_generation != job_gen;
}

/* If the current job already has its submission, sleep until the next one arrives. */
void mining_wait_next_job(StratumContext *ctx, unsigned int job_gen)
{
  MiningState *ms = ctx->ms;
  pthread_mutex_lock(&ms->job_queue.queue_mutex);
  while (ctx->running && ms->job_generation == job_gen && ms->claimed_generation == job_gen)
  {
    struct timespec until; /* wake up now and then to notice a stop */
    timespec_get(&until, TIME_UTC);
    until.tv_nsec += 100000000L;
    if (until.tv_nsec >= 1000000000L)
    {
      until.tv_sec++;
      until.tv_nsec -= 1000000000L;
    }
    pthread_cond_timedwait(&ms->job_queue.queue_cond, &ms->job_queue.queue_mutex, &until);
  }
  pthread_mutex_unlock(&ms->job_queue.queue_mutex);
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
  set_current_thread_cpu_priority(ctx->config->cpu_priority);
  MiningThrottle throttle;
  mining_throttle_restart(&throttle);

  const uint64_t step = (uint64_t)ms->num_cpu_threads;
  uint8_t target[DOMAIN_HASH_SIZE];
  unsigned int target_gen = 0;
  NonceRegion region = {0};
  int have_region = 0;
  uint64_t pos = 0;
  void (*const pow_fn)(State *, uint8_t *) =
      algorithm_is_hoohash_v2(ctx->config->algorithm) ? CalculateProofOfWorkValueV2 : CalculateProofOfWorkValue;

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
    mining_throttle_restart(&throttle);

    // No locks in the hot loop: a new job or difficulty bumps a generation counter.
    while (ctx->running && mining_job_open(ms, job_gen))
    {
      if (ms->target_generation != target_gen)
        mining_snapshot_target(ms, target, &target_gen);

      state.Nonce = region.base + pos;
      uint8_t result[DOMAIN_HASH_SIZE];
      pow_fn(&state, result);
      nonces_processed_for_job++;
      if (++unflushed >= CPU_HASHRATE_FLUSH)
      {
        add_nonces_processed(ctx, cpu_reporting_device, unflushed);
        unflushed = 0;
        mining_throttle_step(ctx, &throttle, ctx->config->cpu_intensity, 50.0);
      }

      if (compare_target(result, target, DOMAIN_HASH_SIZE) <= 0)
      {
        if (ctx->config->debug == 1)
          printf("Submitting solution for job %s\n", current_job_id);
        submit_mining_solution(ctx->worker, current_job_id, state.Nonce, result, ms, ctx, reporting_index, job_gen);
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
    mining_wait_next_job(ctx, job_gen);
  }

  free(current_job_id);
  return NULL;
}

/*
 * Every GPU hit is hashed again on the CPU before it is submitted. The fast
 * GPU kernels (fixed-point matrix step, the default) get about 1 hash in 6000
 * wrong, so a reported hit can be a wrong hash; only a CPU hash that meets the
 * target is submitted (as `cpu_hash`). A wrong hash only loses that nonce.
 * Returns 1 if the CPU hash meets the target.
 */
static int gpu_hit_recheck(StratumContext *ctx, State *state, uint64_t nonce, const uint8_t *gpu_hash,
                           const uint8_t *target, uint8_t cpu_hash[DOMAIN_HASH_SIZE], const char *device)
{
  static volatile long rejected = 0;
  state->Nonce = nonce;
  if (algorithm_is_hoohash_v2(ctx->config->algorithm))
    CalculateProofOfWorkValueV2(state, cpu_hash);
  else
    CalculateProofOfWorkValue(state, cpu_hash);
  if (compare_target(cpu_hash, (uint8_t *)target, DOMAIN_HASH_SIZE) <= 0)
    return 1;
  long n = ++rejected; /* statistics only; a lost update is harmless */
  if (ctx->config->debug == 1 || memcmp(cpu_hash, gpu_hash, DOMAIN_HASH_SIZE) == 0)
  {
    /* Equal hashes that miss the target mean the GPU's target test is wrong. */
    printf("%s: GPU hit nonce %" PRIu64 " not confirmed by the CPU, not submitted (%ld so far)\n", device, nonce, n);
    print_hex("CPU Result", cpu_hash, DOMAIN_HASH_SIZE);
    print_hex("GPU Result", gpu_hash, DOMAIN_HASH_SIZE);
  }
  return 0;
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
  LaunchModel model = {0};
  uint64_t pos = 0;
  MiningThrottle throttle;
  mining_throttle_restart(&throttle);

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
    mining_throttle_restart(&throttle);

    while (ctx->running && mining_job_open(ms, job_gen))
    {
      if (ctx->config->opencl_reset_interval > 0 && time(NULL) - last_opencl_reset >= ctx->config->opencl_reset_interval)
      {
        const char *required_extensions[] = {"cl_khr_fp64"};
        printf("Resetting OpenCL device %d (interval %d s)\n", thread_index, ctx->config->opencl_reset_interval);
        cl_int reset_err = opencl_reinit_device(ctx, resource, hoohash_cl_source, hoohash_cl_source_len,
                                                algorithm_opencl_kernel(ctx->config->algorithm), required_extensions, 1);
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

      uint8_t cpu_hash[DOMAIN_HASH_SIZE];
      if (result.nonce != 0 && compare_target(result.hash, target, DOMAIN_HASH_SIZE) <= 0 &&
          gpu_hit_recheck(ctx, &state, result.nonce, result.hash, target, cpu_hash, resource->device_name))
      {
        if (ctx->config->debug == 1)
          printf("Submitting solution for job %s\n", current_job_id);
        submit_mining_solution(ctx->worker, current_job_id, result.nonce, cpu_hash, ms, ctx, reporting_index, job_gen);
      }
      global_work_size = mining_next_batch(ctx, &model, target, global_work_size, local_work_size,
                                           GPU_MAX_WORK_ITEMS, launch_ms);
      mining_throttle_step(ctx, &throttle, ctx->config->gpu_intensity, 0.0);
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
    mining_wait_next_job(ctx, job_gen);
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
  LaunchModel model = {0};
  uint64_t pos = 0;
  MiningThrottle throttle;
  mining_throttle_restart(&throttle);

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
    mining_throttle_restart(&throttle);
    uint64_t nonces_processed_for_job = 0;

    while (ctx->running && mining_job_open(ms, job_gen))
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

      uint8_t cpu_result[DOMAIN_HASH_SIZE];
      if (result.nonce != 0 && compare_target(result.hash, target, DOMAIN_HASH_SIZE) <= 0 &&
          gpu_hit_recheck(ctx, &state, result.nonce, result.hash, target, cpu_result, resource->device_name))
      {
        if (ctx->config->debug == 1)
          printf("Submitting solution for job %s\n", current_job_id);
        submit_mining_solution(ctx->worker, current_job_id, result.nonce, cpu_result, ms, ctx, reporting_index, job_gen);
      }

      resource->optimal_grid_size = (size_t)(mining_next_batch(ctx, &model, target, batch, block_size,
                                                               max_grid * block_size, launch_ms) / block_size);
      mining_throttle_step(ctx, &throttle, ctx->config->gpu_intensity, 0.0);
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
    mining_wait_next_job(ctx, job_gen);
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
  /* GPU (OpenCL) threads: supported for hoohash, hoohashv2 and pepepow.
   * CUDA: hoohash and pepepow (not hoohashv2). */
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
    if (ctx->config->disable_cuda == false && algorithm_has_cuda(ctx->config->algorithm))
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
      void *(*cuda_thread_fn)(void *) = mining_cuda_thread;
      if (algorithm_is_pepepow(ctx->config->algorithm))
        cuda_thread_fn = mining_cuda_thread_pepepow;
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
        if (pthread_create(&ms->mining_cuda_threads[i], NULL, cuda_thread_fn, mt))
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
  char kernel_options[256]; /* OpenCL: -D options from the auto-tuner ("" = defaults) */
  unsigned nl_batch_wg;     /* OpenCL: NL_BATCH_WG argument (0 = compiled default) */
  int approx;               /* the fast (approximate) kernel was checked */
  int approx_seen;          /* GPU hashes compared with the CPU (approx mode) */
  int approx_wrong;         /* ... of which differed (approx mode; within the budget) */
  char error[512];
} BenchResult;

/* A synthetic job: the Hoohash state, or for PEPEPOW an 80-byte header
 * template (nonce zeroed) with its matrix in s.mat. */
typedef struct
{
  State s;
  uint8_t header[PEPEPOW_HEADER_SIZE];
} BenchJob;

/* Deterministic synthetic jobs so runs are comparable between machines and
 * builds. The hashrate is measured on job 0; the others widen the check. */
static void benchmark_make_job(BenchJob *j, int job, int pepepow)
{
  memset(j, 0, sizeof(*j));
  if (pepepow)
  {
    for (int i = 0; i < PEPEPOW_NONCE_OFFSET; i++)
      j->header[i] = (uint8_t)(i * 37 + 11 + job * 101);
    pepepow_matrix_from_header(j->header, j->s.mat);
    return;
  }
  for (int i = 0; i < DOMAIN_HASH_SIZE; i++)
    j->s.PrevHeader[i] = (uint8_t)(i * 37 + 11 + job * 101);
  j->s.Timestamp = 1700000000000LL + job * 1000LL;
  generateHoohashMatrix(j->s.PrevHeader, j->s.mat);
}

static const uint64_t bench_verify_starts[BENCH_VERIFY_STARTS] = {
    0x0000000000001000ULL, 0x00000123456789ABULL, 0x7FFFFFFFFFFF0000ULL, 0xFEDCBA9876540000ULL};

typedef struct
{
  OpenCLResources *cl;
  cl_ulong cl_local;
  CudaResources *cuda;
  int verify_count; /* nonces to check one by one (--benchmark-verify) */
  int pepepow;      /* Pepepow_hash kernel (32-bit nonces) instead of Hoohash_hash */
  int v2;           /* Hoohash v2: HoohashV2_hash kernel, CalculateProofOfWorkValueV2 reference */
  int approx;       /* fast kernel: a few wrong hashes are expected (see bench_approx_budget) */
} BenchDevice;

/*
 * The fast kernels get about 1 hash in 6000 wrong (tools/fastmath/model.c on
 * 2e6 hashes: 0.017%). In approx mode a wrong hash is counted instead of
 * failing the check, and the run fails if more than 3 + 1 per 1000 compared
 * hashes are wrong (4096 single nonces: ~0.7 expected, 7 allowed; a bug that
 * breaks 1% of hashes gives ~40). Checks that need one particular hash (the
 * lane check) pick a nonce the GPU computes right first.
 */
static int bench_approx_budget(const BenchResult *res)
{
  return 3 + res->approx_seen / 1000;
}

/* A GPU hash that differs from the CPU's: 1 if that is tolerated (approx mode, counted). */
static int bench_approx_tolerate(const BenchDevice *d, BenchResult *res)
{
  if (!d->approx)
    return 0;
  res->approx_wrong++;
  return res->approx_wrong <= bench_approx_budget(res) || res->approx_seen < 1000;
}

/* PEPEPOW nonces are 32 bits: test ranges are moved below 2^28, so a launch
 * never wraps and nonce 0 ("nothing found") is never in one. */
static uint64_t bench_start(const BenchDevice *d, uint64_t x)
{
  return d->pepepow ? ((x & 0x0FFFFFFFULL) | 0x1000ULL) : x;
}

/* CPU reference hash of `nonce`, in the byte order the kernels report. */
static void bench_cpu_hash(const BenchDevice *d, BenchJob *j, uint64_t nonce, uint8_t out[DOMAIN_HASH_SIZE])
{
  if (d->pepepow)
  {
    pepepow_hash_cpu(j->s.mat, j->header, (uint32_t)nonce, out);
    return;
  }
  j->s.Nonce = nonce;
  if (d->v2)
    CalculateProofOfWorkValueV2(&j->s, out);
  else
    CalculateProofOfWorkValue(&j->s, out);
}

static cl_int bench_run_opencl(BenchDevice *d, BenchJob *j, uint64_t global, uint64_t local, uint8_t *target,
                               uint64_t start, OpenCLResult *r)
{
  if (d->pepepow)
    return run_opencl_pepepow_kernel(d->cl, global, local, j->header, target, j->s.mat, start, r);
  return run_opencl_hoohash_kernel(d->cl, global, local, j->s.PrevHeader, target, j->s.mat, j->s.Timestamp, start, r);
}

/* One launch of about `want` work items from `start`. *items receives the
 * number actually launched. Returns 0 on success, the backend error otherwise. */
static int bench_launch(BenchDevice *d, BenchJob *j, uint8_t *target, uint64_t start, uint64_t want,
                        uint64_t *items, uint64_t *nonce, uint8_t *hash)
{
  if (d->cuda)
  {
    CudaResult r = {0};
    int err = d->pepepow ? run_cuda_pepepow_kernel(d->cuda, j->header, target, j->s.mat, start, &r)
                         : run_cuda_hoohash_kernel(d->cuda, j->s.PrevHeader, target, j->s.mat,
                                                   (long long)j->s.Timestamp, start, &r);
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
    cl_int err = bench_run_opencl(d, j, *items, d->cl_local, target, start, &r);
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
static int bench_check(BenchDevice *d, const char *what, BenchJob *job, uint8_t *target, uint64_t start, uint64_t items,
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
  bench_cpu_hash(d, job, nonce, cpu_hash);
  res->approx_seen++;
  if (memcmp(cpu_hash, gpu_hash, DOMAIN_HASH_SIZE) != 0 && bench_approx_tolerate(d, res))
    return 1; /* a wrong hash of the fast kernel; its CPU hash need not meet the target */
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
static int bench_launch_one(BenchDevice *d, BenchJob *j, uint8_t *easy, uint64_t nonce, uint64_t *found, uint8_t *hash)
{
  if (d->cuda)
  {
    const size_t grid = d->cuda->optimal_grid_size, block = d->cuda->optimal_block_size;
    d->cuda->optimal_grid_size = 1;
    d->cuda->optimal_block_size = 1;
    CudaResult r = {0};
    int err = d->pepepow ? run_cuda_pepepow_kernel(d->cuda, j->header, easy, j->s.mat, nonce, &r)
                         : run_cuda_hoohash_kernel(d->cuda, j->s.PrevHeader, easy, j->s.mat,
                                                   (long long)j->s.Timestamp, nonce, &r);
    d->cuda->optimal_grid_size = grid;
    d->cuda->optimal_block_size = block;
    *found = r.nonce;
    memcpy(hash, r.hash, DOMAIN_HASH_SIZE);
    return err;
  }
  OpenCLResult r = {0};
  cl_int err = bench_run_opencl(d, j, 1, 1, easy, nonce, &r);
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
  BenchJob state;
  double start = mining_now_ms();

  for (int job = 0; job < BENCH_VERIFY_JOBS; job++)
  {
    benchmark_make_job(&state, job, d->pepepow);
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
          nonce = d->pepepow ? bench_start(d, bench_splitmix64(&rng)) : bench_splitmix64(&rng);
        while (nonce == 0);
      int err = bench_launch_one(d, &state, easy, nonce, &found, gpu_hash);
      if (err != 0)
      {
        snprintf(res->error, sizeof(res->error), "single-nonce check: kernel launch failed: %d", err);
        return 0;
      }
      bench_cpu_hash(d, &state, nonce, cpu_hash);
      done++;
      res->approx_seen++;
      if (found == nonce && memcmp(cpu_hash, gpu_hash, DOMAIN_HASH_SIZE) != 0 && d->approx)
      {
        res->approx_wrong++; /* judged against the budget at the end */
        continue;
      }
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
  if (wrong == 0 && d->approx && res->approx_wrong > bench_approx_budget(res))
  {
    snprintf(res->error, sizeof(res->error),
             "%d of %d hashes compared with the CPU are wrong, more than the fast kernel's budget of %d",
             res->approx_wrong, res->approx_seen, bench_approx_budget(res));
    return 0;
  }
  if (wrong > 0)
  {
    snprintf(res->error, sizeof(res->error), "%d of %d nonces checked one by one are wrong (first: nonce %" PRIu64 ", job %d)",
             wrong, done, first_bad, first_bad_job);
    return 0;
  }
  res->checks += done;
  return 1;
}

/* Hash order of compare_target(): compares from byte 31 down. */
static int bench_hash_cmp(const uint8_t *a, const uint8_t *b)
{
  for (int i = DOMAIN_HASH_SIZE - 1; i >= 0; i--)
    if (a[i] != b[i])
      return a[i] < b[i] ? -1 : 1;
  return 0;
}

/*
 * Every lane position of a full work-group computes one nonce, checked against
 * the CPU. The single-nonce check launches 1-item work-groups and a batch
 * launch reports only its winner, so a bug in some lanes of a large
 * work-group (LDS layout, odd sizes, one bad lane) can pass both.
 *
 * The CPU hashes a range of nonces and finds one, m, whose hash is the
 * smallest within n - 1 nonces on either side (n = work-group size). With the
 * target set to that hash, every one-work-group launch starting at
 * m - n + 1 .. m contains m and no smaller hash, so the GPU must report m
 * with the CPU's hash; lane m - start computes it, so the sweep puts m on
 * every lane position (every `stride`-th, plus the last, when stride > 1).
 * A wrong hash in any other lane that falls below the target would be
 * reported instead and fail the check too. OpenCL only.
 */
static int bench_verify_lanes(BenchDevice *d, int job, uint64_t base, uint64_t stride, BenchResult *res)
{
  if (d->cuda)
    return 1;
  const uint64_t n = d->cl_local;
  const uint64_t span = 4 * n; /* m is far enough from both ends about half the time */
  uint8_t(*cpu)[DOMAIN_HASH_SIZE] = malloc((size_t)span * DOMAIN_HASH_SIZE);
  if (!cpu)
  {
    snprintf(res->error, sizeof(res->error), "lane check: out of memory");
    return 0;
  }
  BenchJob state;
  benchmark_make_job(&state, job, d->pepepow);
  base = bench_start(d, base);
  uint64_t m = 0;
  int found = 0;
  for (int attempt = 0; attempt < 16 && !found; attempt++)
  {
    uint64_t best = 0;
    for (uint64_t i = 0; i < span; i++)
    {
      bench_cpu_hash(d, &state, base + i, cpu[i]);
      if (bench_hash_cmp(cpu[i], cpu[best]) < 0)
        best = i;
    }
    if (best >= n - 1 && best + n <= span && base + best != 0) /* nonce 0 means "none found" */
    {
      m = base + best;
      found = 1;
      if (d->approx)
      {
        /* The fast kernel must compute m itself right, or every lane fails. */
        uint8_t easy[DOMAIN_HASH_SIZE], one[DOMAIN_HASH_SIZE];
        uint64_t got = 0;
        memset(easy, 0xFF, sizeof(easy));
        if (bench_launch_one(d, &state, easy, m, &got, one) == 0 && got == m &&
            memcmp(one, cpu[best], DOMAIN_HASH_SIZE) != 0)
        {
          res->approx_seen++;
          res->approx_wrong++;
          found = 0;
          base += span; /* try the next range */
        }
      }
    }
    else
      base = base + best - span / 2; /* centre the range on the minimum and look again */
  }
  if (!found)
  {
    free(cpu);
    snprintf(res->error, sizeof(res->error), "lane check: no isolated minimum found (CPU)");
    return 0;
  }
  const uint8_t *want = cpu[m - base];
  uint8_t target[DOMAIN_HASH_SIZE], hash[DOMAIN_HASH_SIZE];
  for (int i = 0; i < DOMAIN_HASH_SIZE; i++)
    target[i] = want[DOMAIN_HASH_SIZE - 1 - i]; /* compare_target reads the target forwards */

  int ok = 1;
  if (stride < 1)
    stride = 1;
  for (uint64_t lane = 0;; lane = lane + stride < n - 1 ? lane + stride : n - 1)
  {
    uint64_t start = m - lane, items = 0, nonce = 0;
    int err = bench_launch(d, &state, target, start, n, &items, &nonce, hash);
    if (err != 0)
    {
      snprintf(res->error, sizeof(res->error), "lane check (job %d, %" PRIu64 " items): kernel launch failed: %d", job, n,
               err);
      ok = 0;
    }
    else if (nonce != m || memcmp(hash, want, DOMAIN_HASH_SIZE) != 0)
    {
      snprintf(res->error, sizeof(res->error),
               "lane check (job %d, %" PRIu64 "-item work-group): nonce %" PRIu64 " on lane %" PRIu64 ": %s", job, n, m,
               lane,
               nonce != m ? (nonce == 0 ? "not reported" : "another nonce was reported (a wrong hash below the target)")
                          : "wrong hash");
      if (nonce == m)
      {
        print_hex("    CPU", want, DOMAIN_HASH_SIZE);
        print_hex("    GPU", hash, DOMAIN_HASH_SIZE);
      }
      ok = 0;
    }
    else
      res->checks++;
    if (!ok || lane == n - 1)
      break;
  }
  free(cpu);
  return ok;
}

/*
 * Verification, done before measuring so a fast but wrong kernel never gets a
 * hashrate:
 *   - every-hash-wins target on several jobs and nonce ranges: hash correctness,
 *   - 1-in-256 target: the in-kernel target comparison and nonce bookkeeping,
 *   - impossible target: no false positives,
 *   - bench_verify_lanes(): one nonce on every lane position of a full work-group (OpenCL),
 *   - then benchmark_verify_each(): every nonce of a sample checked on its own.
 */
static int benchmark_verify(BenchDevice *d, BenchResult *res)
{
  BenchJob state;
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
    benchmark_make_job(&state, job, d->pepepow);
    for (int r = 0; r < BENCH_VERIFY_STARTS; r++)
    {
      const uint64_t start = bench_start(d, bench_verify_starts[r]);
      snprintf(what, sizeof(what), "job %d, range %d", job, r);
      if ((err = bench_launch(d, &state, easy, start, unit * 4, &items, &nonce, hash)) != 0)
        goto launch_failed;
      if (!bench_check(d, what, &state, easy, start, items, nonce, hash, res))
        return 0;
      res->checks++;
    }
  }

  benchmark_make_job(&state, 0, d->pepepow);
  for (int r = 0; r < BENCH_VERIFY_STARTS; r++)
  {
    const uint64_t start = bench_start(d, bench_verify_starts[r]);
    snprintf(what, sizeof(what), "1/256 target, range %d", r);
    /* 64 work groups of >= 64 items: ~16+ expected hits, a miss is practically impossible. */
    if ((err = bench_launch(d, &state, sparse, start, unit * 64 < 4096 ? 4096 : unit * 64,
                            &items, &nonce, hash)) != 0)
      goto launch_failed;
    if (!bench_check(d, what, &state, sparse, start, items, nonce, hash, res))
      return 0;
    res->checks++;
  }

  snprintf(what, sizeof(what), "impossible target");
  if ((err = bench_launch(d, &state, none, bench_start(d, bench_verify_starts[0]), unit * 64, &items, &nonce, hash)) != 0)
    goto launch_failed;
  if (nonce != 0)
  {
    snprintf(res->error, sizeof(res->error), "%s: kernel reported nonce %" PRIu64 " although no hash can meet it (false positive)",
             what, nonce);
    return 0;
  }
  res->checks++;
  /* Every lane position on job 0, every 16th on job 1. */
  if (!bench_verify_lanes(d, 0, bench_verify_starts[1] + 0x100000ULL, 1, res) ||
      !bench_verify_lanes(d, 1, bench_verify_starts[2] + 0x100000ULL, 16, res))
    return 0;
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
  if (res->verified && res->approx)
    printf("  [ OK ] %s: fast kernel, %d of %d GPU hashes differ from the CPU reference (budget %d; %d checks, "
           "single-nonce check %.1f s)\n",
           res->name, res->approx_wrong, res->approx_seen, bench_approx_budget(res), res->checks, res->verify_seconds);
  else if (res->verified)
    printf("  [ OK ] %s: GPU hashes match the CPU reference (%d checks, single-nonce check %.1f s)\n", res->name, res->checks,
           res->verify_seconds);
  else
    printf("  [FAIL] %s: %s\n", res->name, res->error);
}

/* Shared measuring loop. The first part of the run is a warm-up that is not
 * counted, so batch auto-tuning and GPU clocks settle before timing starts. */
static int benchmark_measure(StratumContext *ctx, BenchDevice *d, int seconds, BenchResult *res)
{
  BenchJob state;
  benchmark_make_job(&state, 0, d->pepepow);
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
  snprintf(res->kernel_options, sizeof(res->kernel_options), "%s", resource->tune_options);
  res->nl_batch_wg = resource->nl_batch_wg;
  if (resource->tune_options[0] || resource->nl_batch_wg)
    printf("  %s runs tuned settings: %s%sNL_BATCH_WG %u\n", res->name, resource->tune_options,
           resource->tune_options[0] ? ", " : "", resource->nl_batch_wg);
  BenchDevice d = {resource, resource->max_work_group_size > 0 ? resource->max_work_group_size : 64, NULL,
                   ctx->config->benchmark_verify, algorithm_is_pepepow(ctx->config->algorithm),
                   algorithm_is_hoohash_v2(ctx->config->algorithm), resource->hoohash_fast};
  res->approx = d.approx;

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
  BenchDevice d = {NULL, 0, resource, ctx->config->benchmark_verify, algorithm_is_pepepow(ctx->config->algorithm), 0,
                   resource->hoohash_fast};
  res->approx = d.approx;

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
  int pepepow;
  int v2;
} BenchCpuThread;

static void *benchmark_cpu_worker(void *arg)
{
  BenchCpuThread *t = (BenchCpuThread *)arg;
  BenchDevice d;
  memset(&d, 0, sizeof(d));
  d.pepepow = t->pepepow;
  d.v2 = t->v2;
  BenchJob state;
  benchmark_make_job(&state, 0, t->pepepow);
  uint8_t out[DOMAIN_HASH_SIZE];
  uint64_t nonce = t->first_nonce;
  while (!*t->stop && t->ctx->running)
  {
    bench_cpu_hash(&d, &state, nonce++, out);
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
    work[i].pepepow = algorithm_is_pepepow(ctx->config->algorithm);
    work[i].v2 = algorithm_is_hoohash_v2(ctx->config->algorithm);
    if (work[i].pepepow)
      work[i].first_nonce = (uint64_t)i << 26; /* 32-bit nonces */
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
  json_object_object_add(root, "algorithm", json_object_new_string(cfg->algorithm));
  json_object_object_add(root, "seconds_per_device", json_object_new_int(seconds));
  json_object_object_add(root, "warmup_seconds", json_object_new_double(benchmark_warmup_ms(seconds) / 1000.0));
  json_object_object_add(root, "opencl_kernel",
                         json_object_new_string(cfg->opencl_kernel_path ? cfg->opencl_kernel_path : "embedded"));
  json_object_object_add(root, "opencl_build_options",
                         cfg->build_options ? json_object_new_string(cfg->build_options) : NULL);
  json_object_object_add(root, "opencl_optimization_level", json_object_new_int(cfg->opencl_optimization_level));
  json_object_object_add(root, "gpu_batch_ms", json_object_new_int(cfg->gpu_batch_ms));
  json_object_object_add(root, "gpu_autotune",
                         json_object_new_string(cfg->gpu_autotune == GPU_AUTOTUNE_OFF     ? "off"
                                                : cfg->gpu_autotune == GPU_AUTOTUNE_FORCE ? "force"
                                                                                          : "auto"));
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
    if (r->approx)
    {
      json_object_object_add(d, "fast_kernel", json_object_new_boolean(1));
      json_object_object_add(d, "hashes_compared", json_object_new_int(r->approx_seen));
      json_object_object_add(d, "hashes_wrong", json_object_new_int(r->approx_wrong));
    }
    json_object_object_add(d, "hashes", json_object_new_int64((int64_t)r->hashes));
    json_object_object_add(d, "seconds", json_object_new_double(r->seconds));
    json_object_object_add(d, "hashrate", json_object_new_double(r->hashrate));
    json_object_object_add(d, "batch", json_object_new_int64((int64_t)r->batch));
    json_object_object_add(d, "local", json_object_new_int64((int64_t)r->local));
    json_object_object_add(d, "launches", json_object_new_int64((int64_t)r->launches));
    if (r->backend && strcmp(r->backend, "opencl") == 0)
    {
      json_object_object_add(d, "kernel_options", json_object_new_string(r->kernel_options));
      json_object_object_add(d, "nl_batch_wg", json_object_new_int((int)r->nl_batch_wg));
    }
    json_object_object_add(d, "error", r->error[0] ? json_object_new_string(r->error) : NULL);
    json_object_array_add(devices, d);
  }
  json_object_object_add(root, "devices", devices);

  if (json_object_to_file_ext(path, root, JSON_C_TO_STRING_PRETTY) != 0)
    fprintf(stderr, "Failed to write benchmark results to %s\n", path);
  json_object_put(root);
}

/*
 * Known answers of the Hoohash v2 CPU reference: the main_test.c vectors run
 * through the upstream implementation (github.com/TMKCodes/hoohash, branch
 * HoohashV2, 56f9e9e, gcc -ffp-contract=off). The GPU checks compare against
 * this CPU code, so it must itself match upstream; a build that contracts
 * FP64 multiply-adds into FMA, for example, would not.
 */
static int benchmark_check_v2_reference(void)
{
  static const struct
  {
    uint8_t prev[DOMAIN_HASH_SIZE];
    int64_t timestamp;
    uint64_t nonce;
    const char *want;
  } vec[2] = {
      {{0xa4, 0x9d, 0xbc, 0x7d, 0x44, 0xae, 0x83, 0x25, 0x38, 0x23, 0x59, 0x2f, 0xd3, 0x88, 0xf2, 0x19,
        0xf3, 0xcb, 0x83, 0x63, 0x9d, 0x54, 0xc9, 0xe4, 0xc3, 0x15, 0x4d, 0xb3, 0x6f, 0x2b, 0x51, 0x57},
       1725374568455LL, 7598630810654817703ULL, "e2b07c2039747d4b4cf8a563194ca6314b1427b58bc5c65ebce3640e4583762e"},
      {{0xb7, 0xc8, 0xf4, 0x3d, 0x8a, 0x99, 0xae, 0xcd, 0xd3, 0x79, 0x12, 0xc9, 0xad, 0x4f, 0x2e, 0x51,
        0xc8, 0x00, 0x9f, 0x7c, 0xe1, 0xcd, 0xf6, 0xe3, 0xbe, 0x27, 0x67, 0x97, 0x2c, 0xc6, 0x8a, 0x1c},
       1725374568234LL, 14449448288038978941ULL, "c5ae58dc6c4a0c0cefd2efef60babb2f7e1d97867a4efa997c7591b25cec10f9"},
  };
  static State s;
  for (int v = 0; v < 2; v++)
  {
    uint8_t out[DOMAIN_HASH_SIZE];
    char hex[DOMAIN_HASH_SIZE * 2 + 1];
    memcpy(s.PrevHeader, vec[v].prev, DOMAIN_HASH_SIZE);
    s.Timestamp = vec[v].timestamp;
    s.Nonce = vec[v].nonce;
    generateHoohashMatrix(s.PrevHeader, s.mat);
    CalculateProofOfWorkValueV2(&s, out);
    encode_hex_into(out, DOMAIN_HASH_SIZE, hex, sizeof(hex));
    if (strcmp(hex, vec[v].want) != 0)
    {
      printf("  [FAIL] CPU Hoohash v2 reference: test vector %d gives %s, upstream %s.\n"
             "         Was src/hoohash_v2.c compiled with FMA contraction or x87 FP64?\n",
             v + 1, hex, vec[v].want);
      return 0;
    }
  }
  printf("  [ OK ] CPU Hoohash v2 reference matches the upstream test vectors\n");
  return 1;
}

int run_hoohash_benchmark(StratumContext *ctx, int seconds, const char *json_path)
{
  if (seconds < 1)
    seconds = 1;
  ctx->running = true;
  const char *algo = ctx->config->algorithm;
  printf("\n%s benchmark: %d s per device (+%.1f s warm-up on GPUs), offline synthetic job.\n",
         algorithm_is_pepepow(algo) ? "PEPEPOW" : (algorithm_is_hoohash_v2(algo) ? "Hoohash v2" : "Hoohash"), seconds,
         benchmark_warmup_ms(seconds) / 1000.0);
  printf("Each GPU is first checked against the CPU reference implementation.\n\n");
  if (algorithm_is_hoohash_v2(algo) && !benchmark_check_v2_reference())
    return 1;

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

/* ------------------------------------------------------------------------- */
/* OpenCL Hoohash auto-tuner (--gpu-autotune)                                 */
/* ------------------------------------------------------------------------- */
/*
 * The kernel's best settings depend on the GPU (LDS size, register file, wave
 * size, fp64 rate, compute units) and were measured on one card. For each new
 * GPU model, driver and kernel, the tuner builds variants, checks each against
 * the CPU reference, times them on the synthetic benchmark job and keeps the
 * fastest, which then passes the full benchmark verification. The result is
 * cached (--gpu-tune-file), so later starts only rebuild and quick-check it.
 *
 * Searched (each value is exact, see the list in Hoohash.cl):
 *   1. work-group path size HOOHASH_WG_MAX (and, on AMD, the VGPR cap 64),
 *      plus the per-work-item path (HOOHASH_WG_PATH=0);
 *   2. on AMD, VGPR caps 0 and 80 for the two best sizes;
 *   3. NL_BATCH_WG for the three best builds (a kernel argument: no rebuild);
 *   4. on AMD, the VGPR cap of the best build in steps of 8.
 * Macros defined in --opencl-build-options are never changed. The winner must
 * beat the untuned default by TUNE_MIN_GAIN in an interleaved re-measurement,
 * otherwise the default stays (noise must not move settings).
 */

#define TUNE_MAX_CANDS 20
#define TUNE_MEASURE_MS 1000.0
#define TUNE_CONFIRM_MS 1500.0
#define TUNE_CONFIRM_ROUNDS 3
#define TUNE_LAUNCH_MS 40.0
#define TUNE_MIN_GAIN 0.01
#define TUNE_QUICK_SINGLE 32
#define TUNE_LDS_BYTES(n) (58u * (cl_ulong)(n) + 9u * (((cl_ulong)(n) + 3u) / 4u) + 64u + 256u) /* hoohash_nl_queue + compiler margin, as the host */
#define TUNE_LDS_BYTES_R4(n) (62u * (cl_ulong)(n) + 64u + 256u) /* hoohash_nl_queue4 (HOOHASH_R4) */

typedef struct
{
  char opts[192];   /* -D options added by the tuner ("" = host defaults) */
  char label[48];
  size_t wg;        /* HOOHASH_WG_MAX of this build */
  int vgpr;         /* HOOHASH_MAX_VGPR, -1 = not set by the tuner */
  int fallback;     /* HOOHASH_WG_PATH=0 */
  cl_program program;
  cl_kernel kernel;
  size_t local, wg_limit, max_global;
  cl_uint num_args;
  uint64_t global;  /* launch size found while measuring */
  unsigned batch;   /* NL_BATCH_WG argument of the best rate (0 = compiled default) */
  double rate;      /* best H/s, 0 = not usable */
  int failed;
} TuneCand;

/* The kernel being tuned (set per call): Pepepow_hash, HoohashV2_hash or Hoohash_hash. */
static int tune_pepepow, tune_v2;
#define TUNE_KERNEL (tune_pepepow ? "Pepepow_hash" : (tune_v2 ? "HoohashV2_hash" : "Hoohash_hash"))
#define TUNE_ALGO (tune_pepepow ? "PEPEPOW" : (tune_v2 ? "Hoohash v2" : "Hoohash"))

static void tune_take(OpenCLResources *r, TuneCand *c)
{
  c->program = r->program;
  c->kernel = r->kernel;
  c->local = r->max_work_group_size;
  c->wg_limit = r->wg_limit;
  c->max_global = r->max_global_work_size;
  c->num_args = r->kernel_num_args;
  r->program = NULL;
  r->kernel = NULL;
}

/* Makes c the device's kernel (c keeps ownership until the tuner ends). */
static void tune_put(OpenCLResources *r, const TuneCand *c, unsigned batch)
{
  r->program = c->program;
  r->kernel = c->kernel;
  r->max_work_group_size = c->local;
  r->wg_limit = c->wg_limit;
  r->max_global_work_size = c->max_global;
  r->kernel_num_args = c->num_args;
  r->nl_batch_wg = batch;
  snprintf(r->tune_options, sizeof(r->tune_options), "%s", c->opts);
}

static void tune_release(TuneCand *c)
{
  if (c->kernel)
    clReleaseKernel(c->kernel);
  if (c->program)
    clReleaseProgram(c->program);
  c->kernel = NULL;
  c->program = NULL;
}

static void tune_set(TuneCand *c, size_t wg, int vgpr, int fallback)
{
  int len = 0;
  memset(c, 0, sizeof(*c));
  c->wg = wg;
  c->vgpr = vgpr;
  c->fallback = fallback;
  if (fallback)
    len += snprintf(c->opts + len, sizeof(c->opts) - len, "-DHOOHASH_WG_PATH=0");
  else
    len += snprintf(c->opts + len, sizeof(c->opts) - len, "-DHOOHASH_WG_MAX=%zu", wg);
  if (vgpr >= 0)
    snprintf(c->opts + len, sizeof(c->opts) - len, " -DHOOHASH_MAX_VGPR=%d", vgpr);
  if (fallback)
    snprintf(c->label, sizeof(c->label), "per-work-item path");
  else if (vgpr >= 0)
    snprintf(c->label, sizeof(c->label), "%zu items, %d VGPRs", wg, vgpr);
  else
    snprintf(c->label, sizeof(c->label), "%zu items", wg);
}

static TuneCand *tune_find(TuneCand *c, int n, size_t wg, int vgpr, int fallback)
{
  for (int i = 0; i < n; i++)
    if (c[i].fallback == fallback && (fallback || c[i].wg == wg) && c[i].vgpr == vgpr)
      return &c[i];
  return NULL;
}

static int tune_build(StratumContext *ctx, OpenCLResources *r, TuneCand *c)
{
  const char *required_extensions[] = {"cl_khr_fp64"};
  r->program = NULL; /* owned by other candidates */
  r->kernel = NULL;
  snprintf(r->tune_options, sizeof(r->tune_options), "%s", c->opts);
  r->quiet_build = 1;
  cl_int err = compile_opencl_kernel_from_xxd_header(ctx, r, hoohash_cl_source, hoohash_cl_source_len, TUNE_KERNEL,
                                                     required_extensions, 1);
  r->quiet_build = 0;
  if (err != CL_SUCCESS)
  {
    r->program = NULL;
    r->kernel = NULL;
    return 0;
  }
  tune_take(r, c);
  return 1;
}

/* Batch checks on two jobs, ~33 lane positions of a full work-group and a few single nonces. */
static int tune_verify_quick(OpenCLResources *r, TuneCand *c, char *error, size_t error_size)
{
  tune_put(r, c, 0);
  BenchDevice d = {r, c->local, NULL, TUNE_QUICK_SINGLE, tune_pepepow, tune_v2, r->hoohash_fast};
  BenchResult res;
  memset(&res, 0, sizeof(res));
  snprintf(res.name, sizeof(res.name), "%s (%s)", r->device_name, c->label);
  BenchJob state;
  uint8_t easy[DOMAIN_HASH_SIZE], hash[DOMAIN_HASH_SIZE];
  memset(easy, 0xFF, sizeof(easy));
  uint64_t items = 0, nonce = 0;
  int ok = 1;
  for (int job = 0; job < 2 && ok; job++)
  {
    benchmark_make_job(&state, job, d.pepepow);
    for (int k = 0; k < 2 && ok; k++)
    {
      uint64_t start = bench_start(&d, bench_verify_starts[job * 2 + k]);
      int err = bench_launch(&d, &state, easy, start, d.cl_local * 4, &items, &nonce, hash);
      if (err != 0)
      {
        snprintf(res.error, sizeof(res.error), "kernel launch failed: %d", err);
        ok = 0;
      }
      else
        ok = bench_check(&d, "batch check", &state, easy, start, items, nonce, hash, &res);
    }
  }
  if (ok)
    ok = bench_verify_lanes(&d, 1, bench_verify_starts[3] + 0x200000ULL, d.cl_local >= 32 ? d.cl_local / 32 : 1, &res);
  if (ok)
    ok = benchmark_verify_each(&d, &res);
  c->local = d.cl_local;
  if (!ok)
    snprintf(error, error_size, "%s", res.error);
  return ok;
}

/* Median per-launch H/s over about `ms`, after sizing launches to TUNE_LAUNCH_MS. */
static double tune_measure(OpenCLResources *r, TuneCand *c, unsigned batch, double ms, uint64_t *nonce_pos)
{
  tune_put(r, c, batch);
  BenchDevice d = {r, c->local, NULL, 0, tune_pepepow, tune_v2};
  BenchJob state;
  benchmark_make_job(&state, 0, d.pepepow);
  uint8_t none[DOMAIN_HASH_SIZE], hash[DOMAIN_HASH_SIZE];
  memset(none, 0, sizeof(none));
  uint64_t items = 0, found = 0;
  if (c->global == 0)
    c->global = c->max_global > 0 ? c->max_global : c->local * 64;
  static double rates[1024];
  int n = 0, warmup = 4;
  double begin = 0.0;
  for (;;)
  {
    double t0 = mining_now_ms();
    if (bench_launch(&d, &state, none, *nonce_pos, c->global, &items, &found, hash) != 0)
      return 0.0;
    double dt = mining_now_ms() - t0;
    *nonce_pos += items;
    if (warmup > 0)
    {
      double scale = dt > 0.0 ? TUNE_LAUNCH_MS / dt : 16.0;
      scale = scale > 16.0 ? 16.0 : (scale < 1.0 / 16.0 ? 1.0 / 16.0 : scale);
      uint64_t g = (uint64_t)((double)items * scale) / d.cl_local * d.cl_local;
      if (g < d.cl_local)
        g = d.cl_local;
      if (g > GPU_MAX_WORK_ITEMS)
        g = GPU_MAX_WORK_ITEMS / d.cl_local * d.cl_local;
      c->global = g;
      if (--warmup == 0)
        begin = mining_now_ms();
      continue;
    }
    if (dt > 0.0)
      rates[n++] = (double)items * 1000.0 / dt;
    if (n == (int)(sizeof(rates) / sizeof(rates[0])) || mining_now_ms() - begin >= ms)
      break;
  }
  c->local = d.cl_local;
  if (n == 0)
    return 0.0;
  for (int i = 1; i < n; i++) /* insertion sort: n is small */
  {
    double x = rates[i];
    int j = i - 1;
    while (j >= 0 && rates[j] > x)
    {
      rates[j + 1] = rates[j];
      j--;
    }
    rates[j + 1] = x;
  }
  return n % 2 ? rates[n / 2] : (rates[n / 2 - 1] + rates[n / 2]) / 2.0;
}

/* Build (if needed), quick-check and measure one candidate. */
static int tune_eval(StratumContext *ctx, OpenCLResources *r, TuneCand *c, unsigned batch, uint64_t *nonce_pos)
{
  char error[512];
  if (!c->kernel && !tune_build(ctx, r, c))
  {
    printf("  %-26s build failed (skipped)\n", c->label);
    c->failed = 1;
    return 0;
  }
  if (!tune_verify_quick(r, c, error, sizeof(error)))
  {
    printf("  %-26s FAILED the CPU check, never used: %s\n", c->label, error);
    tune_release(c);
    c->failed = 1;
    return 0;
  }
  c->rate = tune_measure(r, c, batch, TUNE_MEASURE_MS, nonce_pos);
  c->batch = batch;
  if (c->rate <= 0.0)
  {
    printf("  %-26s launch failed while measuring (skipped)\n", c->label);
    tune_release(c);
    c->failed = 1;
    return 0;
  }
  if (batch)
    printf("  %-26s %8.2f MH/s  (NL_BATCH_WG %u)\n", c->label, c->rate / 1e6, batch);
  else
    printf("  %-26s %8.2f MH/s\n", c->label, c->rate / 1e6);
  fflush(stdout);
  return 1;
}

/* Index of the best usable candidate not in `skip` (and not the per-work-item
 * path when no_fallback), or -1. */
static int tune_best(const TuneCand *c, int n, const int *skip, int no_fallback)
{
  int best = -1;
  for (int i = 0; i < n; i++)
  {
    if (c[i].failed || c[i].rate <= 0.0 || (skip && skip[i]) || (no_fallback && c[i].fallback))
      continue;
    if (best < 0 || c[i].rate > c[best].rate)
      best = i;
  }
  return best;
}

static unsigned tune_start_batch(size_t wg, int r4)
{
  /* Measured on RDNA2: 13 at 1024 items, 16 at 256 (four-row path: 12 at
   * 1024); in between a guess the search corrects. */
  if (r4)
    return wg >= 1024 ? 12 : (wg >= 512 ? 13 : 14);
  return wg >= 1024 ? 13 : (wg >= 768 ? 14 : (wg >= 512 ? 15 : 16));
}

static uint64_t tune_fnv(uint64_t h, const void *data, size_t len)
{
  const unsigned char *p = (const unsigned char *)data;
  for (size_t i = 0; i < len; i++)
  {
    h ^= p[i];
    h *= 0x100000001B3ULL;
  }
  return h;
}

static json_object *tune_cache_read(const char *path)
{
  FILE *f = fopen(path, "rb");
  if (!f)
    return NULL;
  fclose(f);
  json_object *root = json_object_from_file(path);
  if (root && !json_object_is_type(root, json_type_object))
  {
    json_object_put(root);
    root = NULL;
  }
  if (!root)
    fprintf(stderr, "Auto-tuner: %s is not valid JSON; it will be rewritten.\n", path);
  return root;
}

static int tune_cache_lookup(const char *path, const char *key, char *opts, size_t opts_size, unsigned *batch,
                             double *rate)
{
  json_object *root = tune_cache_read(path), *entries, *e, *v;
  int found = 0;
  if (root && json_object_object_get_ex(root, "entries", &entries) &&
      json_object_object_get_ex(entries, key, &e) && json_object_object_get_ex(e, "options", &v))
  {
    snprintf(opts, opts_size, "%s", json_object_get_string(v));
    *batch = json_object_object_get_ex(e, "nl_batch_wg", &v) ? (unsigned)json_object_get_int(v) : 0;
    *rate = json_object_object_get_ex(e, "hashrate", &v) ? json_object_get_double(v) : 0.0;
    found = 1;
  }
  if (root)
    json_object_put(root);
  return found;
}

static void tune_cache_store(const char *path, const char *key, OpenCLResources *r, const char *vendor,
                             const char *driver, cl_uint cus, const char *opts, unsigned batch, double rate,
                             double default_rate)
{
  json_object *root = tune_cache_read(path), *entries;
  if (!root)
    root = json_object_new_object();
  if (!json_object_object_get_ex(root, "entries", &entries))
  {
    entries = json_object_new_object();
    json_object_object_add(root, "entries", entries);
  }
  json_object_object_add(root, "version", json_object_new_int(1));
  char when[32];
  time_t now = time(NULL);
  strftime(when, sizeof(when), "%Y-%m-%dT%H:%M:%S", localtime(&now));
  json_object *e = json_object_new_object();
  json_object_object_add(e, "kernel", json_object_new_string(TUNE_KERNEL));
  json_object_object_add(e, "device", json_object_new_string(r->device_name));
  json_object_object_add(e, "vendor", json_object_new_string(vendor));
  json_object_object_add(e, "driver", json_object_new_string(driver));
  json_object_object_add(e, "compute_units", json_object_new_int((int)cus));
  json_object_object_add(e, "options", json_object_new_string(opts));
  json_object_object_add(e, "nl_batch_wg", json_object_new_int((int)batch));
  json_object_object_add(e, "hashrate", json_object_new_double(rate));
  json_object_object_add(e, "default_hashrate", json_object_new_double(default_rate));
  json_object_object_add(e, "tuned", json_object_new_string(when));
  json_object_object_add(entries, key, e);
  if (json_object_to_file_ext(path, root, JSON_C_TO_STRING_PRETTY) != 0)
    fprintf(stderr, "Auto-tuner: could not write %s; the GPU will be tuned again at the next start "
                    "(use --gpu-tune-file).\n", path);
  json_object_put(root);
}

/* Settings already tuned in this run, so identical GPUs reuse them. */
static char tune_done_keys[64][17];
static int tune_done_count;

void opencl_autotune_hoohash(StratumContext *ctx, OpenCLResources *r, const char *exe_dir)
{
  struct HoominerConfig *cfg = ctx->config;
  if (cfg->gpu_autotune == GPU_AUTOTUNE_OFF || !r->kernel)
    return;
  tune_pepepow = algorithm_is_pepepow(cfg->algorithm);
  tune_v2 = algorithm_is_hoohash_v2(cfg->algorithm);
  if (r->kernel_num_args <= (tune_pepepow ? 7u : 8u))
  {
    printf("Auto-tuner: this kernel has no NL_BATCH_WG argument (an older .cl file?); %s keeps its settings.\n",
           r->device_name);
    return;
  }

  /* What the user fixed in --opencl-build-options stays as it is. */
  const char *user = cfg->build_options ? cfg->build_options : "";
  long v;
  const int fix_wg = opencl_build_option_define(user, "HOOHASH_WG_MAX", &v) ||
                     opencl_build_option_define(user, "HOOHASH_WG_LIMIT", &v);
  const int fix_vgpr = opencl_build_option_define(user, "HOOHASH_MAX_VGPR", &v);
  const int fix_path = opencl_build_option_define(user, "HOOHASH_WG_PATH", &v);
  const int fix_batch = opencl_build_option_define(user, "NL_BATCH_WG", &v);

  char vendor[128] = {0}, driver[128] = {0};
  cl_uint cus = 0;
  cl_ulong lds = 0;
  size_t dev_max_wg = 0;
  clGetDeviceInfo(r->device, CL_DEVICE_VENDOR, sizeof(vendor) - 1, vendor, NULL);
  clGetDeviceInfo(r->device, CL_DRIVER_VERSION, sizeof(driver) - 1, driver, NULL);
  clGetDeviceInfo(r->device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cus), &cus, NULL);
  clGetDeviceInfo(r->device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lds), &lds, NULL);
  clGetDeviceInfo(r->device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(dev_max_wg), &dev_max_wg, NULL);
  /* AMD's compiler gets the kernel attributes (VGPR cap, work-group size
   * above the device's reported maximum). */
  const int amd = strstr(vendor, "Advanced Micro Devices") != NULL || strstr(vendor, "AMD") != NULL;
  int rdna;
  if (opencl_build_option_define(user, "HOOHASH_RDNA", &v))
    rdna = v != 0;
  else
    rdna = strncmp(r->device_name, "gfx1", 4) == 0 && strlen(r->device_name) >= 7;
  if (fix_wg && fix_path && fix_batch && (fix_vgpr || !amd))
    return; /* nothing left to tune */

  /* Cache key: anything that can change the best settings or their validity. */
  char key[17];
  {
    uint64_t h = 0xCBF29CE484222325ULL;
    h = tune_fnv(h, vendor, strlen(vendor) + 1);
    h = tune_fnv(h, r->device_name, strlen(r->device_name) + 1);
    h = tune_fnv(h, driver, strlen(driver) + 1);
    h = tune_fnv(h, &cus, sizeof(cus));
    h = tune_fnv(h, hoohash_cl_source, hoohash_cl_source_len);
    h = tune_fnv(h, user, strlen(user) + 1);
    h = tune_fnv(h, TUNE_KERNEL, strlen(TUNE_KERNEL) + 1);
    h = tune_fnv(h, &cfg->opencl_optimization_level, sizeof(cfg->opencl_optimization_level));
    snprintf(key, sizeof(key), "%016" PRIx64, h);
  }
  char path[1100];
  if (cfg->gpu_tune_file)
    snprintf(path, sizeof(path), "%s", cfg->gpu_tune_file);
  else
    snprintf(path, sizeof(path), "%s/hoominer-tune.json", exe_dir ? exe_dir : ".");
  int done_this_run = 0;
  for (int i = 0; i < tune_done_count; i++)
    done_this_run |= strcmp(tune_done_keys[i], key) == 0;

  TuneCand c[TUNE_MAX_CANDS];
  int nc = 0;
  TuneCand *def = &c[nc++];
  memset(def, 0, sizeof(*def));
  def->wg = r->wg_limit;
  def->vgpr = (amd && !fix_vgpr) ? (rdna ? 64 : 0) : -1;
  snprintf(def->label, sizeof(def->label), "default");
  tune_take(r, def);
  uint64_t nonce_pos = 0x100000000ULL;
  char error[512];

  /* Cached result. */
  if (cfg->gpu_autotune == GPU_AUTOTUNE_AUTO || done_this_run)
  {
    TuneCand *cached = &c[nc];
    unsigned batch = 0;
    double rate = 0.0;
    memset(cached, 0, sizeof(*cached));
    if (tune_cache_lookup(path, key, cached->opts, sizeof(cached->opts), &batch, &rate))
    {
      snprintf(cached->label, sizeof(cached->label), "tuned");
      if (fix_batch)
        batch = 0;
      int ok;
      if (cached->opts[0] == '\0')
      {
        tune_put(r, def, batch); /* default build, maybe another NL_BATCH_WG */
        ok = 1;
      }
      else
      {
        nc++;
        ok = tune_build(ctx, r, cached) && tune_verify_quick(r, cached, error, sizeof(error));
        if (ok)
        {
          tune_put(r, cached, batch);
          tune_release(def);
        }
        else
        {
          if (cached->kernel)
            fprintf(stderr, "Auto-tuner: the saved settings for %s FAILED the CPU check (%s); using the defaults. "
                            "Run with --gpu-autotune force to tune again.\n", r->device_name, error);
          else
            fprintf(stderr, "Auto-tuner: the saved settings for %s did not build; using the defaults.\n", r->device_name);
          tune_release(cached);
          tune_put(r, def, 0);
          r->tune_options[0] = '\0';
          return;
        }
      }
      char batch_text[16];
      snprintf(batch_text, sizeof(batch_text), batch ? "%u" : "default", batch);
      printf("%s kernel for %s: tuned settings from %s: %s, NL_BATCH_WG %s (%.2f MH/s when tuned)\n",
             TUNE_ALGO, r->device_name, path, r->tune_options[0] ? r->tune_options : "default build", batch_text, rate / 1e6);
      return;
    }
  }

  printf("\nAuto-tuning the %s kernel for %s (%s, %u compute units, %llu KB LDS).\n"
         "Once per GPU model, driver and kernel; each build is checked against the CPU first. This takes 1-3 minutes.\n",
         TUNE_ALGO, r->device_name, amd ? (rdna ? "AMD RDNA" : "AMD") : vendor, cus, (unsigned long long)(lds / 1024));
  fflush(stdout);
  const double t_start = mining_now_ms();
  const int r4 = r->hoohash_r4; /* the default build's path; the candidates keep it */
  const unsigned def_batch = fix_batch ? 0 : ((amd && rdna) ? (r4 ? 12 : 13) : 16); /* the kernel's NL_BATCH_WG */

  /* 1. Work-group sizes (and the per-work-item path). */
  tune_eval(ctx, r, def, def_batch, &nonce_pos);
  if (!fix_wg)
  {
    static const size_t sizes[] = {128, 256, 512, 768, 1024};
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]) && nc < TUNE_MAX_CANDS; i++)
    {
      size_t wg = sizes[i];
      if ((amd && wg < 256) || (lds > 0 && (r4 ? TUNE_LDS_BYTES_R4(wg) : TUNE_LDS_BYTES(wg)) > lds) ||
          (!amd && wg > dev_max_wg))
        continue;
      int vgpr = (amd && !fix_vgpr) ? 64 : -1;
      if (tune_find(c, nc, wg, vgpr, 0))
        continue;
      tune_set(&c[nc], wg, vgpr, 0);
      tune_eval(ctx, r, &c[nc], fix_batch ? 0 : tune_start_batch(wg, r4), &nonce_pos);
      nc++;
    }
  }
  if (!fix_path && nc < TUNE_MAX_CANDS)
  {
    tune_set(&c[nc], 0, -1, 1);
    tune_eval(ctx, r, &c[nc], 0, &nonce_pos);
    nc++;
  }

  /* 2. AMD: other VGPR caps for the two best work-group sizes. */
  if (amd && !fix_vgpr)
  {
    int skip[TUNE_MAX_CANDS] = {0};
    for (int round = 0; round < 2; round++)
    {
      int b = tune_best(c, nc, skip, 1);
      if (b < 0)
        break;
      size_t wg = c[b].wg;
      for (int i = 0; i < nc; i++)
        skip[i] |= c[i].wg == wg;
      static const int caps[] = {0, 80};
      for (int k = 0; k < 2 && nc < TUNE_MAX_CANDS; k++)
      {
        if (tune_find(c, nc, wg, caps[k], 0) || (fix_wg && wg != def->wg))
          continue;
        tune_set(&c[nc], wg, caps[k], 0);
        if (fix_wg) /* only the VGPR cap may change */
          snprintf(c[nc].opts, sizeof(c[nc].opts), "-DHOOHASH_MAX_VGPR=%d", caps[k]);
        tune_eval(ctx, r, &c[nc], c[b].batch, &nonce_pos);
        skip[nc] = 1;
        nc++;
      }
    }
  }

  /* 3. NL_BATCH_WG for the three best builds: a runtime argument, no rebuild. */
  if (!fix_batch)
  {
    int skip[TUNE_MAX_CANDS] = {0};
    for (int round = 0; round < 3; round++)
    {
      int b = tune_best(c, nc, skip, 1);
      if (b < 0)
        break;
      skip[b] = 1;
      TuneCand *t = &c[b];
      unsigned char tried[65] = {0};
      if (t->batch <= 64)
        tried[t->batch] = 1;
      for (int step = 2; step >= 1; step--)
      {
        int moved = 1;
        while (moved)
        {
          moved = 0;
          for (int dir = -1; dir <= 1 && !moved; dir += 2)
          {
            int nb = (int)t->batch + dir * step;
            if (nb < 4 || nb > 64 || tried[nb])
              continue;
            tried[nb] = 1;
            double rate = tune_measure(r, t, (unsigned)nb, TUNE_MEASURE_MS, &nonce_pos);
            printf("  %-26s %8.2f MH/s  (NL_BATCH_WG %d)\n", t->label, rate / 1e6, nb);
            if (rate > t->rate)
            {
              t->rate = rate;
              t->batch = (unsigned)nb;
              moved = 1;
            }
          }
        }
      }
    }
  }

  /* 4. AMD: VGPR cap of the best build in steps of 8. */
  if (amd && !fix_vgpr)
  {
    int b = tune_best(c, nc, NULL, 1);
    if (b >= 0 && c[b].vgpr > 0)
    {
      for (int dir = -8; dir <= 8; dir += 16)
      {
        for (int cap = c[b].vgpr + dir; cap >= 40 && cap <= 128 && nc < TUNE_MAX_CANDS; cap += dir)
        {
          if (tune_find(c, nc, c[b].wg, cap, 0))
            break;
          tune_set(&c[nc], c[b].wg, cap, 0);
          if (fix_wg)
            snprintf(c[nc].opts, sizeof(c[nc].opts), "-DHOOHASH_MAX_VGPR=%d", cap);
          int ok = tune_eval(ctx, r, &c[nc], c[b].batch, &nonce_pos);
          nc++;
          if (!ok || c[nc - 1].rate <= c[b].rate)
            break;
          b = nc - 1;
        }
      }
    }
  }

  /* 5. Winner vs the untuned default, interleaved. */
  int w = tune_best(c, nc, NULL, 0);
  TuneCand *win = w >= 0 ? &c[w] : def;
  unsigned win_batch = w >= 0 ? win->batch : 0;
  if (win == def && win_batch == def_batch)
    win_batch = 0; /* same as the compiled default */
  double gain = 0.0, rate_win = 0.0, rate_def = 0.0;
  if (def->kernel && (win != def || win_batch != 0))
  {
    double rw[TUNE_CONFIRM_ROUNDS], rd[TUNE_CONFIRM_ROUNDS];
    for (int i = 0; i < TUNE_CONFIRM_ROUNDS; i++)
    {
      rw[i] = tune_measure(r, win, win_batch, TUNE_CONFIRM_MS, &nonce_pos);
      rd[i] = tune_measure(r, def, 0, TUNE_CONFIRM_MS, &nonce_pos);
    }
    for (int i = 0; i < TUNE_CONFIRM_ROUNDS; i++) /* medians of 3 */
      for (int j = i + 1; j < TUNE_CONFIRM_ROUNDS; j++)
      {
        if (rw[j] < rw[i]) { double x = rw[i]; rw[i] = rw[j]; rw[j] = x; }
        if (rd[j] < rd[i]) { double x = rd[i]; rd[i] = rd[j]; rd[j] = x; }
      }
    rate_win = rw[TUNE_CONFIRM_ROUNDS / 2];
    rate_def = rd[TUNE_CONFIRM_ROUNDS / 2];
    gain = rate_def > 0.0 ? rate_win / rate_def - 1.0 : 1.0;
    if (rate_def > 0.0 && gain < TUNE_MIN_GAIN)
    {
      printf("  best: %s, NL_BATCH_WG %u: %.2f MH/s vs default %.2f MH/s (%+.1f%%, below %.0f%%): keeping the default\n",
             win->label, win_batch, rate_win / 1e6, rate_def / 1e6, gain * 100.0, TUNE_MIN_GAIN * 100.0);
      win = def;
      win_batch = 0;
      rate_win = rate_def;
    }
  }
  else if (def->kernel)
    rate_win = rate_def = tune_measure(r, def, 0, TUNE_CONFIRM_MS, &nonce_pos);

  /* 6. Full verification of the winner (as --benchmark does). */
  tune_put(r, win, win_batch);
  BenchDevice d = {r, r->max_work_group_size, NULL, cfg->benchmark_verify > 0 ? cfg->benchmark_verify : 4096,
                   tune_pepepow, tune_v2, r->hoohash_fast};
  BenchResult res;
  memset(&res, 0, sizeof(res));
  snprintf(res.name, sizeof(res.name), "%s (tuned)", r->device_name);
  int verified = win->kernel ? benchmark_verify(&d, &res) : 0;
  if (!win->kernel)
    snprintf(res.error, sizeof(res.error), "no build passed the quick check");
  r->max_work_group_size = d.cl_local;
  win->local = d.cl_local;
  if (!verified)
  {
    fprintf(stderr, "Auto-tuner: %s FAILED the full CPU check with %s (%s); using the defaults.\n", r->device_name,
            win->label, res.error);
    win = def;
    win_batch = 0;
    tune_put(r, def, 0);
  }
  for (int i = 0; i < nc; i++)
    if (&c[i] != win)
      tune_release(&c[i]);
  if (!r->kernel)
  {
    /* Only if the default build itself was lost (it failed its quick check):
     * rebuild it so the device behaves as without the tuner. */
    fprintf(stderr, "Auto-tuner: no usable build for %s; rebuilding the defaults.\n", r->device_name);
    TuneCand fresh;
    memset(&fresh, 0, sizeof(fresh));
    if (tune_build(ctx, r, &fresh))
      tune_put(r, &fresh, 0);
    return;
  }

  char batch_text[16];
  snprintf(batch_text, sizeof(batch_text), r->nl_batch_wg ? "%u" : "default", r->nl_batch_wg);
  printf("Tuned %s in %.0f s: %s, NL_BATCH_WG %s: %.2f MH/s (default %.2f MH/s, %+.1f%%)\n", r->device_name,
         (mining_now_ms() - t_start) / 1000.0, win == def ? "default build" : win->opts, batch_text, rate_win / 1e6,
         rate_def / 1e6, rate_def > 0.0 ? (rate_win / rate_def - 1.0) * 100.0 : 0.0);
  if (verified)
  {
    tune_cache_store(path, key, r, vendor, driver, cus, r->tune_options, r->nl_batch_wg, rate_win, rate_def);
    if (!done_this_run && tune_done_count < (int)(sizeof(tune_done_keys) / sizeof(tune_done_keys[0])))
      snprintf(tune_done_keys[tune_done_count++], sizeof(tune_done_keys[0]), "%s", key);
  }
  fflush(stdout);
}
