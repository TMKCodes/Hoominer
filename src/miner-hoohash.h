#ifndef MINER_HOOHASH_H
#define MINER_HOOHASH_H
#include <json-c/json.h>
#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#else
#include <windows.h>
#endif
#ifndef _WIN32
#include <sys/socket.h>
#else
#include <winsock2.h>
#include <ws2tcpip.h>
#endif
#include <signal.h>
#ifdef _WIN32
#ifndef __LITTLE_ENDIAN
#define __LITTLE_ENDIAN 1234
#endif
#ifndef __BIG_ENDIAN
#define __BIG_ENDIAN 4321
#endif
#ifndef __BYTE_ORDER
#define __BYTE_ORDER __LITTLE_ENDIAN
#endif
#else
#include <endian.h>
#endif
#include <time.h>
#include "stratum.h"
#include "target.h"
#include "cuda-host.h"
#include "opencl-host.h"
#include "reporting.h"
#include "../algorithms/hoohash/hoohash.h"

typedef struct StratumContext StratumContext;
typedef struct OpenCLResources OpenCLResources;
typedef struct MiningState MiningState;
typedef struct MiningJob MiningJob;
typedef struct MiningThread MiningThread;
typedef struct DeviceThread DeviceThread;
typedef struct QueuedJob QueuedJob;
typedef struct QueuedSolution QueuedSolution;
typedef struct SolutionQueue SolutionQueue;
typedef struct JobQueue JobQueue;

#define JOB_MAX_AGE 250
#define BATCH_SIZE 1000
#define JOB_FREQUENCY_FACTOR 2
#define JOB_QUEUE_SIZE 4
#define CLAIMED_JOBS 64
#define SOLUTION_QUEUE_SIZE 16

struct QueuedJob
{
  char *job_id;
  uint8_t header[DOMAIN_HASH_SIZE];
  uint8_t pepepow_header[80];   /* BE-encoded 80-byte endiandata template (nonce zeroed) */
  uint8_t ntime[4];             /* ntime bytes for PEPEPOW submission */
  uint8_t extranonce2[16];      /* extranonce2 bytes used when building this job */
  int     extranonce2_len;      /* length of extranonce2 in bytes */
  uint8_t block_target[DOMAIN_HASH_SIZE]; /* PEPEPOW: network target from nbits (big-endian) */
  long long timestamp;
  double matrix[64][64];
  volatile int running;
  volatile int completed;
};

struct JobQueue
{
  QueuedJob jobs[JOB_QUEUE_SIZE];
  int head, tail;
  pthread_mutex_t queue_mutex;
  pthread_cond_t queue_cond;
};

struct QueuedSolution
{
  char *worker;
  char *job_id;
  uint64_t nonce;
  uint8_t hash[DOMAIN_HASH_SIZE];
};

struct SolutionQueue
{
  QueuedSolution solutions[SOLUTION_QUEUE_SIZE];
  int head, tail;
  pthread_mutex_t queue_mutex;
  pthread_cond_t queue_cond;
  int sockfd;
};

struct DeviceThread
{
  StratumContext *ctx;
  OpenCLResources *res;
  cl_ulong nonce_base;
  cl_ulong nonce_mask;
  cl_ulong global_size;
  cl_ulong local_size;
  cl_uint index;
  State *state;
  char *current_job_id;
};

struct MiningJob
{
  char *job_id;
  uint8_t header[DOMAIN_HASH_SIZE];
  long long timestamp;
  double matrix[64][64];
  volatile int running;
  int thread_index;
};

struct MiningState
{
  int num_cpu_threads;
  int num_opencl_threads;
  int num_cuda_threads;
  uint8_t *global_target;
  /* Pool difficulty from mining.set_difficulty after the algorithm's divisor
   * (PEPEPOW: / 65536). PEPEPOW builds its share target per job from this and
   * the job's nbits; read under target_mutex. */
  double share_difficulty;
  char *extranonce;           /* extranonce1 hex string (owned memory) */
  int extranonce2_size;       /* extranonce2 size in bytes (from subscribe response) */
  uint8_t current_en2[16];   /* current extranonce2 value, incremented per job */
  MiningJob *job;
  pthread_mutex_t job_mutex;
  pthread_t *mining_cpu_threads;
  pthread_t *mining_opencl_threads;
  pthread_t *mining_cuda_threads;
  pthread_mutex_t target_mutex;
  JobQueue job_queue;
  int new_job_available;
  /* Bumped (under queue_mutex / target_mutex) whenever a new job or a new
   * difficulty arrives. Mining threads poll these instead of taking locks on
   * every hash. */
  volatile unsigned int job_generation;
  volatile unsigned int target_generation;
  /* Jobs that already had their one submission (hashes of the IDs, a ring) and
   * the current generation once its job is among them. Under queue_mutex. */
  uint64_t claimed_jobs[CLAIMED_JOBS];
  unsigned int claimed_count;
  volatile unsigned int claimed_generation;
  double last_job_ms;              /* when the newest job arrived */
  volatile double job_interval_ms; /* moving average of the time between jobs */
  /* Random per-process offset so separate rigs on the same pool scan
   * different nonce ranges when the pool assigns no extranonce. */
  uint64_t nonce_session_base;
};

struct MiningThread
{
  int threadIndex;
  StratumContext *ctx;
};

MiningState *init_mining_state();
void uint64_to_little_endian(uint64_t value, uint8_t *buffer);
uint64_t little_endian_to_uint64(const uint8_t *buffer);
void smallJobHeader(const uint64_t *ids, uint8_t *headerData);
int hex_to_bytes(const char *hex, uint8_t *bytes, size_t len);
void print_hex(const char *label, const uint8_t *data, size_t len);
int submit_mining_solution(const char *worker, const char *job_id, uint64_t nonce, uint8_t *hash, MiningState *ms, StratumContext *ctx, int reporting_index, unsigned int job_gen);
void *mining_cpu_thread(void *arg);
void *mining_opencl_thread(void *arg);
void *mining_cuda_thread(void *arg);
int start_mining_threads(StratumContext *ctx, MiningState *ms);

/* Shared helpers for mining threads. */
double mining_now_ms(void);
/* Duty-cycle throttle state for --cpu-intensity / --gpu-intensity, one per mining thread. */
typedef struct
{
  double slice_start; /* when the current slice of work began */
  double debt_ms;     /* idle time still owed (negative: overslept) */
} MiningThrottle;
/* Start a fresh slice, e.g. when work resumes after waiting for a job. */
void mining_throttle_restart(MiningThrottle *t);
/* Call after work; once at least min_slice_ms of work has built up, idle so the
 * thread works `percent` of the time. No-op at 100. */
void mining_throttle_step(StratumContext *ctx, MiningThrottle *t, int percent, double min_slice_ms);
int mining_snapshot_target(MiningState *ms, uint8_t out[DOMAIN_HASH_SIZE], unsigned int *generation);
/* A device's private nonce slice: nonces base .. base + size - 1. */
typedef struct
{
  uint64_t base;
  uint64_t size;  /* > 0 */
  uint64_t start; /* offset to begin scanning at */
} NonceRegion;
NonceRegion mining_nonce_region(StratumContext *ctx, int slot);
NonceRegion mining_nonce_region32(StratumContext *ctx, int slot);
int mining_nonce_follow(NonceRegion *current, int *have_region, uint64_t *pos,
                        NonceRegion fresh, uint64_t first_offset);
uint64_t mining_nonce_take(const NonceRegion *region, uint64_t *pos, uint64_t count);
uint64_t mining_autotune_batch(uint64_t current, uint64_t granularity, uint64_t max_size,
                               double elapsed_ms, double target_ms);
/* What a GPU thread has learned about its launches: work items per ms, and the
 * time a launch takes on top of that. Starts zeroed. */
typedef struct
{
  double rate;
  double fixed_ms;
} LaunchModel;
uint64_t mining_next_batch(StratumContext *ctx, LaunchModel *model, const uint8_t target[DOMAIN_HASH_SIZE],
                           uint64_t launched, uint64_t granularity, uint64_t max_size, double launch_ms);
/* One submission per job (see mining_claim_job). */
void mining_job_arrived(MiningState *ms);
int mining_claim_job(MiningState *ms, const char *job_id, unsigned int job_gen);
int mining_job_open(const MiningState *ms, unsigned int job_gen);
void mining_wait_next_job(StratumContext *ctx, unsigned int job_gen);
void process_stratum_message(json_object *message, StratumContext *ctx, MiningState *ms);

/* Offline benchmark (--algorithm hoohash or pepepow): verifies every GPU against the CPU reference and
 * measures hashrate per device. When json_path is set, the results are also
 * written there as JSON (see tools/bench.py). Returns 0 when all devices verified. */
int run_hoohash_benchmark(StratumContext *ctx, int seconds, const char *json_path);

/* OpenCL auto-tuner (--gpu-autotune) for Hoohash_hash or Pepepow_hash (per
 * --algorithm; both share the matrix step). Call after the device's
 * kernel is built with the default settings. Picks the fastest
 * verified kernel settings for the device (or reuses the cached result) and
 * leaves the device built with them. The device keeps the default build if
 * tuning is off, not possible or fails. */
void opencl_autotune_hoohash(StratumContext *ctx, OpenCLResources *resource, const char *exe_dir);

#endif