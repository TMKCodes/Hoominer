#ifndef CONFIG_H
#define CONFIG_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#define HOOMINER_VERSION "0.6.0"

#define MAX_STRATUM_URLS 16

#define GPU_AUTOTUNE_OFF 0
#define GPU_AUTOTUNE_AUTO 1
#define GPU_AUTOTUNE_FORCE 2

#define CPU_PRIORITY_NORMAL 0
#define CPU_PRIORITY_BELOW_NORMAL 1
#define CPU_PRIORITY_LOW 2
#define CPU_PRIORITY_IDLE 3

struct StratumConfig
{
  char *pool_ip;
  int pool_port;
  bool ssl_enabled;
};

struct HoominerConfig
{
  struct StratumConfig stratum_urls[MAX_STRATUM_URLS];
  int api_port;
  bool api_enabled;
  char *api_bind;           // --api-bind: listen address for the API (default: all interfaces)
  int stratum_urls_num;
  char *username;           // pool login: --user, plus ".<worker>" when --worker is given
  char *worker_name;        // --worker
  char *full_username;      // allocated "<user>.<worker>", owned by the config
  char *password;
  char *algorithm;
  int opencl_optimization_level;
  int gpu_work_multiplier;
  int gpu_batch_ms; // Target duration of one GPU kernel launch; 0 disables auto-tuning
  bool disable_cpu;
  bool disable_gpu;
  bool disable_opencl;
  bool disable_cuda;
  bool disable_opencl_cache;
  int opencl_reset_interval;
  int cpu_threads;
  char *selected_gpus_str;
  char *build_options;
  bool list_gpus;
  bool benchmark;        // --benchmark: verify GPUs and measure hashrate offline
  int benchmark_seconds; // per device
  char *benchmark_json;  // --benchmark-json: write benchmark results to this file as JSON
  int benchmark_verify;  // --benchmark-verify: nonces checked one by one against the CPU per GPU
  char *opencl_kernel_path; // --opencl-kernel: load the OpenCL kernel source from this file instead of the embedded copy
  int gpu_autotune;         // --gpu-autotune: GPU_AUTOTUNE_OFF / _AUTO (cached) / _FORCE
  bool hoohash_exact;       // --hoohash-exact: GPU Hoohash v1.1.0 in exact FP64 instead of the fast fixed-point step
  char *gpu_tune_file;      // --gpu-tune-file: auto-tuner cache (default: hoominer-tune.json next to the executable)
  int failback_minutes;     // --failback: return to the first pool after this long on a backup (0 = off)
  int cpu_priority;         // --cpu-priority: CPU_PRIORITY_* for the CPU mining threads
  int stats_interval;       // --stats-interval: seconds between console hashrate tables
  // --cpu-intensity / --gpu-intensity: percent of the time the device mines (1-100).
  // Changed at run time through the API (POST /intensity), so read them fresh.
  volatile int cpu_intensity;
  volatile int gpu_intensity;
  bool debug;
  int selected_gpus[256];
  int selected_gpus_num;
};

/*
 * --algorithm values: "hoohash" (default), "hoohashv2" and "pepepow".
 * hoohashv2 is the Hoohash v2 proposal (github.com/TMKCodes/hoohash, branch
 * HoohashV2): the same jobs, stratum messages and nonces as hoohash, another
 * proof of work (CalculateProofOfWorkValueV2 / OpenCL HoohashV2_hash). It has
 * no CUDA kernel, so it mines on OpenCL GPUs and the CPU only.
 */
static inline bool algorithm_is_hoohash_v2(const char *algorithm)
{
  return algorithm && strcmp(algorithm, "hoohashv2") == 0;
}

static inline bool algorithm_is_pepepow(const char *algorithm)
{
  return algorithm && strcmp(algorithm, "pepepow") == 0;
}

/* The algorithm has a CUDA kernel (hoohash and pepepow). */
static inline bool algorithm_has_cuda(const char *algorithm)
{
  return !algorithm_is_hoohash_v2(algorithm);
}

/* OpenCL kernel of the algorithm in Hoohash.cl. */
static inline const char *algorithm_opencl_kernel(const char *algorithm)
{
  if (algorithm_is_pepepow(algorithm))
    return "Pepepow_hash";
  if (algorithm_is_hoohash_v2(algorithm))
    return "HoohashV2_hash";
  return "Hoohash_hash";
}

void parse_args(int argc, char **argv, struct HoominerConfig *config);
int clamp_intensity(int percent);
struct StratumConfig *get_stratum(struct HoominerConfig *config, int current_index);
void show_config(char **argv);

#endif