#ifndef CONFIG_H
#define CONFIG_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

#define MAX_STRATUM_URLS 16

#define GPU_AUTOTUNE_OFF 0
#define GPU_AUTOTUNE_AUTO 1
#define GPU_AUTOTUNE_FORCE 2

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
  int stratum_urls_num;
  char *username;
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
  char *gpu_tune_file;      // --gpu-tune-file: auto-tuner cache (default: hoominer-tune.json next to the executable)
  bool debug;
  int selected_gpus[256];
  int selected_gpus_num;
};

void parse_args(int argc, char **argv, struct HoominerConfig *config);
struct StratumConfig *get_stratum(struct HoominerConfig *config, int current_index);
void show_config(char **argv);

#endif