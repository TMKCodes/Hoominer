#include "config.h"

int clamp_intensity(int percent)
{
  return percent < 1 ? 1 : percent > 100 ? 100 : percent;
}

static int parse_cpu_priority(const char *value)
{
  if (!strcmp(value, "normal") || !strcmp(value, "0"))
    return CPU_PRIORITY_NORMAL;
  if (!strcmp(value, "below-normal") || !strcmp(value, "1"))
    return CPU_PRIORITY_BELOW_NORMAL;
  if (!strcmp(value, "low") || !strcmp(value, "2"))
    return CPU_PRIORITY_LOW;
  if (!strcmp(value, "idle") || !strcmp(value, "3"))
    return CPU_PRIORITY_IDLE;
  fprintf(stderr, "--cpu-priority: expected normal, below-normal, low or idle, got '%s'\n", value);
  exit(1);
}

void parse_args(int argc, char **argv, struct HoominerConfig *config)
{
  // Validate input parameters
  if (!config || !argv)
  {
    fprintf(stderr, "Invalid parameters passed to parse_args\n");
    exit(1);
  }

  config->disable_cpu = false;
  config->disable_gpu = false;
  config->disable_opencl = false;
  config->disable_cuda = false;
  config->disable_opencl_cache = false;
  config->opencl_reset_interval = 0;
  config->list_gpus = false;
  config->benchmark = false;
  config->benchmark_seconds = 20;
  config->benchmark_json = NULL;
  config->benchmark_verify = 4096;
  config->opencl_kernel_path = NULL;
  config->gpu_autotune = GPU_AUTOTUNE_AUTO;
  config->gpu_tune_file = NULL;
  config->hoohash_exact = false;
  config->cpu_threads = 0;
  config->debug = false;
  config->opencl_optimization_level = 2;
  config->gpu_work_multiplier = 1;
  config->gpu_batch_ms = 50;
  config->selected_gpus_num = 0;
  config->build_options = NULL;
  config->stratum_urls_num = 0;
  config->api_port = 8042;
  config->api_enabled = true;
  config->api_bind = NULL;
  config->worker_name = NULL;
  config->full_username = NULL;
  config->failback_minutes = 0;
  config->cpu_priority = CPU_PRIORITY_NORMAL;
  config->stats_interval = 10;
  config->cpu_intensity = 100;
  config->gpu_intensity = 100;
  bool gpus_selected = false;

  for (int i = 1; i < argc; i++)
  {
    // Safety check for null arguments
    if (!argv[i])
    {
      fprintf(stderr, "Null argument at position %d\n", i);
      continue;
    }

    if (!strcmp(argv[i], "--user") && i + 1 < argc)
      config->username = argv[++i];
    else if ((!strcmp(argv[i], "--pass") || !strcmp(argv[i], "--password")) && i + 1 < argc)
      config->password = argv[++i];
    else if (!strcmp(argv[i], "--algorithm") && i + 1 < argc)
      config->algorithm = argv[++i];
    else if (!strcmp(argv[i], "--opencl-o") && i + 1 < argc)
      config->opencl_optimization_level = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gpu-work-multiplier") && i + 1 < argc)
      config->gpu_work_multiplier = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gpu-batch-ms") && i + 1 < argc)
      config->gpu_batch_ms = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--disable-cpu"))
      config->disable_cpu = true;
    else if (!strcmp(argv[i], "--disable-gpu"))
      config->disable_gpu = true;
    else if (!strcmp(argv[i], "--disable-opencl"))
      config->disable_opencl = true;
    else if (!strcmp(argv[i], "--disable-opencl-cache"))
      config->disable_opencl_cache = true;
    else if (!strcmp(argv[i], "--opencl-reset-interval") && i + 1 < argc)
      config->opencl_reset_interval = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--disable-cuda"))
      config->disable_cuda = true;
    else if (!strcmp(argv[i], "--list-gpus"))
      config->list_gpus = true;
    else if (!strcmp(argv[i], "--benchmark"))
    {
      config->benchmark = true;
      if (i + 1 < argc && argv[i + 1][0] >= '0' && argv[i + 1][0] <= '9')
        config->benchmark_seconds = atoi(argv[++i]);
    }
    else if (!strcmp(argv[i], "--benchmark-json") && i + 1 < argc)
      config->benchmark_json = argv[++i];
    else if (!strcmp(argv[i], "--benchmark-verify") && i + 1 < argc)
      config->benchmark_verify = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--opencl-kernel") && i + 1 < argc)
      config->opencl_kernel_path = argv[++i];
    else if (!strcmp(argv[i], "--gpu-autotune") && i + 1 < argc)
    {
      const char *mode = argv[++i];
      if (!strcmp(mode, "off") || !strcmp(mode, "0"))
        config->gpu_autotune = GPU_AUTOTUNE_OFF;
      else if (!strcmp(mode, "auto") || !strcmp(mode, "on") || !strcmp(mode, "1"))
        config->gpu_autotune = GPU_AUTOTUNE_AUTO;
      else if (!strcmp(mode, "force"))
        config->gpu_autotune = GPU_AUTOTUNE_FORCE;
      else
      {
        fprintf(stderr, "--gpu-autotune: expected auto, off or force, got '%s'\n", mode);
        exit(1);
      }
    }
    else if (!strcmp(argv[i], "--hoohash-exact"))
      config->hoohash_exact = true;
    else if (!strcmp(argv[i], "--gpu-tune-file") && i + 1 < argc)
      config->gpu_tune_file = argv[++i];
    else if (!strcmp(argv[i], "--debug"))
      config->debug = true;
    else if (!strcmp(argv[i], "--api-port") && i + 1 < argc)
      config->api_port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--api-disabled"))
      config->api_enabled = false;
    else if (!strcmp(argv[i], "--api-bind") && i + 1 < argc)
      config->api_bind = argv[++i];
    else if (!strcmp(argv[i], "--worker") && i + 1 < argc)
      config->worker_name = argv[++i];
    else if (!strcmp(argv[i], "--failback") && i + 1 < argc)
      config->failback_minutes = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--cpu-priority") && i + 1 < argc)
      config->cpu_priority = parse_cpu_priority(argv[++i]);
    else if (!strcmp(argv[i], "--stats-interval") && i + 1 < argc)
      config->stats_interval = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--cpu-intensity") && i + 1 < argc)
      config->cpu_intensity = clamp_intensity(atoi(argv[++i]));
    else if (!strcmp(argv[i], "--gpu-intensity") && i + 1 < argc)
      config->gpu_intensity = clamp_intensity(atoi(argv[++i]));
    else if (!strcmp(argv[i], "--version") || !strcmp(argv[i], "-V"))
    {
      printf("Hoominer v%s\n", HOOMINER_VERSION);
      exit(0);
    }
    else if (!strcmp(argv[i], "--opencl-build-options") && i + 1 < argc)
    {
      config->build_options = strdup(argv[++i]);
      if (!config->build_options)
      {
        fprintf(stderr, "Memory allocation failed for build options\n");
        exit(1);
      }
      printf("Parsed OpenCL build options: %s\n", config->build_options);
    }
    else if (!strcmp(argv[i], "--cpu-threads") && i + 1 < argc)
      config->cpu_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gpu-ids") && i + 1 < argc)
    {
      config->selected_gpus_str = argv[++i];
      gpus_selected = true;
      printf("Selected GPUs: %s\n", config->selected_gpus_str);
    }
    else if ((!strcmp(argv[i], "--stratum") || !strcmp(argv[i], "--backup-stratum")) && i + 1 < argc)
    {
      i++; // Move to the first URL
      while (i < argc && strncmp(argv[i], "--", 2) != 0 && config->stratum_urls_num < MAX_STRATUM_URLS)
      {
        char *token = argv[i];
        if (config->debug == 1)
          printf("Processing token: %s\n", token); // Debug: Print each token
        struct StratumConfig *stratum = &config->stratum_urls[config->stratum_urls_num];

        if (strncmp(token, "stratum+tcp://", 14) == 0)
        {
          stratum->ssl_enabled = false;
        }
        else if (strncmp(token, "stratum+ssl://", 14) == 0 || strncmp(token, "stratum+tls://", 14) == 0)
        {
          stratum->ssl_enabled = true;
        }
        else
        {
          fprintf(stderr, "Invalid stratum URL format: must start with stratum+tcp://, stratum+ssl://, or stratum+tls://\n");
          exit(1);
        }

        const char *url_part = token + 14;
        char *url = malloc(strlen(url_part) + 1);
        if (!url)
        {
          fprintf(stderr, "Memory allocation failed\n");
          exit(1);
        }
        strcpy(url, url_part);

        if (config->debug == 1)
          printf("Parsed URL part: '%s'\n", url);

        char *colon = strchr(url, ':');
        if (!colon)
        {
          fprintf(stderr, "Stratum URL missing port\n");
          free(url);
          exit(1);
        }
        *colon = '\0';

        char *port_end = NULL;
        long port = strtol(colon + 1, &port_end, 10);
        if (url[0] == '\0' || port_end == colon + 1 || (*port_end != '\0' && *port_end != '/') || port < 1 || port > 65535)
        {
          fprintf(stderr, "Invalid stratum URL '%s': expected stratum+tcp://host:port with a port between 1 and 65535\n", token);
          free(url);
          exit(1);
        }

        stratum->pool_ip = malloc(strlen(url) + 1);
        if (!stratum->pool_ip)
        {
          fprintf(stderr, "Memory allocation failed\n");
          free(url);
          exit(1);
        }
        strcpy(stratum->pool_ip, url);

        stratum->pool_port = (int)port;
        config->stratum_urls_num++;
        free(url);
        i++; // Move to the next argument
      }
      i--; // Step back to process the next flag in the outer loop
    }
    else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h"))
    {
      show_config(argv);
      exit(0);
    }
  }
  if (config->failback_minutes < 0)
    config->failback_minutes = 0;
  if (config->stats_interval < 1)
    config->stats_interval = 1;
  if (config->api_port < 1 || config->api_port > 65535)
  {
    fprintf(stderr, "--api-port must be between 1 and 65535\n");
    exit(1);
  }
  // Pools that track workers read them from "<wallet>.<worker>".
  if (config->worker_name && config->worker_name[0] && config->username)
  {
    size_t len = strlen(config->username) + strlen(config->worker_name) + 2;
    config->full_username = malloc(len);
    if (!config->full_username)
    {
      fprintf(stderr, "Memory allocation failed\n");
      exit(1);
    }
    snprintf(config->full_username, len, "%s.%s", config->username, config->worker_name);
    config->username = config->full_username;
  }
  if (gpus_selected == true)
  {
    config->selected_gpus_num = 0;
    char *gpu_ids_str = strdup(config->selected_gpus_str);
    char *token = strtok(gpu_ids_str, ",");

    while (token && config->selected_gpus_num < 16)
    {
      config->selected_gpus[config->selected_gpus_num++] = atoi(token);
      token = strtok(NULL, ",");
    }
    free(gpu_ids_str);
  }
}

struct StratumConfig *get_stratum(struct HoominerConfig *config, int current_index)
{
  // Prevent division by zero
  if (config->stratum_urls_num == 0)
  {
    return NULL;
  }
  struct StratumConfig *stratum = &config->stratum_urls[current_index % config->stratum_urls_num];
  return stratum;
}

void show_config(char **argv)
{
  const char *program_name = (argv && argv[0]) ? argv[0] : "hoominer";
  printf("Usage: %s [--stratum <stratum+tcp://domain:port> [stratum+tcp://domain:port ...]] [--user <user>] [--pass <pass>]\n", program_name);
  printf("\nGeneral parameters: \n");
  printf("--algorithm <algorithm>\t\tThe algorithm to mine: 'hoohash' (default), 'hoohashv2' (Hoohash v2 proposal, OpenCL and CPU only) or 'pepepow'.\n");
  printf("--stratum stratum+tcp://domain:port, stratum+tcp://domain:port \t\tThe stratum protocol://address:port to specify connection points (stratum+ssl:// or stratum+tls:// to enable SSL/TLS). Multiple URLs separated by spaces.\n");
  printf("--user <user>\t\t\t\tStratum username (Usually mining wallet address).\n");
  printf("--password <password>\t\t\tStratum password (Usually not required or used as additional stratum parameters).\n");
  printf("--disable-cpu\t\t\t\tDisable CPU mining completely.\n");
  printf("--disable-gpu\t\t\t\tDisable GPU mining completely.\n");
  printf("--disable-opencl\t\t\tDisable OpenCL mining.\n");
  printf("--disable-opencl-cache\t\tDisable OpenCL driver kernel cache (best-effort).\n");
  printf("--opencl-reset-interval <seconds>\tReset OpenCL context and recompile kernel every N seconds (default 0 = never).\n");
  printf("--disable-cuda\t\t\t\tDisable CUDA mining.\n");
  printf("--worker <name>\t\t\t\tWorker name, sent to the pool as <user>.<name>.\n");
  printf("--failback <minutes>\t\t\tWhile mining on a backup pool, try the first pool again after this many minutes (default 0 = stay).\n");
  printf("--stats-interval <seconds>\t\tHow often the hashrate table is printed (default 10).\n");
  printf("--debug\t\t\t\t\tMore information displayed.\n");
  printf("--version\t\t\t\tPrint the version and exit.\n");
  printf("\nDeveloper fee: 1%% of mining time (2 minutes after every 198 minutes) is mined to the developer address on the same pool.\n");
  printf("\nCPU parameters: \n");
  printf("--cpu-threads <thread-count>\t\tSelect how many CPU threads to create.\n");
  printf("--cpu-priority <level>\t\tPriority of the CPU mining threads: normal (default), below-normal, low or idle. Lower keeps the PC responsive.\n");
  printf("--cpu-intensity <percent>\t\tMine on the CPU this share of the time, 1-100 (default 100). Can be changed while running: POST /intensity?cpu=N on the API.\n");
  printf("\nGPU parameters: \n");
  printf("--list-gpus\t\t\t\tList gpu bus id's.\n");
  printf("--benchmark [seconds]\t\t\tCheck each GPU against the CPU reference and measure hashrate offline (default 20 s per device, hoohash only).\n");
  printf("--benchmark-json <file>\t\tWith --benchmark: also write the results to <file> as JSON.\n");
  printf("--benchmark-verify <n>\t\tWith --benchmark: check <n> nonces one by one against the CPU reference per GPU (default 4096, 0 = off).\n");
  printf("--opencl-kernel <file>\t\tLoad the OpenCL kernel source from <file> instead of the copy built into the binary.\n");
  printf("--gpu-autotune <mode>\t\tOpenCL Hoohash kernel settings per GPU: auto (default: tune once per GPU model, driver and kernel, then reuse), off (built-in defaults), force (tune again).\n");
  printf("--gpu-tune-file <file>\t\tWhere --gpu-autotune keeps its results (default: hoominer-tune.json next to the executable).\n");
  printf("--hoohash-exact\t\t\tGPU Hoohash / PEPEPOW in exact FP64 (slower). By default the GPU kernels use a fixed-point matrix step that gets about 1 hash in 6000 wrong; every GPU hit is re-checked on the CPU before it is submitted.\n");
  printf("--gpu-ids <bus-id list>\t\t\tSelect which GPU's to use, separate bus id's with comma (if not specified all devices will be used).\n");
  printf("--opencl-o <level>\t\t\tSelect OpenCL compile time optimization level.\n");
  printf("--gpu-work-multiplier <level>\t\tMultiplier for the initial GPU batch size (OpenCL global work size / CUDA grid size).\n");
  printf("--gpu-batch-ms <ms>\t\t\tAuto-tune GPU batch size so one kernel launch takes about this long (default 50, 0 = off).\n");
  printf("--gpu-intensity <percent>\t\tKeep the GPUs busy this share of the time, 1-100 (default 100); the rest they idle, which lowers power and heat. Can be changed while running: POST /intensity?gpu=N on the API.\n");
  printf("\nAPI parameters: \n");
  printf("--api-port <port>\t\t\tSelect port for API.\n");
  printf("--api-bind <address>\t\t\tListen address for the API, e.g. 127.0.0.1 for this computer only (default: all interfaces).\n");
  printf("--api-disabled\t\t\t\tDisable API.\n");
}