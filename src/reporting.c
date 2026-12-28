#include "reporting.h"
#include "platform_compat.h"
#include "miner-hoohash.h"

ReportingDevice *init_reporting_device(uint32_t device_id, const char *device_name)
{
  ReportingDevice *device = calloc(1, sizeof(ReportingDevice));
  if (!device)
  {
    return NULL;
  }

  device->device_id = device_id;
  device->device_name = device_name ? strdup(device_name) : NULL;
  if (device_name && !device->device_name)
  {
    free(device);
    return NULL;
  }
  device->nonces_processed = 0;
  device->accepted = 0;
  device->rejected = 0;
  device->stales = 0;

  if (pthread_mutex_init(&device->device_mutex, NULL) != 0)
  {
    free(device);
    return NULL;
  }

  return device;
}

HashrateDisplay *init_hashrate_display(uint32_t initial_capacity)
{
  HashrateDisplay *hd = calloc(1, sizeof(HashrateDisplay));
  if (!hd)
  {
    return NULL;
  }

  hd->devices = calloc(initial_capacity, sizeof(ReportingDevice *));
  if (!hd->devices)
  {
    free(hd);
    return NULL;
  }

  hd->device_count = 0;
  hd->device_capacity = initial_capacity;
  hd->running = 1;
  hd->start_time = time(NULL);

  if (pthread_mutex_init(&hd->hashrate_mutex, NULL) != 0)
  {
    free(hd->devices);
    free(hd);
    return NULL;
  }

  return hd;
}

int add_reporting_device(HashrateDisplay *hd, ReportingDevice *device)
{
  if (!hd || !device)
  {
    return -1;
  }

  if (hd->device_count >= hd->device_capacity)
  {
    uint32_t new_capacity = hd->device_capacity ? hd->device_capacity * 2 : 4;
    ReportingDevice **new_devices = realloc(hd->devices, new_capacity * sizeof(ReportingDevice *));
    if (!new_devices)
    {
      return -1;
    }
    hd->devices = new_devices;
    hd->device_capacity = new_capacity;
  }

  hd->devices[hd->device_count++] = device;
  return 0;
}

void free_hashrate_display(HashrateDisplay *hd)
{
  if (!hd)
  {
    return;
  }

  pthread_mutex_lock(&hd->hashrate_mutex);
  for (uint32_t i = 0; i < hd->device_count; i++)
  {
    pthread_mutex_destroy(&hd->devices[i]->device_mutex);
    free(hd->devices[i]->device_name);
    free(hd->devices[i]);
  }
  free(hd->devices);
  pthread_mutex_unlock(&hd->hashrate_mutex);
  pthread_mutex_destroy(&hd->hashrate_mutex);
  free(hd);
}

static void format_hashrate(char *buf, size_t len, double rate)
{
  if (rate >= 1e12)
    snprintf(buf, len, "%.2f TH/s", rate / 1e12);
  else if (rate >= 1e9)
    snprintf(buf, len, "%.2f GH/s", rate / 1e9);
  else if (rate >= 1e6)
    snprintf(buf, len, "%.2f MH/s", rate / 1e6);
  else if (rate >= 1e3)
    snprintf(buf, len, "%.2f kH/s", rate / 1e3);
  else
    snprintf(buf, len, "%.0f H/s", rate);
}

/*
 * Samples every device once a second and keeps a rolling window of
 * HASHRATE_WINDOW samples. Rates use the measured elapsed time, so a late
 * wakeup does not inflate the number, and the window smooths out the bursty
 * arrival of GPU batches. device->hashrate (served by the API) is the window
 * average; the table is printed every config->stats_interval seconds.
 */
#define HASHRATE_WINDOW 10

void *hashrate_display_thread(void *arg)
{
  StratumContext *ctx = (StratumContext *)arg;
  HashrateDisplay *hd = ctx->hd;
  uint32_t ring_devices = 0;
  uint64_t *ring_nonces = NULL;
  double ring_ms[HASHRATE_WINDOW] = {0};
  int ring_pos = 0, ring_fill = 0, ticks = 0;
  double last = mining_now_ms();

  while (ctx->running)
  {
    sleep_ms(1000);
    pthread_mutex_lock(&hd->hashrate_mutex);
    if (hd->device_count == 0)
    {
      pthread_mutex_unlock(&hd->hashrate_mutex);
      continue;
    }
    if (ring_devices != hd->device_count)
    {
      free(ring_nonces);
      ring_devices = hd->device_count;
      ring_nonces = calloc((size_t)ring_devices * HASHRATE_WINDOW, sizeof(uint64_t));
      ring_pos = ring_fill = 0;
      if (!ring_nonces)
      {
        ring_devices = 0;
        pthread_mutex_unlock(&hd->hashrate_mutex);
        continue;
      }
    }

    double now = mining_now_ms();
    ring_ms[ring_pos] = now - last;
    last = now;
    for (uint32_t i = 0; i < hd->device_count; i++)
    {
      ReportingDevice *device = hd->devices[i];
      pthread_mutex_lock(&device->device_mutex);
      ring_nonces[i * HASHRATE_WINDOW + ring_pos] = device->nonces_processed;
      device->nonces_processed = 0;
      pthread_mutex_unlock(&device->device_mutex);
    }
    ring_pos = (ring_pos + 1) % HASHRATE_WINDOW;
    if (ring_fill < HASHRATE_WINDOW)
      ring_fill++;

    double window_ms = 0;
    for (int k = 0; k < ring_fill; k++)
      window_ms += ring_ms[k];
    for (uint32_t i = 0; i < hd->device_count; i++)
    {
      uint64_t sum = 0;
      for (int k = 0; k < ring_fill; k++)
        sum += ring_nonces[i * HASHRATE_WINDOW + k];
      hd->devices[i]->hashrate = window_ms > 0 ? sum / (window_ms / 1000.0) : 0.0;
    }

    const int print_every = ctx->config && ctx->config->stats_interval > 0 ? ctx->config->stats_interval : 10;
    if (++ticks % print_every != 0)
    {
      pthread_mutex_unlock(&hd->hashrate_mutex);
      continue;
    }

    time_t t = time(NULL);
    struct tm tm;
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char time_str[9];
    strftime(time_str, sizeof(time_str), "%H:%M:%S", &tm);
    long uptime = (long)(t - hd->start_time);

    printf("[%s] %-24s | %14s | %10s | %8s | %8s\n", time_str, "Device", "Hashrate", "Accepted", "Stale", "Rejected");
    double total_rate = 0;
    uint64_t total_acc = 0, total_stale = 0, total_rej = 0;
    char rate_str[32];
    for (uint32_t i = 0; i < hd->device_count; i++)
    {
      ReportingDevice *device = hd->devices[i];
      format_hashrate(rate_str, sizeof(rate_str), device->hashrate);
      printf("[%s] %-24s | %14s | %10" PRIu64 " | %8" PRIu64 " | %8" PRIu64 "\n", time_str,
             device->device_name ? device->device_name : "?", rate_str,
             device->accepted, device->stales, device->rejected);
      total_rate += device->hashrate;
      total_acc += device->accepted;
      total_stale += device->stales;
      total_rej += device->rejected;
    }
    format_hashrate(rate_str, sizeof(rate_str), total_rate);
    printf("[%s] %-24s | %14s | %10" PRIu64 " | %8" PRIu64 " | %8" PRIu64 "   uptime %ldd %02ld:%02ld:%02ld\n",
           time_str, "Total", rate_str, total_acc, total_stale, total_rej,
           uptime / 86400, (uptime / 3600) % 24, (uptime / 60) % 60, uptime % 60);
    pthread_mutex_unlock(&hd->hashrate_mutex);
    fflush(stdout);
  }

  free(ring_nonces);
  return NULL;
}

void list_gpus(StratumContext *ctx)
{
  time_t t = time(NULL);
  struct tm tm;
#ifdef _WIN32
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  char time_str[9];
  strftime(time_str, sizeof(time_str), "%H:%M:%S", &tm);
  printf("[%-8s] =======================================================================\n", time_str);
  printf("[%-8s] | Device Name \t\t\t | Device Index | Device BUS id  |\n", time_str);
  if (ctx->opencl_device_count > 0)
  {
    for (uint32_t i = 0; i < ctx->opencl_device_count; i++)
    {
      printf("[%-8s] | %s\t\t\t\t | %d\t\t| %d\t\t |\n", time_str, ctx->opencl_resources[i].device_name, ctx->cpu_device_count + i, ctx->opencl_resources[i].pci_bus_id);
    }
  }
  if (ctx->cuda_device_count > 0)
  {
    for (uint32_t i = 0; i < ctx->cuda_device_count; i++)
    {
      printf("[%-8s] | %s\t\t | %d\t\t| %d\t\t |\n", time_str, ctx->cuda_resources[i].device_name, ctx->cpu_device_count + ctx->opencl_device_count + i, ctx->cuda_resources[i].pci_bus_id);
    }
  }

  printf("[%-8s] =======================================================================\n", time_str);
}