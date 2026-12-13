

#include "opencl-host.h"
#include "platform_compat.h"

#ifndef _WIN32
#include <malloc.h>

static long get_rss_bytes(void)
{
  FILE *fp = fopen("/proc/self/status", "r");
  if (!fp)
    return 0;
  char line[256];
  long mem_kb = 0;
  while (fgets(line, sizeof(line), fp))
  {
    if (sscanf(line, "VmRSS: %ld kB", &mem_kb) == 1)
      break;
  }
  fclose(fp);
  return mem_kb * 1024L;
}

static long get_smaps_rollup_kb(const char *key)
{
  FILE *fp = fopen("/proc/self/smaps_rollup", "r");
  if (!fp)
    return -1;
  char line[256];
  long value_kb = -1;
  while (fgets(line, sizeof(line), fp))
  {
    if (sscanf(line, "%255[^:]: %ld kB", line, &value_kb) == 2)
    {
      if (strcmp(line, key) == 0)
      {
        fclose(fp);
        return value_kb;
      }
    }
  }
  fclose(fp);
  return -1;
}

static long get_smaps_kb_fallback(const char *key)
{
  FILE *fp = fopen("/proc/self/smaps", "r");
  if (!fp)
    return -1;
  char line[256];
  long total_kb = 0;
  char name[256];
  long value_kb = 0;
  while (fgets(line, sizeof(line), fp))
  {
    if (sscanf(line, "%255[^:]: %ld kB", name, &value_kb) == 2)
    {
      if (strcmp(name, key) == 0)
        total_kb += value_kb;
    }
  }
  fclose(fp);
  return total_kb > 0 ? total_kb : -1;
}
#endif

static void log_opencl_cache_telemetry(OpenCLResources *resource)
{
  static unsigned long long call_count = 0;
  static time_t last_log = 0;
  static time_t last_malloc_info_dump = 0;
  call_count++;

  time_t now = time(NULL);
  if (last_log != 0 && (now - last_log) < 10)
    return;
  if (call_count % 10 != 0)
    return;

  last_log = now;

  cl_uint queue_ref = 0;
  cl_uint context_ref = 0;
  cl_uint mem_ref_prev = 0, mem_ref_ts = 0, mem_ref_mat = 0, mem_ref_tgt = 0, mem_ref_res = 0;

  clGetCommandQueueInfo(resource->queue, CL_QUEUE_REFERENCE_COUNT, sizeof(queue_ref), &queue_ref, NULL);
  clGetContextInfo(resource->context, CL_CONTEXT_REFERENCE_COUNT, sizeof(context_ref), &context_ref, NULL);
  clGetMemObjectInfo(resource->previous_header_buf, CL_MEM_REFERENCE_COUNT, sizeof(mem_ref_prev), &mem_ref_prev, NULL);
  clGetMemObjectInfo(resource->timestamp_buf, CL_MEM_REFERENCE_COUNT, sizeof(mem_ref_ts), &mem_ref_ts, NULL);
  clGetMemObjectInfo(resource->matrix_buf, CL_MEM_REFERENCE_COUNT, sizeof(mem_ref_mat), &mem_ref_mat, NULL);
  clGetMemObjectInfo(resource->target_buf, CL_MEM_REFERENCE_COUNT, sizeof(mem_ref_tgt), &mem_ref_tgt, NULL);
  clGetMemObjectInfo(resource->result_buf, CL_MEM_REFERENCE_COUNT, sizeof(mem_ref_res), &mem_ref_res, NULL);

#ifndef _WIN32
  long rss_bytes = get_rss_bytes();
  struct mallinfo mi = mallinfo();
  long anon_kb = get_smaps_rollup_kb("Anonymous");
  long priv_dirty_kb = get_smaps_rollup_kb("Private_Dirty");
  long rss_kb = get_smaps_rollup_kb("Rss");
  if (anon_kb < 0)
    anon_kb = get_smaps_kb_fallback("Anonymous");
  if (priv_dirty_kb < 0)
    priv_dirty_kb = get_smaps_kb_fallback("Private_Dirty");
  if (rss_kb < 0)
    rss_kb = get_smaps_kb_fallback("Rss");
  fprintf(stderr,
          "[OpenCL telemetry] device=%s calls=%llu RSS=%ld MB heap(uordblks)=%zu MB heap(arena)=%zu MB heap(hblkhd)=%zu MB rss=%ld MB anon=%ld MB pdirty=%ld MB qref=%u cref=%u memref(prev=%u ts=%u mat=%u tgt=%u res=%u)\n",
          resource->device_name,
          call_count,
          rss_bytes / 1024 / 1024,
          (size_t)mi.uordblks / 1024 / 1024,
          (size_t)mi.arena / 1024 / 1024,
          (size_t)mi.hblkhd / 1024 / 1024,
          (rss_kb > 0 ? rss_kb / 1024 : -1),
          (anon_kb > 0 ? anon_kb / 1024 : -1),
          (priv_dirty_kb > 0 ? priv_dirty_kb / 1024 : -1),
          queue_ref,
          context_ref,
          mem_ref_prev,
          mem_ref_ts,
          mem_ref_mat,
          mem_ref_tgt,
          mem_ref_res);

  if ((time(NULL) - last_malloc_info_dump) >= 30)
  {
    FILE *mf = fopen("./hoominer_malloc.xml", "w");
    if (mf)
    {
      malloc_info(0, mf);
      fclose(mf);
      last_malloc_info_dump = time(NULL);
    }
  }
#else
  fprintf(stderr,
          "[OpenCL telemetry] device=%s calls=%llu qref=%u cref=%u memref(prev=%u ts=%u mat=%u tgt=%u res=%u)\n",
          resource->device_name,
          call_count,
          queue_ref,
          context_ref,
          mem_ref_prev,
          mem_ref_ts,
          mem_ref_mat,
          mem_ref_tgt,
          mem_ref_res);
#endif
}

static void maybe_unload_opencl_compiler(OpenCLResources *resource)
{
  static unsigned long long unload_counter = 0;
  const char *cache_disable = getenv("CL_CACHE_DISABLE");
  const char *pocl_cache_disable = getenv("POCL_CACHE_DISABLE");
  const char *amd_cache_disable = getenv("AMD_OCL_CACHE_DISABLE");
  if (!cache_disable && !pocl_cache_disable && !amd_cache_disable)
    return;

  if (++unload_counter % 10 != 0)
    return;

#ifdef CL_VERSION_1_2
  if (resource && resource->platform)
  {
    clUnloadPlatformCompiler(resource->platform);
  }
  else
#endif
  {
    clUnloadCompiler();
  }
}

cl_int calculate_work_sizes(StratumContext *ctx, OpenCLResources *resource)
{
  // Query work group sizes
  cl_int err;
  err = clGetDeviceInfo(resource->device, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(size_t), &resource->max_work_group_size, NULL);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Work group query failed for %s: %d\n", resource->device_name, err);
    clReleaseKernel(resource->kernel);
    resource->kernel = NULL;
    clReleaseProgram(resource->program);
    resource->program = NULL;
    return err;
  }
  // The kernel's own limit wins over the device default: the Hoohash kernel
  // declares its work-group size on AMD (amdgpu_flat_work_group_size, 1024
  // work items on RDNA, above the device's default 256), and a kernel that
  // cannot run at the device maximum reports less here.
  size_t kernel_work_group_size = 0;
  if (clGetKernelWorkGroupInfo(resource->kernel, resource->device, CL_KERNEL_WORK_GROUP_SIZE,
                               sizeof(size_t), &kernel_work_group_size, NULL) == CL_SUCCESS &&
      kernel_work_group_size > 0)
  {
    resource->max_work_group_size = kernel_work_group_size;
  }
  // Without the AMD attribute nothing tells the driver the Hoohash kernel's
  // limit, so it may report 1024 here: larger work-groups than the LDS queue
  // holds would all take the slow per-work-item path.
  if (resource->wg_limit > 0 && resource->max_work_group_size > resource->wg_limit)
    resource->max_work_group_size = resource->wg_limit;
  err = clGetKernelWorkGroupInfo(resource->kernel, resource->device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                                 sizeof(size_t), &resource->preferred_multiple, NULL);
  if (err != CL_SUCCESS)
  {
    resource->preferred_multiple = 64; // Fallback
  }
  cl_uint compute_units;
  clGetDeviceInfo(resource->device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cl_uint), &compute_units, NULL);

  // Validate values to prevent zero multiplication
  if (compute_units == 0)
    compute_units = 1;
  if (resource->max_work_group_size == 0)
    resource->max_work_group_size = 64;
  if (ctx->config->gpu_work_multiplier <= 0)
    ctx->config->gpu_work_multiplier = 1;

  resource->max_global_work_size = compute_units * resource->max_work_group_size * ctx->config->gpu_work_multiplier;

  if (!resource->quiet_build)
  {
    printf("Max local work size: %zd\n", resource->max_work_group_size);
    printf("Max global work size: %zd\n", resource->max_global_work_size);
  }
  return CL_SUCCESS;
}

static cl_uint get_pci_bus_id_from_libpciaccess(cl_uint device_idx)
{
#ifdef _WIN32
  // libpciaccess is not available on Windows; return 0 to indicate unknown
  (void)device_idx;
  return 0;
#else
  struct pci_device_iterator *iter = NULL;
  struct pci_device *dev = NULL;
  cl_uint pci_bus_id = 0;
  int current_idx = -1;
  int ret;

  // Initialize libpciaccess
  ret = pci_system_init();
  if (ret != 0)
  {
    fprintf(stderr, "Failed to initialize libpciaccess: %d\n", ret);
    return 0;
  }

  // Create iterator for PCI devices
  iter = pci_slot_match_iterator_create(NULL);
  if (!iter)
  {
    fprintf(stderr, "Failed to create libpciaccess iterator\n");
    pci_system_cleanup();
    return 0;
  }

  // Iterate through PCI devices
  for (dev = pci_device_next(iter); dev; dev = pci_device_next(iter))
  {
    // Filter for AMD devices (vendor ID 0x1002)
    if (dev->vendor_id != 0x1002)
      continue;

    // Check for VGA or Display controller (class 0x03XX)
    if ((dev->device_class & 0xFF00) == 0x0300)
    {
      current_idx++;
      if (current_idx == (int)device_idx)
      {
        // Found the matching device
        pci_bus_id = dev->bus;
        break;
      }
    }
  }

  if (pci_bus_id == 0)
  {
    fprintf(stderr, "Could not find PCI-BUS-ID for device %u via libpciaccess\n", device_idx);
  }

  // Cleanup
  pci_iterator_destroy(iter);
  pci_system_cleanup();
  return pci_bus_id;
#endif
}

/* ---- OpenCL PCI bus-id detection across vendors (best-effort) ---- */

#ifndef CL_DEVICE_PCI_BUS_INFO_KHR
#define CL_DEVICE_PCI_BUS_INFO_KHR 0x410F
#endif

#ifndef CL_DEVICE_PCI_BUS_ID_NV
#define CL_DEVICE_PCI_BUS_ID_NV 0x4008
#endif

#ifndef CL_DEVICE_PCI_SLOT_ID_NV
#define CL_DEVICE_PCI_SLOT_ID_NV 0x4009
#endif

#ifndef CL_DEVICE_TOPOLOGY_AMD
#define CL_DEVICE_TOPOLOGY_AMD 0x4037
#endif

#ifndef CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD
#define CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD 1
#endif

typedef struct cl_device_pci_bus_info_khr
{
  cl_uint pci_domain;
  cl_uint pci_bus;
  cl_uint pci_device;
  cl_uint pci_function;
} cl_device_pci_bus_info_khr;

/*
 * Layout must match AMD's cl_ext.h exactly: the PCIe bus/device/function are
 * single bytes at offsets 21..23, after 17 unused bytes. (Reading them as
 * cl_uints right after `type` lands in the unused padding and yields 0.)
 */
typedef union cl_device_topology_amd
{
  struct
  {
    cl_uint type;
    cl_uint data[5];
  } raw;
  struct
  {
    cl_uint type;
    cl_uchar unused[17];
    cl_uchar bus;
    cl_uchar device;
    cl_uchar function;
  } pcie;
} cl_device_topology_amd;

static cl_uint get_opencl_pci_bus_id(cl_device_id device)
{
  cl_int err;
  char extensions[2048] = {0};

  /* An unreadable extension string only disables the extension-gated queries below. */
  if (clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, sizeof(extensions), extensions, NULL) != CL_SUCCESS)
    extensions[0] = '\0';

  /* Generic, vendor-agnostic (preferred when present). */
  if (strstr(extensions, "cl_khr_pci_bus_info") != NULL)
  {
    cl_device_pci_bus_info_khr info;
    memset(&info, 0, sizeof(info));
    err = clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(info), &info, NULL);
    if (err == CL_SUCCESS)
    {
      return (cl_uint)info.pci_bus;
    }
  }

  /* NVIDIA extension. */
  if (strstr(extensions, "cl_nv_device_attribute_query") != NULL)
  {
    cl_uint bus = 0;
    err = clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_ID_NV, sizeof(bus), &bus, NULL);
    if (err == CL_SUCCESS)
    {
      return bus;
    }
  }

  /*
   * AMD extension. Queried even when not advertised: the Windows Adrenalin
   * driver answers CL_DEVICE_TOPOLOGY_AMD but omits cl_amd_device_topology
   * from CL_DEVICE_EXTENSIONS. Other drivers just return an error here.
   */
  {
    cl_device_topology_amd topo;
    memset(&topo, 0, sizeof(topo));
    err = clGetDeviceInfo(device, CL_DEVICE_TOPOLOGY_AMD, sizeof(topo), &topo, NULL);
    if (err == CL_SUCCESS && topo.raw.type == CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD)
    {
      return (cl_uint)topo.pcie.bus;
    }
  }

  return 0;
}

int compare_pci_bus_id(const void *a, const void *b)
{
  const OpenCLResources *ra = (const OpenCLResources *)a;
  const OpenCLResources *rb = (const OpenCLResources *)b;
  return (int)(ra->pci_bus_id - rb->pci_bus_id);
}

static cl_mem create_buffer(OpenCLResources *r, cl_mem_flags flags, size_t size, cl_int *err)
{
  cl_mem buf = clCreateBuffer(r->context, flags, size, NULL, err);
  return (*err == CL_SUCCESS) ? buf : NULL;
}

/*
 * Create the context, queue and device buffers for one device. On failure the
 * caller releases whatever was created with cleanup_opencl_resources().
 */
static cl_int opencl_create_device_objects(OpenCLResources *r)
{
  cl_int err = CL_SUCCESS;
  r->context = clCreateContext(NULL, 1, &r->device, NULL, NULL, &err);
  if (err != CL_SUCCESS)
  {
    r->context = NULL;
    return err;
  }
  r->queue = clCreateCommandQueueWithProperties(r->context, r->device, NULL, &err);
  if (err != CL_SUCCESS)
  {
    r->queue = NULL;
    return err;
  }
  if (!(r->previous_header_buf = create_buffer(r, CL_MEM_READ_ONLY, DOMAIN_HASH_SIZE, &err)))
    return err;
  if (!(r->timestamp_buf = create_buffer(r, CL_MEM_READ_ONLY, sizeof(cl_long), &err)))
    return err;
  if (!(r->matrix_buf = create_buffer(r, CL_MEM_READ_ONLY, sizeof(r->cache_matrix), &err)))
    return err;
  if (!(r->matrix_scaled_buf = create_buffer(r, CL_MEM_READ_ONLY, sizeof(r->cache_matrix_scaled), &err)))
    return err;
  if (!(r->target_buf = create_buffer(r, CL_MEM_READ_ONLY, DOMAIN_HASH_SIZE, &err)))
    return err;
  if (!(r->result_buf = create_buffer(r, CL_MEM_READ_WRITE, sizeof(OpenCLResult), &err)))
    return err;
  if (!(r->pepepow_header_buf = create_buffer(r, CL_MEM_READ_ONLY, 80, &err)))
    return err;
  return CL_SUCCESS;
}

OpenCLResources *initalize_all_opencl_gpus(StratumContext *ctx, cl_uint *device_count)
{
  cl_uint num_platforms = 0;
  cl_int err;

  *device_count = 0;

  err = clGetPlatformIDs(0, NULL, &num_platforms);
  if (err != CL_SUCCESS || num_platforms == 0)
  {
    fprintf(stderr, "No platforms: %d\n", err);
    return NULL;
  }

  cl_platform_id *platforms = malloc(num_platforms * sizeof(cl_platform_id));
  if (!platforms)
  {
    fprintf(stderr, "Memory allocation failed\n");
    return NULL;
  }

  err = clGetPlatformIDs(num_platforms, platforms, NULL);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Platform query failed: %d\n", err);
    free(platforms);
    return NULL;
  }

  /*
   * Skip NVIDIA OpenCL devices only when CUDA mining is actually in play.
   * For Hoohash v2 there is no CUDA backend, so excluding NVIDIA
   * here would wrongly disable GPU mining on NVIDIA-only rigs.
   */
  const bool skip_nvidia_opencl =
      (ctx->config->disable_cuda == false) &&
      (ctx->config->algorithm != NULL) &&
      algorithm_has_cuda(ctx->config->algorithm);

  /* Build a flat list of candidate GPU devices across all platforms. */
  cl_device_id *candidate_devices = NULL;
  cl_platform_id *candidate_platforms = NULL;
  cl_uint candidate_count = 0;
  cl_uint candidate_capacity = 0;

  for (cl_uint p = 0; p < num_platforms; p++)
  {
    cl_uint num_devices = 0;
    err = clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 0, NULL, &num_devices);
    if (err != CL_SUCCESS || num_devices == 0)
    {
      continue;
    }

    cl_device_id *devices = malloc(num_devices * sizeof(cl_device_id));
    if (!devices)
    {
      fprintf(stderr, "Memory allocation failed\n");
      goto cleanup_candidates;
    }

    err = clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, num_devices, devices, NULL);
    if (err != CL_SUCCESS)
    {
      fprintf(stderr, "Device query failed: %d\n", err);
      free(devices);
      goto cleanup_candidates;
    }

    for (cl_uint i = 0; i < num_devices; i++)
    {
      char vendor[128] = {0};
      err = clGetDeviceInfo(devices[i], CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL);
      if (err != CL_SUCCESS)
      {
        fprintf(stderr, "Vendor query failed for a device: %d\n", err);
        free(devices);
        goto cleanup_candidates;
      }

      if (skip_nvidia_opencl && strstr(vendor, "NVIDIA") != NULL)
      {
        continue;
      }

      if (candidate_count == candidate_capacity)
      {
        cl_uint new_capacity = candidate_capacity ? candidate_capacity * 2 : 8;
        cl_device_id *new_devices = realloc(candidate_devices, new_capacity * sizeof(cl_device_id));
        if (!new_devices)
        {
          free(devices);
          fprintf(stderr, "Memory allocation failed\n");
          goto cleanup_candidates;
        }
        cl_platform_id *new_platforms = realloc(candidate_platforms, new_capacity * sizeof(cl_platform_id));
        if (!new_platforms)
        {
          free(new_devices);
          candidate_devices = NULL;
          free(devices);
          fprintf(stderr, "Memory allocation failed\n");
          goto cleanup_candidates;
        }
        candidate_devices = new_devices;
        candidate_platforms = new_platforms;
        candidate_capacity = new_capacity;
      }

      candidate_devices[candidate_count] = devices[i];
      candidate_platforms[candidate_count] = platforms[p];
      candidate_count++;
    }

    free(devices);
  }

  if (candidate_count == 0)
  {
    free(candidate_devices);
    free(candidate_platforms);
    free(platforms);
    return NULL;
  }

  OpenCLResources *res = calloc(candidate_count, sizeof(OpenCLResources));
  if (!res)
  {
    fprintf(stderr, "Memory allocation failed\n");
    goto cleanup_candidates;
  }

  cl_uint devices_found = 0;
  cl_uint amd_ordinal = 0;
  for (cl_uint i = 0; i < candidate_count; i++)
  {
    const cl_device_id device = candidate_devices[i];
    const cl_platform_id platform = candidate_platforms[i];

    char vendor[128] = {0};
    char device_name[128] = {0};
    char extensions[2048] = {0};

    err = clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(device_name), device_name, NULL);
    if (err != CL_SUCCESS)
    {
      fprintf(stderr, "Skipping OpenCL device: name query failed: %d\n", err);
      continue;
    }

    err = clGetDeviceInfo(device, CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL);
    if (err != CL_SUCCESS)
    {
      fprintf(stderr, "Skipping OpenCL device '%s': vendor query failed: %d\n", device_name, err);
      continue;
    }

    cl_uint pci_bus_id = get_opencl_pci_bus_id(device);

    /* AMD-only fallback for older stacks without topology extensions. */
    const bool is_amd = (strstr(vendor, "AMD") != NULL) || (strstr(vendor, "Advanced Micro Devices") != NULL);
    if (pci_bus_id == 0 && is_amd)
    {
      pci_bus_id = get_pci_bus_id_from_libpciaccess(amd_ordinal);
      amd_ordinal++;
    }

    /* If the user specified GPU bus IDs, only include devices we can match. */
    if (ctx->config->selected_gpus_num > 0)
    {
      int found = 0;
      for (int x = 0; x < ctx->config->selected_gpus_num; x++)
      {
        if (pci_bus_id != 0 && pci_bus_id == (cl_uint)ctx->config->selected_gpus[x])
        {
          found = 1;
          break;
        }
      }
      if (found == 0)
      {
        if (pci_bus_id == 0)
        {
          fprintf(stderr, "Skipping OpenCL device '%s' (vendor=%s): cannot determine PCI-BUS-ID required by --gpu-ids\n",
                  device_name, vendor);
        }
        continue;
      }
    }

    OpenCLResources *r = &res[devices_found];
    r->platform = platform;
    r->device = device;
    strncpy(r->device_name, device_name, sizeof(r->device_name) - 1);
    r->pci_bus_id = pci_bus_id;

    // A device that cannot mine (e.g. an iGPU without fp64) is skipped; it
    // must not disable OpenCL mining on the other GPUs.
    err = clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, sizeof(extensions), extensions, NULL);
    if (err != CL_SUCCESS || !strstr(extensions, "cl_khr_fp64"))
    {
      fprintf(stderr, "Skipping OpenCL device '%s' (PCI-BUS-ID: %u): no double precision (cl_khr_fp64) support\n",
              device_name, pci_bus_id);
      memset(r, 0, sizeof(*r));
      continue;
    }

    err = opencl_create_device_objects(r);
    if (err != CL_SUCCESS)
    {
      fprintf(stderr, "Skipping OpenCL device '%s' (PCI-BUS-ID: %u): setup failed: %d\n",
              device_name, pci_bus_id, err);
      cleanup_opencl_resources(r);
      memset(r, 0, sizeof(*r));
      continue;
    }

    printf("Using OpenCL device %u (%s, PCI-BUS-ID: %u)\n", devices_found, device_name, pci_bus_id);
    devices_found++;
  }

  if (devices_found == 0)
  {
    free(res);
    goto cleanup_candidates;
  }

  /* Shrinking cannot meaningfully fail; keep the larger block if it does. */
  OpenCLResources *shrunk = (OpenCLResources *)realloc(res, devices_found * sizeof(OpenCLResources));
  if (shrunk)
    res = shrunk;

  qsort(res, devices_found, sizeof(OpenCLResources), compare_pci_bus_id);

  *device_count = devices_found;
  free(candidate_devices);
  free(candidate_platforms);
  free(platforms);
  return res;

cleanup_candidates:
  free(candidate_devices);
  free(candidate_platforms);
  free(platforms);
  return NULL;
}

/*
 * Finds -D<name> or -D<name>=<value> in OpenCL build options. Returns 1 and
 * the value (1 when none is given; the last definition wins, as in the
 * compiler), 0 when the macro is not defined there.
 */
int opencl_build_option_define(const char *opts, const char *name, long *value)
{
  int found = 0;
  size_t n = strlen(name);
  for (const char *p = opts ? strstr(opts, "-D") : NULL; p; p = strstr(p + 2, "-D"))
  {
    const char *q = p + 2;
    while (*q == ' ')
      q++;
    if (strncmp(q, name, n) != 0)
      continue;
    q += n;
    if (*q == '=')
      *value = strtol(q + 1, NULL, 0);
    else if (*q == '\0' || *q == ' ' || *q == '\t')
      *value = 1;
    else
      continue; /* a longer name with the same prefix */
    found = 1;
  }
  return found;
}

/* Appends " <option>" to buf. Returns 0 if it does not fit. */
static int append_build_option(char *buf, size_t size, const char *option)
{
  size_t len = strlen(buf);
  int n = snprintf(buf + len, size - len, "%s%s", len ? " " : "", option);
  return n >= 0 && (size_t)n < size - len;
}

/* LDS of the Hoohash work-group path (hoohash_nl_queue in Hoohash.cl):
 * double ent[2n + s] + ulong u[n] + uint hw[8][n] + uchar nb[2n + s] +
 * uint cnt[2][8] with s = (n + 3) / 4, plus a margin for what the compiler
 * adds (AMD reports 64 bytes more at n = 1024). The four-row path
 * (hoohash_nl_queue4) needs ulong u[2n] + uint hw[8][n] + ushort perm[4n] +
 * ushort sp[2n] + uchar nb[2n] + uint cnt[2][8] = 62n + 64 bytes. */
#define HOOHASH_LDS_BYTES(n) (58u * (cl_ulong)(n) + 9u * (((cl_ulong)(n) + 3u) / 4u) + 64u + 256u)
#define HOOHASH_LDS_BYTES_R4(n) (62u * (cl_ulong)(n) + 64u + 256u)

/*
 * Hoohash kernel settings chosen by the host, added to the build options
 * unless the user's options define them:
 *   HOOHASH_RDNA=1  for AMD RDNA (device name gfx10xx-gfx12xx; gfx8xx/gfx9xx
 *                   are GCN and CDNA). The compiler defines no target macro.
 *   HOOHASH_WG_MAX  work-group path size: 1024 on RDNA, 256 elsewhere, halved
 *                   until its LDS fits the device.
 *   HOOHASH_FAST=1  Hoohash_hash and Pepepow_hash (both the v1.1.0 matrix
 *                   step), unless --hoohash-exact: the fixed-point
 *                   matrix step (approximate; hits are re-checked on the CPU).
 *                   Sets resource->hoohash_fast, which selects the cl_uint
 *                   linear-term table in upload_matrix_if_changed().
 * Sets resource->wg_limit, the largest local size the host will launch (the
 * kernel's HOOHASH_WG_LIMIT if the user sets it, else HOOHASH_WG_MAX).
 * Returns 0 if the options do not fit the buffer.
 */
static int hoohash_build_options(OpenCLResources *resource, const char *kernel_name, int fast, char *opts, size_t size)
{
  long v;
  int rdna;
  char opt[64];
  /* The auto-tuner's choice goes first, so it counts as defined below. */
  if (resource->tune_options[0] && !append_build_option(opts, size, resource->tune_options))
    return 0;
  /* HoohashV2_hash exists only in a HOOHASH_V2 build (the matrix step then
   * computes Hoohash v2; Hoohash_hash / Pepepow_hash are compiled out). */
  if (strcmp(kernel_name, "HoohashV2_hash") == 0 && !opencl_build_option_define(opts, "HOOHASH_V2", &v) &&
      !append_build_option(opts, size, "-DHOOHASH_V2=1"))
    return 0;
  resource->hoohash_fast = 0;
  resource->hoohash_r4 = 0;
  if (strcmp(kernel_name, "Hoohash_hash") == 0 || strcmp(kernel_name, "Pepepow_hash") == 0)
  {
    if (opencl_build_option_define(opts, "HOOHASH_FAST", &v))
      resource->hoohash_fast = v != 0;
    else if (fast)
    {
      if (!append_build_option(opts, size, "-DHOOHASH_FAST=1"))
        return 0;
      resource->hoohash_fast = 1;
    }
  }
  if (opencl_build_option_define(opts, "HOOHASH_RDNA", &v))
    rdna = v != 0;
  else
  {
    rdna = strncmp(resource->device_name, "gfx1", 4) == 0 && strlen(resource->device_name) >= 7;
    if (rdna && !append_build_option(opts, size, "-DHOOHASH_RDNA=1"))
      return 0;
  }
  if (resource->hoohash_fast)
  {
    if (opencl_build_option_define(opts, "HOOHASH_R4", &v))
      resource->hoohash_r4 = v != 0;
    else if (rdna)
    {
      if (!append_build_option(opts, size, "-DHOOHASH_R4=1"))
        return 0;
      resource->hoohash_r4 = 1;
    }
  }

  size_t wg_max;
  if (opencl_build_option_define(opts, "HOOHASH_WG_MAX", &v))
    wg_max = v > 0 ? (size_t)v : 1;
  else
  {
    cl_ulong lds = 0;
    (void)clGetDeviceInfo(resource->device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lds), &lds, NULL);
    wg_max = rdna ? 1024 : 256;
    while (wg_max > 64 && lds > 0 &&
           (resource->hoohash_r4 ? HOOHASH_LDS_BYTES_R4(wg_max) : HOOHASH_LDS_BYTES(wg_max)) > lds)
      wg_max /= 2;
    snprintf(opt, sizeof(opt), "-DHOOHASH_WG_MAX=%zu", wg_max);
    if (!append_build_option(opts, size, opt))
      return 0;
  }

  resource->wg_limit = wg_max;
  if (opencl_build_option_define(opts, "HOOHASH_WG_LIMIT", &v) && v > 0)
    resource->wg_limit = (size_t)v;
  if (!resource->quiet_build)
    printf("%s for %s: %s settings, work-group path up to %zu work items, %s matrix step%s%s\n", kernel_name,
           resource->device_name, rdna ? "RDNA" : "generic", wg_max,
           resource->hoohash_fast ? (resource->hoohash_r4 ? "fast (fixed-point, four rows)" : "fast (fixed-point)")
                                  : "exact (FP64)",
           resource->tune_options[0] ? ", tuned: " : "",
           resource->tune_options);
  return 1;
}

cl_int compile_opencl_kernel_from_xxd_header(StratumContext *ctx, OpenCLResources *resource, const unsigned char *kernel, unsigned int kernel_length, const char *kernel_name, const char **required_extensions, size_t num_required_extensions)
{
  cl_int err;
  char vendor[128] = {0};
  char platform_name[128] = {0};
  char platform_version[256] = {0};

  if (resource && resource->platform)
  {
    (void)clGetPlatformInfo(resource->platform, CL_PLATFORM_NAME, sizeof(platform_name), platform_name, NULL);
    (void)clGetPlatformInfo(resource->platform, CL_PLATFORM_VERSION, sizeof(platform_version), platform_version, NULL);
  }

  if (resource && resource->device)
  {
    (void)clGetDeviceInfo(resource->device, CL_DEVICE_VENDOR, sizeof(vendor), vendor, NULL);
  }

  const bool is_nvidia = (vendor[0] != '\0' && strstr(vendor, "NVIDIA") != NULL);

  char *source = malloc(kernel_length + 1);
  if (!source)
  {
    fprintf(stderr, "Failed to allocate memory for kernel source\n");
    return CL_OUT_OF_HOST_MEMORY;
  }
  memcpy(source, kernel, kernel_length);
  source[kernel_length] = '\0';
  const char *src_ptr = source;
  size_t source_len = (size_t)kernel_length;

  /*
   * NVIDIA OpenCL compiler compatibility workaround (PEPEPOW only):
   * SELECT_ROUNDING_MODE is an OpenCL 1.0 pragma (removed in 1.1); round to
   * nearest even is the default anyway, so it is stripped when the user has
   * not provided build options.
   *
   * "#pragma OPENCL FP_CONTRACT OFF" must stay: without it the NVIDIA compiler
   * fuses mat * hashMod * v + nonceMod into an FMA, which rounds once instead
   * of twice. The argument of sin / cos / exp is then off by an ulp (up to
   * 2^57 in magnitude, so the result is unrelated), and every hash with a
   * nonzero nonceMod (the nonce's top byte) differs from the pool's (issue #3:
   * "Invalid share" for all nonces but those ending in 00).
   */
  if (is_nvidia && ctx->config->algorithm && strcmp(ctx->config->algorithm, "pepepow") == 0 &&
      ctx->config->build_options == NULL)
  {
    const char *needles[] = {
        "#pragma OPENCL SELECT_ROUNDING_MODE",
    };

    char *filtered = malloc(source_len + 1);
    if (filtered)
    {
      size_t out = 0;
      const char *s = source;
      const char *end = source + source_len;
      while (s < end)
      {
        const char *line_end = memchr(s, '\n', (size_t)(end - s));
        size_t line_len = line_end ? (size_t)(line_end - s + 1) : (size_t)(end - s);

        int skip = 0;
        for (size_t k = 0; k < sizeof(needles) / sizeof(needles[0]); k++)
        {
          size_t nlen = strlen(needles[k]);
          if (line_len >= nlen && strncmp(s, needles[k], nlen) == 0)
          {
            skip = 1;
            break;
          }
        }

        if (!skip)
        {
          memcpy(filtered + out, s, line_len);
          out += line_len;
        }

        s += line_len;
      }
      filtered[out] = '\0';

      free(source);
      source = filtered;
      src_ptr = source;
      source_len = out;
    }
  }

  // printf("Kernel source size: %u bytes\n", kernel_length);
  if (!resource->quiet_build)
    printf("Attempting to create kernel: %s\n", kernel_name);

  // Query device capabilities
  char version[128];
  char extensions[2048];
  clGetDeviceInfo(resource->device, CL_DEVICE_OPENCL_C_VERSION, sizeof(version), version, NULL);
  clGetDeviceInfo(resource->device, CL_DEVICE_EXTENSIONS, sizeof(extensions), extensions, NULL);
  if (ctx->config->debug == 1)
  {
    printf("Device OpenCL C version: %s\n", version);
    printf("Device extensions: %s\n", extensions);
  }

  // Check required extensions
  for (size_t i = 0; i < num_required_extensions; i++)
  {
    if (!strstr(extensions, required_extensions[i]))
    {
      fprintf(stderr, "Device %s does not support required extension: %s\n", resource->device_name, required_extensions[i]);
      free(source);
      return CL_INVALID_DEVICE; // Return CL_INVALID_DEVICE for missing extension
    }
  }

  // Create program
  resource->program = clCreateProgramWithSource(resource->context, 1, &src_ptr, &source_len, &err);
  free(source);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Program creation failed for %s: %d\n", resource->device_name, err);
    return err;
  }

  if (!resource->program)
  {
    fprintf(stderr, "Invalid program for %s\n", resource->device_name);
    return CL_INVALID_VALUE;
  }

  if (!resource->device)
  {
    fprintf(stderr, "Invalid device for %s\n", resource->device_name);
    return CL_INVALID_VALUE;
  }

  // Compile program
  // const char *build_options = "-cl-opt-disable"; // No optimizations.
  char build_options[1024];
  const char *build_options_ptr = NULL;
  const char *default_std_opt = NULL;
  if (ctx->config->build_options)
  {
    snprintf(build_options, sizeof(build_options), "%s", ctx->config->build_options);
    build_options_ptr = build_options;
  }
  else if (ctx->config->opencl_optimization_level >= 0)
  {
    /*
     * NVIDIA OpenCL has historically had issues with higher optimization
     * levels for some kernels. Keep the default behavior for other vendors,
     * but avoid -O on NVIDIA unless the user explicitly overrides build
     * options.
     */
    if (is_nvidia)
    {
      /* NVIDIA: do not pass any build options (NULL) by default. */
      build_options_ptr = NULL;
    }
    else
    {
      snprintf(build_options, sizeof(build_options), "-O%d", ctx->config->opencl_optimization_level);
      build_options_ptr = build_options;
    }
  }
  else
  {
    build_options[0] = '\0'; // Initialize empty string
    build_options_ptr = NULL;
  }

  if (!build_options_ptr || !strstr(build_options_ptr, "-cl-std="))
  {
    if (strstr(version, "OpenCL C 1.0") || strstr(version, "OpenCL C 1.1"))
      default_std_opt = "-cl-std=CL1.1";
    else
      default_std_opt = "-cl-std=CL1.2";

    if (build_options_ptr == NULL)
    {
      snprintf(build_options, sizeof(build_options), "%s", default_std_opt);
      build_options_ptr = build_options;
    }
    else if (build_options[0] == '\0')
    {
      snprintf(build_options, sizeof(build_options), "%s", default_std_opt);
      build_options_ptr = build_options;
    }
    else
    {
      size_t len = strlen(build_options);
      snprintf(build_options + len, sizeof(build_options) - len, " %s", default_std_opt);
      build_options_ptr = build_options;
    }
  }

  /* Matrix-step tuning options (see hoohash_build_options): all kernels use
   * the same work-group path. */
  resource->wg_limit = 0;
  resource->hoohash_fast = 0;
  resource->hoohash_r4 = 0;
  if (strcmp(kernel_name, "Hoohash_hash") == 0 || strcmp(kernel_name, "Pepepow_hash") == 0 ||
      strcmp(kernel_name, "HoohashV2_hash") == 0)
  {
    if (!build_options_ptr)
      build_options[0] = '\0';
    if (!hoohash_build_options(resource, kernel_name, !ctx->config->hoohash_exact, build_options,
                               sizeof(build_options)))
    {
      fprintf(stderr, "Build options too long for %s\n", resource->device_name);
      clReleaseProgram(resource->program);
      resource->program = NULL;
      return CL_INVALID_BUILD_OPTIONS;
    }
    build_options_ptr = build_options;
    /* The table's type follows hoohash_fast / hoohash_r4: upload it again for this build. */
    resource->cache_matrix_valid = 0;
  }

  err = clBuildProgram(resource->program, 1, &resource->device, build_options_ptr, NULL, NULL);
  if (err != CL_SUCCESS)
  {
    cl_build_status build_status = 0;
    size_t log_size = 0;
    size_t opts_size = 0;
    (void)clGetProgramBuildInfo(resource->program, resource->device, CL_PROGRAM_BUILD_STATUS,
                                sizeof(build_status), &build_status, NULL);
    (void)clGetProgramBuildInfo(resource->program, resource->device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
    (void)clGetProgramBuildInfo(resource->program, resource->device, CL_PROGRAM_BUILD_OPTIONS, 0, NULL, &opts_size);

    char *log = NULL;
    char *opts = NULL;
    if (log_size > 0)
    {
      log = malloc(log_size + 1);
      if (log)
      {
        memset(log, 0, log_size + 1);
        (void)clGetProgramBuildInfo(resource->program, resource->device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        log[log_size] = '\0';
      }
    }
    if (opts_size > 0)
    {
      opts = malloc(opts_size + 1);
      if (opts)
      {
        memset(opts, 0, opts_size + 1);
        (void)clGetProgramBuildInfo(resource->program, resource->device, CL_PROGRAM_BUILD_OPTIONS, opts_size, opts, NULL);
        opts[opts_size] = '\0';
      }
    }

    fprintf(stderr,
            "Build failed for %s (vendor=%s, platform=%s, version=%s) with options '%s' (driver options: '%s') status=%d err=%d\n",
            resource->device_name,
            vendor[0] ? vendor : "(unknown)",
            platform_name[0] ? platform_name : "(unknown)",
            platform_version[0] ? platform_version : "(unknown)",
            build_options_ptr ? build_options_ptr : "(null)",
            opts ? opts : "(unknown)",
            (int)build_status,
            (int)err);
    if (log && log[0])
    {
      fprintf(stderr, "OpenCL build log (%zu bytes):\n%s\n", log_size, log);
    }
    else
    {
      fprintf(stderr, "OpenCL build log is empty (reported size=%zu).\n", log_size);
    }
    free(log);
    free(opts);
    clReleaseProgram(resource->program);
    resource->program = NULL;
    return err;
  }

  // List available kernels to debug CL_INVALID_KERNEL_NAME
  cl_uint num_kernels;
  err = clCreateKernelsInProgram(resource->program, 0, NULL, &num_kernels);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Failed to query kernels: %d\n", err);
  }
  else
  {
    cl_kernel *kernels = malloc(sizeof(cl_kernel) * num_kernels);
    err = clCreateKernelsInProgram(resource->program, num_kernels, kernels, NULL);
    if (err == CL_SUCCESS)
    {
      for (cl_uint i = 0; i < num_kernels; i++)
      {
        char kernel_name_buf[256];
        clGetKernelInfo(kernels[i], CL_KERNEL_FUNCTION_NAME, sizeof(kernel_name_buf), kernel_name_buf, NULL);
        // printf("Kernel %u: %s\n", i, kernel_name_buf);
        clReleaseKernel(kernels[i]);
      }
    }
    free(kernels);
  }

  // Create kernel
  resource->kernel = clCreateKernel(resource->program, kernel_name, &err);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Kernel creation failed for %s: %d\n", resource->device_name, err);
    clReleaseProgram(resource->program);
    resource->program = NULL;
    return err;
  }

  resource->kernel_num_args = 0;
  (void)clGetKernelInfo(resource->kernel, CL_KERNEL_NUM_ARGS, sizeof(resource->kernel_num_args),
                        &resource->kernel_num_args, NULL);

  err = calculate_work_sizes(ctx, resource);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Calculate worksizes failed for %s: %d\n", resource->device_name, err);
    clReleaseProgram(resource->program);
    resource->program = NULL;
    return err;
  }

  resource->debug_telemetry = (ctx->config->debug == 1);
  if (!resource->quiet_build)
    printf("Kernel %s compiled for %s\n", kernel_name, resource->device_name);
  return CL_SUCCESS;
}

cl_int opencl_reinit_device(StratumContext *ctx, OpenCLResources *resource, const unsigned char *kernel, unsigned int kernel_length, const char *kernel_name, const char **required_extensions, size_t num_required_extensions)
{
  if (!resource)
    return CL_INVALID_VALUE;

  cleanup_opencl_resources(resource);

  cl_int err = opencl_create_device_objects(resource);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "OpenCL reset: device setup failed for %s: %d\n", resource->device_name, err);
    goto fail;
  }

  err = compile_opencl_kernel_from_xxd_header(ctx, resource, kernel, kernel_length, kernel_name, required_extensions, num_required_extensions);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "OpenCL reset: kernel compile failed for %s: %d\n", resource->device_name, err);
    goto fail;
  }

  return CL_SUCCESS;

fail:
  cleanup_opencl_resources(resource);
  return err;
}

cl_int load_opencl_kernel_binary(StratumContext *ctx, OpenCLResources *resource, const char *binary_filename, const char *kernel_name)
{
  cl_int err;
  FILE *file = fopen(binary_filename, "rb");
  if (!file)
  {
    fprintf(stderr, "Failed to open %s: %s\n", binary_filename, strerror(errno));
    return CL_INVALID_VALUE;
  }

  fseek(file, 0, SEEK_END);
  size_t binary_size = ftell(file);
  rewind(file);
  unsigned char *binary = malloc(binary_size);
  if (!binary || fread(binary, 1, binary_size, file) != binary_size)
  {
    fprintf(stderr, "Failed to read %s\n", binary_filename);
    fclose(file);
    free(binary);
    return CL_INVALID_VALUE;
  }
  fclose(file);

  resource->program = clCreateProgramWithBinary(resource->context, 1, &resource->device, &binary_size, (const unsigned char **)&binary, NULL, &err);
  free(binary);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Program creation failed for %s: %d\n", resource->device_name, err);
    return err;
  }

  resource->wg_limit = 0; /* unknown build options */
  err = clBuildProgram(resource->program, 1, &resource->device, NULL, NULL, NULL);
  if (err != CL_SUCCESS)
  {
    char log[2048];
    clGetProgramBuildInfo(resource->program, resource->device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
    fprintf(stderr, "Build failed for %s: %s\n", resource->device_name, log);
    clReleaseProgram(resource->program);
    resource->program = NULL;
    return err;
  }

  resource->kernel = clCreateKernel(resource->program, kernel_name, &err);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Kernel creation failed for %s: %d\n", resource->device_name, err);
    clReleaseProgram(resource->program);
    resource->program = NULL;
    return err;
  }
  resource->kernel_num_args = 0;
  (void)clGetKernelInfo(resource->kernel, CL_KERNEL_NUM_ARGS, sizeof(resource->kernel_num_args),
                        &resource->kernel_num_args, NULL);
  err = calculate_work_sizes(ctx, resource);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Calculate worksizes failed for %s: %d\n", resource->device_name, err);
    clReleaseProgram(resource->program);
    resource->program = NULL;
    return err;
  }
  printf("Kernel %s loaded for %s\n", kernel_name, resource->device_name);
  return CL_SUCCESS;
}

/*
 * Enqueue a non-blocking write of `size` bytes only if they differ from what
 * the device already holds. The host copy lives in the resource (`cache`), so
 * it stays valid until the queue drains; every launch ends with a blocking
 * read, which guarantees that.
 */
static cl_int write_if_changed(OpenCLResources *resource, cl_mem buf, void *cache,
                               const void *src, size_t size, int *valid)
{
  if (*valid && memcmp(cache, src, size) == 0)
    return CL_SUCCESS;
  memcpy(cache, src, size);
  cl_int err = clEnqueueWriteBuffer(resource->queue, buf, CL_FALSE, 0, size, cache, 0, NULL, NULL);
  *valid = (err == CL_SUCCESS);
  return err;
}

/*
 * Upload the job matrix and its linear-term table when the matrix changes:
 * table[16 * k + v] = (mat[k] * HOOHASH_DIVIDER) * v for v = 0..15, the
 * reference's `mat[i][j] * divider * (double)vector[j]` (evaluated left to
 * right). Plain IEEE double multiplies on the host round exactly like the
 * reference, so the hash is unchanged. The kernel's linear step is then one
 * table load and one add, with no fp64 multiply.
 * The HOOHASH_FAST kernel reads the same terms in units of 2^-22, rounded to
 * nearest, mod 2^32 (cl_uint; hf_linear_term in algorithms/GPU/hoohash_fast.h),
 * from the same buffer (half its size). The padding row is zero as well.
 */
#define HOOHASH_DIVIDER 0.0001
/* matrix_scaled_buf is allocated for cache_matrix_scaled; the fixed-point
 * table, in either layout, must fit in it. */
_Static_assert(sizeof(((OpenCLResources *)0)->cache_matrix_fixed) <=
                   sizeof(((OpenCLResources *)0)->cache_matrix_scaled),
               "fixed-point table larger than the device buffer");
static cl_int upload_matrix_if_changed(OpenCLResources *resource, double matrix[64][64])
{
  if (resource->cache_matrix_valid &&
      memcmp(resource->cache_matrix, matrix, sizeof(resource->cache_matrix)) == 0)
    return CL_SUCCESS;
  memcpy(resource->cache_matrix, matrix, sizeof(resource->cache_matrix));
  for (size_t k = 0; k < 64 * 64; k++)
  {
    double scaled = resource->cache_matrix[k] * HOOHASH_DIVIDER;
    for (int v = 0; v < 16; v++)
    {
      double term = scaled * (double)v;
      resource->cache_matrix_scaled[16 * k + v] = term;
      /* term * 2^22 < 2^33 (term <= 1500): exact scaling, then round. */
      cl_uint fixed = (cl_uint)(uint64_t)(term * 4194304.0 + 0.5);
      if (resource->hoohash_r4)
      {
        /* Four-row layout (HoohashMatrixMultiplicationWG4): chain r = k / 1024
         * runs rows 16r..16r+15; column J = k mod 1024 holds its 4 chains'
         * terms side by side: [(16 * J + v) * 4 + r]. Columns 1024..1151
         * repeat columns 0..127 (the fix-up pass of rows 0, 1 and 16r, 16r+1). */
        size_t J = k & 1023, r = k >> 10;
        resource->cache_matrix_fixed[(16 * J + v) * 4 + r] = fixed;
        if (J < 128)
          resource->cache_matrix_fixed[(16 * (J + 1024) + v) * 4 + r] = fixed;
      }
      else
        resource->cache_matrix_fixed[16 * k + v] = fixed;
    }
  }
  /* Zero padding after the table: the kernels may prefetch one column (or
   * step 4096) past the end. */
  size_t fixed_uints = resource->hoohash_r4 ? HOOHASH_R4_TAB_UINTS : 64 * 64 * 16 + 16;
  memset(resource->cache_matrix_fixed + (resource->hoohash_r4 ? 1152 * 64 : 64 * 64 * 16), 0,
         (resource->hoohash_r4 ? 64 : 16) * sizeof(cl_uint));
  cl_int err = clEnqueueWriteBuffer(resource->queue, resource->matrix_buf, CL_FALSE, 0,
                                    sizeof(resource->cache_matrix), resource->cache_matrix, 0, NULL, NULL);
  if (resource->hoohash_fast)
    err |= clEnqueueWriteBuffer(resource->queue, resource->matrix_scaled_buf, CL_FALSE, 0,
                                fixed_uints * sizeof(cl_uint), resource->cache_matrix_fixed, 0, NULL, NULL);
  else
    err |= clEnqueueWriteBuffer(resource->queue, resource->matrix_scaled_buf, CL_FALSE, 0,
                                sizeof(resource->cache_matrix_scaled), resource->cache_matrix_scaled, 0, NULL, NULL);
  resource->cache_matrix_valid = (err == CL_SUCCESS);
  return err;
}

static void invalidate_input_cache(OpenCLResources *resource)
{
  resource->cache_prev_header_valid = 0;
  resource->cache_pepepow_header_valid = 0;
  resource->cache_timestamp_valid = 0;
  resource->cache_target_valid = 0;
  resource->cache_matrix_valid = 0;
}

/* Zero the result slot, launch, and read the result back (the only sync point). */
static cl_int launch_and_read(OpenCLResources *resource, cl_ulong global_work_size,
                              cl_ulong local_work_size, OpenCLResult *result)
{
  static const cl_uchar zero_result[OPENCL_RESULT_WIRE_SIZE] = {0};
  cl_int err = clEnqueueWriteBuffer(resource->queue, resource->result_buf, CL_FALSE,
                                    0, OPENCL_RESULT_WIRE_SIZE, zero_result, 0, NULL, NULL);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Result buffer write failed for %s: %d\n", resource->device_name, err);
    return err;
  }

  size_t global = (size_t)global_work_size;
  size_t local = (size_t)local_work_size;
  err = clEnqueueNDRangeKernel(resource->queue, resource->kernel, 1, NULL,
                               &global, &local, 0, NULL, NULL);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Kernel execution failed for %s: %d\n", resource->device_name, err);
    sleep_ms(1000);
    return err;
  }

  // Blocking read on an in-order queue: waits for the uploads and the kernel.
  memset(result, 0, sizeof(*result));
  err = clEnqueueReadBuffer(resource->queue, resource->result_buf, CL_TRUE,
                            0, OPENCL_RESULT_WIRE_SIZE, result, 0, NULL, NULL);
  if (err != CL_SUCCESS)
    fprintf(stderr, "Read failed for %s: %d\n", resource->device_name, err);
  return err;
}

cl_int run_opencl_hoohash_kernel(OpenCLResources *resource, cl_ulong global_work_size, cl_ulong local_work_size,
                                 unsigned char *previous_header, unsigned char *target,
                                 double matrix[64][64], cl_long timestamp,
                                 cl_ulong start_nonce, OpenCLResult *result)
{
  cl_int err = CL_SUCCESS;

  // Validate inputs
  if (!resource || !previous_header || !target || !matrix || !result)
  {
    fprintf(stderr, "Invalid input pointers for %s\n",
            resource ? resource->device_name : "unknown");
    return CL_INVALID_VALUE;
  }

  // double[64][64] is contiguous row-major, the layout the kernel expects.
  err = write_if_changed(resource, resource->previous_header_buf, resource->cache_prev_header,
                         previous_header, DOMAIN_HASH_SIZE, &resource->cache_prev_header_valid);
  err |= write_if_changed(resource, resource->timestamp_buf, &resource->cache_timestamp,
                          &timestamp, sizeof(cl_long), &resource->cache_timestamp_valid);
  err |= upload_matrix_if_changed(resource, matrix);
  err |= write_if_changed(resource, resource->target_buf, resource->cache_target,
                          target, DOMAIN_HASH_SIZE, &resource->cache_target_valid);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Buffer write failed for %s: %d\n", resource->device_name, err);
    invalidate_input_cache(resource);
    sleep_ms(1000);
    return err;
  }

  // Set kernel arguments (assumes kernel signature expects matrix as __global const double *matrix)
  err = clSetKernelArg(resource->kernel, 0, sizeof(cl_ulong), &local_work_size);
  err |= clSetKernelArg(resource->kernel, 1, sizeof(cl_ulong), &start_nonce);
  err |= clSetKernelArg(resource->kernel, 2, sizeof(cl_mem), &resource->previous_header_buf);
  err |= clSetKernelArg(resource->kernel, 3, sizeof(cl_mem), &resource->timestamp_buf);
  err |= clSetKernelArg(resource->kernel, 4, sizeof(cl_mem), &resource->matrix_buf);
  err |= clSetKernelArg(resource->kernel, 5, sizeof(cl_mem), &resource->target_buf);
  err |= clSetKernelArg(resource->kernel, 6, sizeof(cl_mem), &resource->result_buf);
  err |= clSetKernelArg(resource->kernel, 7, sizeof(cl_mem), &resource->matrix_scaled_buf);
  // 0 = the kernel's compiled NL_BATCH_WG. Kernels from older .cl files
  // (--opencl-kernel) have no such argument.
  if (resource->kernel_num_args > 8)
    err |= clSetKernelArg(resource->kernel, 8, sizeof(cl_uint), &resource->nl_batch_wg);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Setting kernel arguments failed for %s: %d\n", resource->device_name, err);
    return err;
  }

  err = launch_and_read(resource, global_work_size, local_work_size, result);
  if (err != CL_SUCCESS)
  {
    invalidate_input_cache(resource);
    return err;
  }

  maybe_unload_opencl_compiler(resource);
  if (resource->debug_telemetry)
    log_opencl_cache_telemetry(resource);

  return CL_SUCCESS;
}

void cleanup_opencl_resources(OpenCLResources *resource)
{
  if (!resource)
    return;

  if (resource->previous_header_buf)
    clReleaseMemObject(resource->previous_header_buf);
  if (resource->timestamp_buf)
    clReleaseMemObject(resource->timestamp_buf);
  if (resource->matrix_buf)
    clReleaseMemObject(resource->matrix_buf);
  if (resource->matrix_scaled_buf)
    clReleaseMemObject(resource->matrix_scaled_buf);
  if (resource->target_buf)
    clReleaseMemObject(resource->target_buf);
  if (resource->result_buf)
    clReleaseMemObject(resource->result_buf);
  if (resource->pepepow_header_buf)
    clReleaseMemObject(resource->pepepow_header_buf);
  if (resource->kernel)
    clReleaseKernel(resource->kernel);
  if (resource->program)
    clReleaseProgram(resource->program);
  if (resource->queue)
    clReleaseCommandQueue(resource->queue);
  if (resource->context)
    clReleaseContext(resource->context);
  resource->previous_header_buf = NULL;
  resource->timestamp_buf = NULL;
  resource->matrix_buf = NULL;
  resource->matrix_scaled_buf = NULL;
  resource->target_buf = NULL;
  resource->result_buf = NULL;
  resource->pepepow_header_buf = NULL;
  resource->kernel = NULL;
  resource->program = NULL;
  resource->queue = NULL;
  resource->context = NULL;
  // Device buffers are gone; force a full upload on the next launch.
  invalidate_input_cache(resource);
}

void cleanup_all_opencl_gpus(OpenCLResources *resources, cl_uint device_count)
{
  if (!resources)
    return;
  for (cl_uint i = 0; i < device_count; i++)
  {
    cleanup_opencl_resources(&resources[i]);
  }
  free(resources);
}

cl_int run_opencl_pepepow_kernel(OpenCLResources *resource, cl_ulong global_work_size, cl_ulong local_work_size,
                                 unsigned char *header_template, unsigned char *target,
                                 double matrix[64][64],
                                 cl_ulong start_nonce, OpenCLResult *result)
{
  cl_int err = CL_SUCCESS;

  if (!resource || !header_template || !target || !matrix || !result)
  {
    fprintf(stderr, "Invalid input pointers for %s\n",
            resource ? resource->device_name : "unknown");
    return CL_INVALID_VALUE;
  }

  err = write_if_changed(resource, resource->pepepow_header_buf, resource->cache_pepepow_header,
                         header_template, 80, &resource->cache_pepepow_header_valid);
  err |= upload_matrix_if_changed(resource, matrix);
  err |= write_if_changed(resource, resource->target_buf, resource->cache_target,
                          target, DOMAIN_HASH_SIZE, &resource->cache_target_valid);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Buffer write failed for %s: %d\n", resource->device_name, err);
    invalidate_input_cache(resource);
    sleep_ms(1000);
    return err;
  }

  // Set kernel arguments:
  //   0: local_work_size, 1: start_nonce, 2: header_template,
  //   3: matrix,          4: target,      5: result, 6: matrix_scaled
  err = clSetKernelArg(resource->kernel, 0, sizeof(cl_ulong), &local_work_size);
  err |= clSetKernelArg(resource->kernel, 1, sizeof(cl_ulong), &start_nonce);
  err |= clSetKernelArg(resource->kernel, 2, sizeof(cl_mem), &resource->pepepow_header_buf);
  err |= clSetKernelArg(resource->kernel, 3, sizeof(cl_mem), &resource->matrix_buf);
  err |= clSetKernelArg(resource->kernel, 4, sizeof(cl_mem), &resource->target_buf);
  err |= clSetKernelArg(resource->kernel, 5, sizeof(cl_mem), &resource->result_buf);
  err |= clSetKernelArg(resource->kernel, 6, sizeof(cl_mem), &resource->matrix_scaled_buf);
  // 7: NL_BATCH_WG (0 = the kernel's compiled value); older .cl files lack it.
  if (resource->kernel_num_args > 7)
    err |= clSetKernelArg(resource->kernel, 7, sizeof(cl_uint), &resource->nl_batch_wg);
  if (err != CL_SUCCESS)
  {
    fprintf(stderr, "Setting kernel arguments failed for %s: %d\n", resource->device_name, err);
    return err;
  }

  err = launch_and_read(resource, global_work_size, local_work_size, result);
  if (err != CL_SUCCESS)
    invalidate_input_cache(resource);
  return err;
}
