#include "api.h"
#include <string.h>
#include <time.h>

static enum MHD_Result send_json(struct MHD_Connection *connection, unsigned int status, const char *body)
{
  struct MHD_Response *response = MHD_create_response_from_buffer(strlen(body), (void *)body, MHD_RESPMEM_MUST_COPY);
  if (!response)
    return MHD_NO;
  MHD_add_response_header(response, "Content-Type", "application/json");
  enum MHD_Result ret = MHD_queue_response(connection, status, response);
  MHD_destroy_response(response);
  return ret;
}

// Settings that change mining may only come from this computer, whatever --api-bind says.
static bool client_is_local(struct MHD_Connection *connection)
{
  const union MHD_ConnectionInfo *info = MHD_get_connection_info(connection, MHD_CONNECTION_INFO_CLIENT_ADDRESS);
  if (!info || !info->client_addr)
    return false;
  if (info->client_addr->sa_family == AF_INET)
  {
    const struct sockaddr_in *a = (const struct sockaddr_in *)info->client_addr;
    return (ntohl(a->sin_addr.s_addr) >> 24) == 127;
  }
  if (info->client_addr->sa_family == AF_INET6)
  {
    const struct sockaddr_in6 *a = (const struct sockaddr_in6 *)info->client_addr;
    static const unsigned char loopback[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    static const unsigned char mapped127[13] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 127};
    return memcmp(&a->sin6_addr, loopback, 16) == 0 || memcmp(&a->sin6_addr, mapped127, 13) == 0;
  }
  return false;
}

static enum MHD_Result send_intensity(struct MHD_Connection *connection, StratumContext *ctx)
{
  char body[96];
  snprintf(body, sizeof(body), "{\"cpu_intensity\": %d, \"gpu_intensity\": %d}",
           ctx->config->cpu_intensity, ctx->config->gpu_intensity);
  return send_json(connection, MHD_HTTP_OK, body);
}

/*
 * POST /intensity?cpu=<1-100>&gpu=<1-100>: change the duty cycle while mining.
 * Either argument may be left out. GET /intensity reports the current values.
 */
static enum MHD_Result handle_intensity_post(struct MHD_Connection *connection, StratumContext *ctx)
{
  if (!client_is_local(connection))
    return send_json(connection, MHD_HTTP_FORBIDDEN, "{\"error\": \"Only allowed from this computer\"}");
  const char *names[2] = {"cpu", "gpu"};
  volatile int *targets[2] = {&ctx->config->cpu_intensity, &ctx->config->gpu_intensity};
  int values[2] = {-1, -1};
  for (int k = 0; k < 2; k++)
  {
    const char *arg = MHD_lookup_connection_value(connection, MHD_GET_ARGUMENT_KIND, names[k]);
    if (!arg)
      continue;
    char *end = NULL;
    long v = strtol(arg, &end, 10);
    if (end == arg || *end != '\0' || v < 1 || v > 100)
      return send_json(connection, MHD_HTTP_BAD_REQUEST, "{\"error\": \"cpu and gpu must be whole numbers from 1 to 100\"}");
    values[k] = (int)v;
  }
  for (int k = 0; k < 2; k++)
  {
    if (values[k] >= 0 && *targets[k] != values[k])
    {
      *targets[k] = values[k];
      printf("%s intensity set to %d%%\n", k == 0 ? "CPU" : "GPU", values[k]);
    }
  }
  return send_intensity(connection, ctx);
}

// Callback for handling HTTP requests
static enum MHD_Result request_handler(void *cls, struct MHD_Connection *connection,
                                       const char *url, const char *method,
                                       const char *version, const char *upload_data,
                                       size_t *upload_data_size, void **con_cls)
{
  StratumContext *ctx = (StratumContext *)cls;

  struct MHD_Response *response;
  enum MHD_Result ret;
  char *json_response;

  if (strcmp(method, "POST") == 0)
  {
    // MHD calls back once for the headers, then for any body; answer after the body.
    static int request_marker;
    if (*con_cls == NULL)
    {
      *con_cls = &request_marker;
      return MHD_YES;
    }
    if (*upload_data_size != 0)
    {
      *upload_data_size = 0; // no body is expected; ignore it
      return MHD_YES;
    }
    if (strcmp(url, "/intensity") == 0)
      return handle_intensity_post(connection, ctx);
    return send_json(connection, MHD_HTTP_NOT_FOUND, "{\"error\": \"Not found\"}");
  }
  if (strcmp(method, "GET") == 0 && strcmp(url, "/intensity") == 0)
    return send_intensity(connection, ctx);

  // Handle GET request
  if (strcmp(method, "GET") == 0)
  {
    if (strcmp(url, "/api/hello") == 0)
    {
      // Include server name and request count in response
      json_response = malloc(128);
      snprintf(json_response, 128, "{\"message\": \"Hello from Hoominer\"}");
      response = MHD_create_response_from_buffer(strlen(json_response),
                                                 json_response,
                                                 MHD_RESPMEM_MUST_FREE);
      MHD_add_response_header(response, "Content-Type", "application/json");
      ret = MHD_queue_response(connection, MHD_HTTP_OK, response);
      MHD_destroy_response(response);
      return ret;
    }
    if (strcmp(url, "/gpu") == 0)
    {
      struct json_object *root = json_object_new_object();

      // busids array
      struct json_object *busid_array = json_object_new_array();
      if (ctx->config->disable_cpu == false)
      {
        json_object_array_add(busid_array, json_object_new_string("cpu"));
      }
      if (ctx->config->disable_gpu == false)
      {
        if (ctx->config->disable_opencl == false)
        {
          for (unsigned int i = 0; i < ctx->opencl_device_count; i++)
          {
            json_object_array_add(busid_array, json_object_new_int(ctx->opencl_resources[i].pci_bus_id));
          }
        }
        if (ctx->config->disable_cuda == false)
        {
          for (unsigned int i = 0; i < ctx->cuda_device_count; i++)
          {
            json_object_array_add(busid_array, json_object_new_int(ctx->cuda_resources[i].pci_bus_id));
          }
        }
      }
      json_object_object_add(root, "busid", busid_array);

      struct json_object *hash_array = json_object_new_array();
      for (uint32_t i = 0; i < ctx->hd->device_count; i++)
      {
        json_object_array_add(hash_array, json_object_new_int64((int64_t)ctx->hd->devices[i]->hashrate));
      }
      json_object_object_add(root, "hash", hash_array);
      struct json_object *units_string = json_object_new_string("hs");
      json_object_object_add(root, "units", units_string);

      struct json_object *air_object = json_object_new_array();

      json_object_object_add(root, "air", air_object);
      int64_t all_accepted = 0;
      for (uint32_t i = 0; i < ctx->hd->device_count; i++)
      {
        all_accepted += ctx->hd->devices[i]->accepted;
      }

      int64_t all_rejected = 0;
      for (uint32_t i = 0; i < ctx->hd->device_count; i++)
      {
        all_rejected += ctx->hd->devices[i]->stales + ctx->hd->devices[i]->rejected;
      }
      json_object_array_add(air_object, json_object_new_int64(all_accepted));
      json_object_array_add(air_object, json_object_new_int(0));
      json_object_array_add(air_object, json_object_new_int64(all_rejected));

      struct json_object *shares_object = json_object_new_object();
      struct json_object *accepted_shares = json_object_new_array();
      struct json_object *rejected_shares = json_object_new_array();
      struct json_object *invalid_shares = json_object_new_array();

      for (uint32_t i = 0; i < ctx->hd->device_count; i++)
      {
        json_object_array_add(accepted_shares, json_object_new_int64((int64_t)ctx->hd->devices[i]->accepted));
      }

      for (uint32_t i = 0; i < ctx->hd->device_count; i++)
      {
        json_object_array_add(rejected_shares, json_object_new_int64((int64_t)(ctx->hd->devices[i]->stales + ctx->hd->devices[i]->rejected)));
      }

      for (uint32_t i = 0; i < ctx->hd->device_count; i++)
      {
        json_object_array_add(invalid_shares, json_object_new_int(0)); // Add tracking maybe later.
      }

      json_object_object_add(shares_object, "accepted", accepted_shares);
      json_object_object_add(shares_object, "rejected", rejected_shares);
      json_object_object_add(shares_object, "invalid", invalid_shares);
      json_object_object_add(root, "shares", shares_object);

      struct json_object *name_string = json_object_new_string("Hoominer");
      json_object_object_add(root, "miner_name", name_string);

      struct json_object *version_string = json_object_new_string(ctx->version);
      json_object_object_add(root, "miner_version", version_string);
      json_object_object_add(root, "uptime", json_object_new_int64((int64_t)(time(NULL) - ctx->hd->start_time)));

      /* Fields below were added after the HiveOS-compatible set above. */
      struct json_object *names = json_object_new_array();
      if (ctx->config->disable_cpu == false)
        json_object_array_add(names, json_object_new_string("CPU"));
      if (ctx->config->disable_gpu == false)
      {
        if (ctx->config->disable_opencl == false)
          for (unsigned int i = 0; i < ctx->opencl_device_count; i++)
            json_object_array_add(names, json_object_new_string(ctx->opencl_resources[i].device_name));
        if (ctx->config->disable_cuda == false)
          for (unsigned int i = 0; i < ctx->cuda_device_count; i++)
            json_object_array_add(names, json_object_new_string(ctx->cuda_resources[i].device_name));
      }
      json_object_object_add(root, "names", names);

      struct json_object *stale_shares = json_object_new_array();
      struct json_object *pool_rejected = json_object_new_array();
      double total_hashrate = 0.0;
      for (uint32_t i = 0; i < ctx->hd->device_count; i++)
      {
        json_object_array_add(stale_shares, json_object_new_int64((int64_t)ctx->hd->devices[i]->stales));
        json_object_array_add(pool_rejected, json_object_new_int64((int64_t)ctx->hd->devices[i]->rejected));
        total_hashrate += ctx->hd->devices[i]->hashrate;
      }
      json_object_object_add(shares_object, "stale", stale_shares);
      json_object_object_add(shares_object, "pool_rejected", pool_rejected);
      json_object_object_add(root, "total_hashrate", json_object_new_int64((int64_t)total_hashrate));
      json_object_object_add(root, "algorithm", json_object_new_string(ctx->config->algorithm));
      json_object_object_add(root, "user", json_object_new_string(ctx->config->username ? ctx->config->username : ""));
      json_object_object_add(root, "cpu_intensity", json_object_new_int(ctx->config->cpu_intensity));
      json_object_object_add(root, "gpu_intensity", json_object_new_int(ctx->config->gpu_intensity));

      struct json_object *pool = json_object_new_object();
      const int pool_index = ctx->active_pool_index;
      const int connected = ctx->pool_connected;
      if (pool_index >= 0 && pool_index < ctx->config->stratum_urls_num)
      {
        const struct StratumConfig *sc = &ctx->config->stratum_urls[pool_index];
        char url[600];
        snprintf(url, sizeof(url), "%s%s:%d", sc->ssl_enabled ? "stratum+ssl://" : "stratum+tcp://", sc->pool_ip, sc->pool_port);
        json_object_object_add(pool, "url", json_object_new_string(url));
      }
      else
      {
        json_object_object_add(pool, "url", NULL);
      }
      json_object_object_add(pool, "index", json_object_new_int(pool_index));
      json_object_object_add(pool, "count", json_object_new_int(ctx->config->stratum_urls_num));
      json_object_object_add(pool, "connected", json_object_new_boolean(connected));
      json_object_object_add(pool, "connected_seconds",
                             json_object_new_int64(connected && ctx->connected_since ? (int64_t)(time(NULL) - ctx->connected_since) : 0));
      json_object_object_add(pool, "devfee", json_object_new_boolean(ctx->devfee_active));
      json_object_object_add(pool, "reconnects", json_object_new_int(ctx->reconnects));
      double difficulty = 0.0;
      if (ctx->ms)
      {
        pthread_mutex_lock(&ctx->ms->target_mutex);
        difficulty = ctx->ms->share_difficulty;
        pthread_mutex_unlock(&ctx->ms->target_mutex);
      }
      json_object_object_add(pool, "difficulty", json_object_new_double(difficulty));
      json_object_object_add(root, "pool", pool);

      const char *json_str = json_object_to_json_string(root);
      char *json_response = strdup(json_str);
      json_object_put(root); // Free the JSON object
      if (!json_response)
      {
        return MHD_NO;
      }
      response = MHD_create_response_from_buffer(strlen(json_response), json_response, MHD_RESPMEM_MUST_FREE);
      MHD_add_response_header(response, "Content-Type", "application/json");
      ret = MHD_queue_response(connection, MHD_HTTP_OK, response);
      MHD_destroy_response(response);
      return ret;
    }

    // Handle unknown endpoints
    json_response = "{\"error\": \"Not found\"}";
    response = MHD_create_response_from_buffer(strlen(json_response),
                                               json_response,
                                               MHD_RESPMEM_MUST_COPY);
    MHD_add_response_header(response, "Content-Type", "application/json");
    ret = MHD_queue_response(connection, MHD_HTTP_NOT_FOUND, response);
    MHD_destroy_response(response);
    return ret;
  }

  // Method not allowed
  json_response = "{\"error\": \"Method not allowed\"}";
  response = MHD_create_response_from_buffer(strlen(json_response),
                                             json_response,
                                             MHD_RESPMEM_MUST_COPY);
  MHD_add_response_header(response, "Content-Type", "application/json");
  ret = MHD_queue_response(connection, MHD_HTTP_METHOD_NOT_ALLOWED, response);
  MHD_destroy_response(response);
  return ret;
}

struct MHD_Daemon *start_api(struct StratumContext *ctx, struct HoominerConfig *config)
{
  struct MHD_Daemon *daemon;
  const char *bind = config->api_bind;
  if (bind && (!bind[0] || !strcmp(bind, "0.0.0.0") || !strcmp(bind, "*")))
    bind = NULL; // all interfaces, the default
  if (bind && !strcmp(bind, "localhost"))
    bind = "127.0.0.1";

  if (bind)
  {
    // MHD only reads the address while binding, but keep it alive for the daemon anyway.
    static struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((unsigned short)config->api_port);
    if (inet_pton(AF_INET, bind, &addr.sin_addr) != 1)
    {
      printf("Failed to start API: --api-bind expects an IPv4 address such as 127.0.0.1, got '%s'\n", bind);
      return NULL;
    }
    daemon = MHD_start_daemon(MHD_USE_INTERNAL_POLLING_THREAD, config->api_port, NULL, NULL,
                              &request_handler, ctx, MHD_OPTION_SOCK_ADDR, (struct sockaddr *)&addr, MHD_OPTION_END);
  }
  else
  {
    daemon = MHD_start_daemon(MHD_USE_INTERNAL_POLLING_THREAD, config->api_port, NULL, NULL,
                              &request_handler, ctx, MHD_OPTION_END);
  }
  if (NULL == daemon)
  {
    printf("Failed to start API\n");
    return NULL;
  }

  printf("API running on %s:%d.\n", bind ? bind : "0.0.0.0", config->api_port);
  return daemon;
}

int stop_api(struct MHD_Daemon *daemon)
{
  MHD_stop_daemon(daemon);
  printf("API shutdown\n");
  return 0;
}