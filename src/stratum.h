#define _POSIX_C_SOURCE 200809L
#ifndef STRATUM_H
#define STRATUM_H
#include <assert.h>
#include <json-c/json.h>
#include <signal.h>
#include <time.h>
#include <stdlib.h>
#include <stdio.h>
#include <malloc.h>
#ifndef _WIN32
#include <pthread.h>
#include <unistd.h>
#include <endian.h>
#include <netdb.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#else
#include <winsock2.h>
#include <ws2tcpip.h>
#include <pthread.h>
// Fallback for endian macros
#ifndef __LITTLE_ENDIAN
#define __LITTLE_ENDIAN 1234
#endif
#ifndef __BIG_ENDIAN
#define __BIG_ENDIAN 4321
#endif
#ifndef __BYTE_ORDER
#define __BYTE_ORDER __LITTLE_ENDIAN
#endif
#endif
#include <stdbool.h>
#include <string.h>
#include <openssl/ssl.h>
#include <openssl/err.h>
#include "config.h"
#include "datatypes.h"
#include "reporting.h"
#include "miner-hoohash.h"

#define BUFFER_SIZE 16384

typedef struct StratumContext StratumContext;
typedef struct OpenCLResources OpenCLResources;
typedef struct HashrateDisplay HashrateDisplay;
typedef struct MiningState MiningState;
typedef struct CudaResources CudaResources;
typedef struct HoominerConfig HoominerConfig;
typedef struct StratumConfig StratumConfig;

struct StratumContext
{
  char *version;
  volatile int running;
  int sockfd;
  SSL *ssl;         // SSL connection object
  SSL_CTX *ssl_ctx; // SSL context
  int use_ssl;      // Current connection is TLS; never fall back to plaintext writes
  // Serializes writes from mining threads and SSL_read in the receive thread.
  // OpenSSL does not allow concurrent operations on one SSL object.
  pthread_mutex_t io_mutex;
  const char *worker;
  int current_stratum_index;
  // Live connection state for the API.
  volatile int active_pool_index; // index into config->stratum_urls of the current connection, -1 if none
  volatile int pool_connected;    // subscribed and authorized
  volatile int devfee_active;     // current connection mines the developer fee
  volatile time_t connected_since;
  volatile int reconnects;        // connections opened after the first one
  int disable_cpu;
  int disable_gpu;
  unsigned int cpu_device_count;
  unsigned int opencl_device_count;
  unsigned int cuda_device_count;
  OpenCLResources *opencl_resources;
  CudaResources *cuda_resources;
  HashrateDisplay *hd;
  MiningState *ms;
  pthread_t recv_thread;
  int recv_thread_created;
  IntFifo mining_submit_fifo; // device of every share the pool has not answered yet, in send order
  pthread_mutex_t submit_mutex; // keeps that order equal to the order on the wire
  HoominerConfig *config;
};

StratumContext *init_stratum_context();
void *stratum_receive_thread(void *arg);
int start_stratum_connection(StratumContext *ctx, HoominerConfig *config, const char *username);
int stratum_subscribe(int sockfd, StratumContext *ctx, SSL *ssl);
int stratum_authenticate(int sockfd, const char *username, const char *password, SSL *ssl);
int connect_to_stratum_server(const char *hostname, int port);
int stratum_send(StratumContext *ctx, const char *buf, size_t len);
int stratum_send_share(StratumContext *ctx, const char *buf, size_t len, int reporting_index);
int init_ssl_connection(StratumContext *ctx);
void process_stratum_message(json_object *message, StratumContext *ctx, MiningState *ms);
void free_stratum_context(StratumContext *ctx);

#endif