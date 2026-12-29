#ifndef DATATYPES_H
#define DATATYPES_H
#include <stdio.h>
#include <pthread.h>

#define MAX 1000

/* Thread-safe: mining threads enqueue, the receive thread dequeues. */
typedef struct
{
  pthread_mutex_t mutex;
  int data[MAX];
  int head;
  int tail;
  int count;
} IntFifo;

void init_int_fifo(IntFifo *q);
int enqueue_int_fifo(IntFifo *q, int value);
int dequeue_int_fifo(IntFifo *q, int *out);
void clear_int_fifo(IntFifo *q);

#endif