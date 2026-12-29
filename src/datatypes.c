#include "datatypes.h"

void init_int_fifo(IntFifo *q)
{
  pthread_mutex_init(&q->mutex, NULL);
  q->head = q->tail = q->count = 0;
}

void clear_int_fifo(IntFifo *q)
{
  pthread_mutex_lock(&q->mutex);
  q->head = q->tail = q->count = 0;
  pthread_mutex_unlock(&q->mutex);
}

int enqueue_int_fifo(IntFifo *q, int value)
{
  int ok = 0; // Full
  pthread_mutex_lock(&q->mutex);
  if (q->count < MAX)
  {
    q->data[q->tail] = value;
    q->tail = (q->tail + 1) % MAX;
    q->count++;
    ok = 1;
  }
  pthread_mutex_unlock(&q->mutex);
  return ok;
}

int dequeue_int_fifo(IntFifo *q, int *out)
{
  int ok = 0; // Empty
  pthread_mutex_lock(&q->mutex);
  if (q->count > 0)
  {
    *out = q->data[q->head];
    q->head = (q->head + 1) % MAX;
    q->count--;
    ok = 1;
  }
  pthread_mutex_unlock(&q->mutex);
  return ok;
}
