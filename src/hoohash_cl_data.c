#include "hoohash_cl.h"

/* Defines Hoohash_cl / Hoohash_cl_len */
#include "hoohash_cl_data.inc"

#include <stdio.h>
#include <stdlib.h>

const unsigned char *hoohash_cl_source = Hoohash_cl;
unsigned int hoohash_cl_source_len = sizeof(Hoohash_cl);

int hoohash_cl_load_file(const char *path)
{
  FILE *f = fopen(path, "rb");
  if (!f)
  {
    fprintf(stderr, "Cannot open OpenCL kernel file %s\n", path);
    return 1;
  }
  if (fseek(f, 0, SEEK_END) != 0)
  {
    fclose(f);
    return 1;
  }
  long size = ftell(f);
  rewind(f);
  if (size <= 0)
  {
    fprintf(stderr, "OpenCL kernel file %s is empty\n", path);
    fclose(f);
    return 1;
  }
  unsigned char *buf = malloc((size_t)size);
  if (!buf || fread(buf, 1, (size_t)size, f) != (size_t)size)
  {
    fprintf(stderr, "Cannot read OpenCL kernel file %s\n", path);
    free(buf);
    fclose(f);
    return 1;
  }
  fclose(f);
  /* Kept for the life of the process: devices may be rebuilt on reset. */
  hoohash_cl_source = buf;
  hoohash_cl_source_len = (unsigned int)size;
  printf("Using OpenCL kernel from %s (%ld bytes)\n", path, size);
  return 0;
}
