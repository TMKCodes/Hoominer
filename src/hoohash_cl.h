#pragma once

/* OpenCL kernel source embedded via xxd.
 *
 * The actual definitions live in `src/hoohash_cl_data.c` (which includes the
 * generated `src/hoohash_cl_data.inc`). This header is safe to include from
 * multiple translation units.
 */

extern unsigned char Hoohash_cl[];
extern unsigned int Hoohash_cl_len;

/* Kernel source the miner compiles: the embedded copy above, or a file loaded
 * with hoohash_cl_load_file() (--opencl-kernel). Use these, not Hoohash_cl,
 * so kernel edits can be tested without rebuilding the binary. */
extern const unsigned char *hoohash_cl_source;
extern unsigned int hoohash_cl_source_len;

/* Replaces hoohash_cl_source with the contents of path. Returns 0 on success. */
int hoohash_cl_load_file(const char *path);
