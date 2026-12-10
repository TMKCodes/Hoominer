#ifndef TARGET_H
#define TARGET_H
#include <stdint.h>
#include <gmp.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

double difficulty_from_target(uint8_t *target, size_t len);
uint8_t *target_from_pool_difficulty(double difficulty, size_t len);
int compare_target(uint8_t *hash, uint8_t *target, size_t len);
/* Bitcoin compact bits (nbits) to a 32-byte big-endian target. Returns 0 if invalid. */
int target_from_compact(uint32_t nbits, uint8_t out[32]);
/* out = floor(base / difficulty), capped at 2^256 - 1; base and out are 32-byte big-endian.
 * Returns 0 if difficulty <= 0. */
int target_from_base_and_difficulty(const uint8_t base[32], double difficulty, uint8_t out[32]);

#endif