#include "target.h"

static mpz_t max_target_static;
static int max_target_initialized = 0;
static mpz_t max_val_static;
static int max_val_initialized = 0;

double difficulty_from_target(uint8_t *target, size_t len)
{
  if (!max_val_initialized)
  {
    mpz_init(max_val_static);
    mpz_set_str(max_val_static, "00000000FFFF0000000000000000000000000000000000000000000000000000", 16);
    max_val_initialized = 1;
  }

  mpz_t target_val, quotient;
  mpz_init(target_val);
  mpz_init(quotient);

  mpz_import(target_val, len, 1, sizeof(uint8_t), 0, 0, target);
  // mpz_set_str(max_val, "00000000FFFF0000000000000000000000000000000000000000000000000000", 16);

  if (mpz_cmp_ui(target_val, 0) == 0)
  {
    mpz_clear(target_val);
    mpz_clear(quotient);
    return 0.0;
  }

  mpz_tdiv_q(quotient, max_val_static, target_val);
  double difficulty = mpz_get_d(quotient);

  mpz_clear(target_val);
  mpz_clear(quotient);
  return difficulty;
}

uint8_t *target_from_pool_difficulty(double difficulty, size_t len)
{
  if (difficulty <= 0)
    return NULL;

  if (!max_target_initialized)
  {
    mpz_init(max_target_static);
    mpz_set_str(max_target_static, "00000000FFFF0000000000000000000000000000000000000000000000000000", 16);
    max_target_initialized = 1;
  }

  mpz_t target;
  mpf_t diff_mpf, max_mpf;

  mpz_init(target);
  mpf_init2(diff_mpf, 512);
  mpf_init2(max_mpf, 512);

  // mpz_set_str(max_target, "00000000FFFF0000000000000000000000000000000000000000000000000000", 16);
  mpf_set_d(diff_mpf, difficulty);
  mpf_set_z(max_mpf, max_target_static);
  mpf_div(diff_mpf, max_mpf, diff_mpf);
  mpf_floor(diff_mpf, diff_mpf);
  mpz_set_f(target, diff_mpf);

  uint8_t *target_bytes = calloc(len, sizeof(uint8_t));
  if (!target_bytes)
    goto cleanup;

  size_t count;
  mpz_export(target_bytes, &count, 1, sizeof(uint8_t), 0, 0, target);
  if (target_bytes == NULL)
  {
    fprintf(stderr, "Invalid input: target_bytes=%p, len=%zd, count=%zd\n",
            (void *)target_bytes, len, count);
  }
  else if (count < len)
  {
    memmove(target_bytes + (len - count), target_bytes, count);
    memset(target_bytes, 0, len - count);
  }
  else if (count > len)
  {
    memmove(target_bytes, target_bytes + (count - len), len);
  }

  // printf("Computed Target: 0x");
  // for (int i = 0; i < len; i++)
  //   printf("%02x", target_bytes[i]);
  // printf("\nComputed Difficulty: %.6f\n", difficulty_from_target(target_bytes));

cleanup:
  mpz_clear(target);
  mpf_clear(diff_mpf);
  mpf_clear(max_mpf);
  return target_bytes;
}

int target_from_compact(uint32_t nbits, uint8_t out[32])
{
  memset(out, 0, 32);
  const uint32_t mantissa = nbits & 0x007FFFFF;
  const int exponent = (int)(nbits >> 24);
  if (mantissa == 0 || (nbits & 0x00800000)) /* zero or negative */
    return 0;
  /* target = mantissa * 256^(exponent - 3); out is big-endian. */
  for (int i = 0; i < 3; i++)
  {
    const uint8_t byte = (uint8_t)(mantissa >> (8 * (2 - i)));
    const int pos = 32 - exponent + i;
    if (pos < 0)
    {
      if (byte) /* does not fit in 256 bits */
        return 0;
    }
    else if (pos < 32)
      out[pos] = byte;
  }
  return 1;
}

int target_from_base_and_difficulty(const uint8_t base[32], double difficulty, uint8_t out[32])
{
  if (!(difficulty > 0))
    return 0;

  mpz_t base_z, target, max;
  mpf_t num, den;
  mpz_init(base_z);
  mpz_init(target);
  mpz_init(max);
  mpf_init2(num, 512);
  mpf_init2(den, 512);

  mpz_import(base_z, 32, 1, 1, 0, 0, base);
  mpf_set_z(num, base_z);
  mpf_set_d(den, difficulty);
  mpf_div(num, num, den);
  mpf_floor(num, num);
  mpz_set_f(target, num);

  mpz_setbit(max, 256);
  mpz_sub_ui(max, max, 1);
  if (mpz_cmp(target, max) > 0)
    mpz_set(target, max);

  size_t count = 0;
  uint8_t buf[32] = {0};
  mpz_export(buf, &count, 1, 1, 0, 0, target);
  memset(out, 0, 32);
  if (count > 0)
    memcpy(out + (32 - count), buf, count);

  mpz_clear(base_z);
  mpz_clear(target);
  mpz_clear(max);
  mpf_clear(num);
  mpf_clear(den);
  return 1;
}

int compare_target(uint8_t *hash, uint8_t *target, size_t len)
{
  for (size_t i = 0; i < len; i++)
  {
    size_t rev_idx = len - 1 - i;
    if (hash[rev_idx] > target[i])
      return 1;
    if (hash[rev_idx] < target[i])
      return -1;
  }
  return 0;
}