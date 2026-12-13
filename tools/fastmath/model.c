/*
 * CPU model of the fast Hoohash v1.1.0 matrix step (algorithms/GPU/hoohash_fast.h)
 * against the reference (algorithms/hoohash/hoohash.c, the same arithmetic).
 *
 *   model terms N     per-function error of ForComplex(x) * v * 1234 (units of 2^-22)
 *   model hashes N    wrong-hash rate: the 32 bytes that enter the final BLAKE3
 *                     (hashBytes ^ scaledValues), fast vs reference, on N random
 *                     first-pass hashes over 8 jobs (equal bytes = equal hash)
 *   model dump J NONCE  scaled bytes of one (job, first-pass seed) for GPU cross-checks
 *   model hashes4 N [ref]  the OpenCL four-row path (HOOHASH_R4) against the one-row
 *                     fast path (and the reference with "ref")
 *
 * Build (no BLAKE3 needed: random first-pass hashes stand in for BLAKE3 output):
 *   MSVC:  cl /O2 /fp:precise tools\fastmath\model.c /Fe:model.exe
 *   gcc:   gcc -O2 -ffp-contract=off tools/fastmath/model.c -lm -o model
 * Use MSVC (UCRT libm) on Windows, as the miner's CPU check does: mingw's libm
 * reduces sin / cos arguments with x87 fsin, which is wrong for |x| ~ 1e16.
 */
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../algorithms/GPU/hoohash_fast.h"

#define PI 3.14159265358979323846

/* ---- reference (copied from algorithms/hoohash/hoohash.c) ---- */
typedef struct
{
  uint64_t s0, s1, s2, s3;
} xs_t;
static uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t xoshiro_gen(xs_t *x)
{
  uint64_t res = rotl64(x->s0 + x->s3, 23) + x->s0;
  uint64_t t = x->s1 << 17;
  x->s2 ^= x->s0;
  x->s3 ^= x->s1;
  x->s1 ^= x->s2;
  x->s0 ^= x->s3;
  x->s2 ^= t;
  x->s3 = rotl64(x->s3, 45);
  return res;
}
static void gen_matrix(const uint8_t *hash, double mat[64][64])
{
  xs_t st;
  memcpy(&st.s0, hash, 8);
  memcpy(&st.s1, hash + 8, 8);
  memcpy(&st.s2, hash + 16, 8);
  memcpy(&st.s3, hash + 24, 8);
  double normalize = 1000000.f;
  for (int i = 0; i < 64; i++)
    for (int j = 0; j < 64; j++)
    {
      uint64_t val = xoshiro_gen(&st);
      uint32_t lower = (uint32_t)(val & 0xFFFFFFFF);
      mat[i][j] = (double)lower / (double)UINT32_MAX * normalize;
    }
}
static double MediumComplexNonLinear(double x) { return exp(sin(x) + cos(x)); }
static double IntermediateComplexNonLinear(double x)
{
  if (x == PI / 2 || x == 3 * PI / 2)
    return 0;
  return sin(x) * sin(x);
}
static double HighComplexNonLinear(double x) { return 1.0 / sqrt(fabs(x) + 1); }
static int g_kind; /* 0 Medium, 1 Intermediate, 2 High (last ComplexNonLinear call) */
static double ComplexNonLinear(double x)
{
  double t1 = (x * 0.000001) / 8.0 - floor((x * 0.000001) / 8.0);
  double t2 = (x * 0.000001) / 4.0 - floor((x * 0.000001) / 4.0);
  double a;
  if (t2 < 0.25)
    a = x + (1 + t2);
  else if (t2 < 0.5)
    a = x - (1 + t2);
  else if (t2 < 0.75)
    a = x * (1 + t2);
  else
    a = x / (1 + t2);
  if (t1 < 0.33)
  {
    g_kind = 0;
    return MediumComplexNonLinear(a);
  }
  if (t1 < 0.66)
  {
    g_kind = 1;
    return IntermediateComplexNonLinear(a);
  }
  g_kind = 2;
  return HighComplexNonLinear(a);
}
static double TransformFactor(double x) { return x / 1024.0 - floor(x / 1024.0); }

static void ref_scaled(double mat[64][64], const uint8_t *hb, uint64_t nonce, uint8_t out[32])
{
  uint8_t vec[64];
  double product[64] = {0};
  uint32_t H[8];
  for (int i = 0; i < 8; i++)
    H[i] = ((uint32_t)hb[4 * i] << 24) | ((uint32_t)hb[4 * i + 1] << 16) | ((uint32_t)hb[4 * i + 2] << 8) | hb[4 * i + 3];
  double hashMod = (double)(H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7]);
  double nonceMod = (double)(nonce & 0xFF);
  double sw = 0.0;
  for (int i = 0; i < 32; i++)
  {
    vec[2 * i] = hb[i] >> 4;
    vec[2 * i + 1] = hb[i] & 0x0F;
  }
  for (int i = 0; i < 64; i++)
    for (int j = 0; j < 64; j++)
    {
      if (sw <= 0.02)
      {
        double input = (mat[i][j] * hashMod * (double)vec[j] + nonceMod);
        product[i] += ComplexNonLinear(input) * (double)vec[j] * 1234;
      }
      else
        product[i] += mat[i][j] * 0.0001 * (double)vec[j];
      sw = TransformFactor(product[i]);
    }
  for (int i = 0; i < 64; i += 2)
    out[i / 2] = hb[i / 2] ^ (uint8_t)(((uint64_t)product[i] + (uint64_t)product[i + 1]) & 0xFF);
}

/* ---- fast ---- */
static uint32_t g_tab[64 * 64 * 16];
static void fast_table(double mat[64][64])
{
  for (int k = 0; k < 4096; k++)
    for (uint32_t v = 0; v < 16; v++)
      g_tab[16 * k + v] = hf_linear_term(mat[k >> 6][k & 63], v);
}
static void fast_scaled(double mat[64][64], const uint8_t *hb, uint64_t nonce, uint8_t out[32])
{
  uint32_t H[8];
  for (int i = 0; i < 8; i++)
    H[i] = ((uint32_t)hb[4 * i] << 24) | ((uint32_t)hb[4 * i + 1] << 16) | ((uint32_t)hb[4 * i + 2] << 8) | hb[4 * i + 3];
  double hashMod = (double)(H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7]);
  double nonceMod = (double)(nonce & 0xFF);
  uint32_t acc = 0, prev = 0;
  int nl = 1;
  for (uint32_t k = 0; k < 4096; k++)
  {
    uint32_t v = (k & 1) ? (hb[(k & 63) >> 1] & 15u) : (hb[(k & 63) >> 1] >> 4);
    uint32_t t;
    if (nl && v != 0)
    {
      double x = (mat[k >> 6][k & 63] * hashMod) * (double)v + nonceMod;
      t = hf_forcomplex_term(x, v);
    }
    else
      t = g_tab[16 * k + v];
    acc += t;
    nl = acc <= HF_THR;
    if ((k & 63) == 63)
    {
      uint32_t p = acc >> HF_FRAC_BITS;
      if (k & 64)
        out[k >> 7] = hb[k >> 7] ^ (uint8_t)((prev + p) & 0xFF);
      else
        prev = p;
      acc = 0;
    }
  }
}

/* One row of the fast matrix step from its start bit (the first step is
 * nonlinear iff start && v != 0): returns floor(product) (units of 1) mod 2^10
 * and sets *end to the row's end bit (the next row's start bit). */
static uint32_t fast_row(double mat[64][64], const uint8_t *hb, double hashMod, double nonceMod, int row,
                         int start, int *end)
{
  uint32_t acc = 0;
  int nl = start;
  for (int j = 0; j < 64; j++)
  {
    uint32_t v = (j & 1) ? (hb[j >> 1] & 15u) : (hb[j >> 1] >> 4);
    uint32_t t;
    if (nl && v != 0)
    {
      double x = (mat[row][j] * hashMod) * (double)v + nonceMod;
      t = hf_forcomplex_term(x, v);
    }
    else
      t = g_tab[16 * (64 * row + j) + v];
    acc += t;
    nl = acc <= HF_THR;
  }
  *end = nl;
  return acc >> HF_FRAC_BITS;
}

/* The OpenCL four-row path (HOOHASH_R4, HoohashMatrixMultiplicationWG4):
 * chain r = rows 16r .. 16r + 15 from start bit 1 (r = 0) or 0 (r > 0, a
 * guess); then, if a guess was wrong (the end bit of row 16r - 1 is set and
 * v(0) != 0), row group 0 again with the true start bits, and group 1 as well
 * if a row-0 end bit changed. Rows after that keep their first-pass values. */
static void fast_scaled_r4(double mat[64][64], const uint8_t *hb, uint64_t nonce, uint8_t out[32], int *fixed)
{
  uint32_t H[8];
  for (int i = 0; i < 8; i++)
    H[i] = ((uint32_t)hb[4 * i] << 24) | ((uint32_t)hb[4 * i + 1] << 16) | ((uint32_t)hb[4 * i + 2] << 8) | hb[4 * i + 3];
  double hashMod = (double)(H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7]);
  double nonceMod = (double)(nonce & 0xFF);
  uint32_t p[4][16];
  int e[4][16];
  for (int r = 0; r < 4; r++)
  {
    int sb = r == 0;
    for (int g = 0; g < 16; g++)
    {
      p[r][g] = fast_row(mat, hb, hashMod, nonceMod, 16 * r + g, sb, &e[r][g]);
      sb = e[r][g];
    }
  }
  *fixed = 0;
  uint32_t v0 = hb[0] >> 4;
  int mm = 0;
  for (int r = 1; r < 4; r++)
    mm |= e[r - 1][15] && v0 != 0;
  if (mm)
  {
    *fixed = 1;
    int e0[4], ch = 0;
    uint32_t p0[4];
    for (int r = 0; r < 4; r++)
    {
      p0[r] = fast_row(mat, hb, hashMod, nonceMod, 16 * r, r == 0 ? 1 : e[r - 1][15], &e0[r]);
      ch |= e0[r] != e[r][0];
    }
    for (int r = 0; r < 4; r++)
      p[r][0] = p0[r];
    if (ch)
    {
      *fixed = 2;
      for (int r = 0; r < 4; r++)
      {
        int e1;
        p[r][1] = fast_row(mat, hb, hashMod, nonceMod, 16 * r + 1, e0[r], &e1);
      }
    }
  }
  for (int r = 0; r < 4; r++)
    for (int m = 0; m < 8; m++)
      out[8 * r + m] = hb[8 * r + m] ^ (uint8_t)((p[r][2 * m] + p[r][2 * m + 1]) & 0xFF);
}

static int cmd_hashes4(long n, int with_ref);
static uint64_t splitmix64(uint64_t *x)
{
  uint64_t z = (*x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static double g_mat[8][64][64];
static void make_jobs(void)
{
  for (int j = 0; j < 8; j++)
  {
    uint8_t h[32];
    for (int i = 0; i < 32; i++)
      h[i] = (uint8_t)(i * 37 + 11 + j * 101);
    gen_matrix(h, g_mat[j]);
  }
}

static int cmd_terms(long n)
{
  uint64_t rng = 12345;
  double maxe[3] = {0}, sume[3] = {0};
  long cnt[3] = {0};
  make_jobs();
  for (long i = 0; i < n; i++)
  {
    uint64_t r = splitmix64(&rng);
    int job = (int)(r & 7), k = (int)((r >> 3) & 4095);
    uint32_t v = (uint32_t)((r >> 15) & 15);
    if (v == 0)
      v = 1 + (uint32_t)((r >> 19) % 15);
    uint32_t hm = (uint32_t)(r >> 32);
    /* mostly realistic inputs; 1 in 16 with a small hashMod (small x) */
    if (((r >> 23) & 15) == 0)
      hm >>= (r >> 27) & 31;
    double x = (g_mat[job][k >> 6][k & 63] * (double)hm) * (double)v + (double)((r >> 40) & 255);
    double ref = ComplexNonLinear(x) * (double)v * 1234 * 4194304.0;
    uint32_t got = hf_forcomplex_term(x, v);
    double want = fmod(ref, 4294967296.0);
    double e = (double)got - want;
    if (e > 2147483648.0)
      e -= 4294967296.0;
    if (e < -2147483648.0)
      e += 4294967296.0;
    e = fabs(e);
    sume[g_kind] += e;
    cnt[g_kind]++;
    if (e > maxe[g_kind])
      maxe[g_kind] = e;
  }
  const char *nm[3] = {"Medium", "Intermediate", "High"};
  for (int i = 0; i < 3; i++)
    printf("%-12s %9ld terms  mean |err| %.4f units  max %.4f units (1 unit = 2^-22)\n", nm[i], cnt[i],
           cnt[i] ? sume[i] / cnt[i] : 0.0, maxe[i]);
  return 0;
}

/* Also runs hf_matrix_step (the CUDA kernel's code, with its Q32 table and
 * a random batch size) and counts where it differs from the reference and
 * from fast_scaled (the OpenCL table). */
static hf_tab_t g_qtab[4096];
static int cmd_hashes(long n)
{
  uint64_t rng = 0xC0FFEEULL;
  long wrong = 0, wrong_cuda = 0, cuda_vs_cl = 0;
  make_jobs();
  for (int job = 0; job < 8; job++)
  {
    fast_table(g_mat[job]);
    for (int k = 0; k < 4096; k++)
      g_qtab[k] = hf_tab_entry(g_mat[job][k >> 6][k & 63]);
    long per = n / 8 + (job < n % 8);
    for (long i = 0; i < per; i++)
    {
      uint8_t hb[32], a[32], b[32];
      for (int q = 0; q < 4; q++)
      {
        uint64_t r = splitmix64(&rng);
        memcpy(hb + 8 * q, &r, 8);
      }
      uint64_t nonce = splitmix64(&rng);
      ref_scaled(g_mat[job], hb, nonce, a);
      fast_scaled(g_mat[job], hb, nonce, b);
      if (memcmp(a, b, 32) != 0)
        wrong++;
      uint8_t c[32];
      hf_matrix_step(&g_mat[job][0][0], g_qtab, hb, nonce, 1u + (uint32_t)(splitmix64(&rng) % 40u), c);
      wrong_cuda += memcmp(a, c, 32) != 0;
      cuda_vs_cl += memcmp(b, c, 32) != 0;
    }
  }
  printf("%ld of %ld hashes differ from the reference (%.4f%%)\n", wrong, n, 100.0 * wrong / (n ? n : 1));
  printf("hf_matrix_step (CUDA): %ld differ from the reference (%.4f%%), %ld from the table version\n",
         wrong_cuda, 100.0 * wrong_cuda / (n ? n : 1), cuda_vs_cl);
  return 0;
}

/* hashes4 N [ref]: the four-row path against the one-row fast path (the
 * error the chain-start guess adds) and, with "ref", against the reference. */
static int cmd_hashes4(long n, int with_ref)
{
  uint64_t rng = 0xC0FFEEULL;
  long wrong_fast = 0, wrong_ref = 0, fix1 = 0, fix2 = 0;
  make_jobs();
  for (int job = 0; job < 8; job++)
  {
    fast_table(g_mat[job]);
    long per = n / 8 + (job < n % 8);
    for (long i = 0; i < per; i++)
    {
      uint8_t hb[32], a[32], b[32], c[32];
      for (int q = 0; q < 4; q++)
      {
        uint64_t r = splitmix64(&rng);
        memcpy(hb + 8 * q, &r, 8);
      }
      uint64_t nonce = splitmix64(&rng);
      int fx;
      fast_scaled(g_mat[job], hb, nonce, b);
      fast_scaled_r4(g_mat[job], hb, nonce, c, &fx);
      fix1 += fx >= 1;
      fix2 += fx == 2;
      wrong_fast += memcmp(b, c, 32) != 0;
      if (with_ref)
      {
        ref_scaled(g_mat[job], hb, nonce, a);
        wrong_ref += memcmp(a, c, 32) != 0;
      }
    }
  }
  printf("four-row path: %ld of %ld differ from the one-row fast path (%.4f%%); fix-up group 0 in %.2f%%, group 1 in %.3f%%\n",
         wrong_fast, n, 100.0 * wrong_fast / (n ? n : 1), 100.0 * fix1 / (n ? n : 1), 100.0 * fix2 / (n ? n : 1));
  if (with_ref)
    printf("four-row path: %ld differ from the reference (%.4f%%)\n", wrong_ref, 100.0 * wrong_ref / (n ? n : 1));
  return 0;
}

int main(int argc, char **argv)
{
  if (argc >= 3 && strcmp(argv[1], "hashes4") == 0)
    return cmd_hashes4(atol(argv[2]), argc >= 4 && strcmp(argv[3], "ref") == 0);
  if (argc >= 3 && strcmp(argv[1], "terms") == 0)
    return cmd_terms(atol(argv[2]));
  if (argc >= 3 && strcmp(argv[1], "hashes") == 0)
    return cmd_hashes(atol(argv[2]));
  fprintf(stderr, "usage: model terms N | model hashes N | model hashes4 N [ref]\n");
  return 2;
}
