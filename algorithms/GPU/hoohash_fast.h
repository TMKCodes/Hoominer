/*
 * Fast Hoohash v1.1.0 matrix step: fixed-point arithmetic instead of FP64
 * where the result does not need FP64, shared by the CUDA kernel and the CPU
 * model (tools/fastmath/model.c). The OpenCL kernel (Hoohash.cl, HOOHASH_FAST)
 * is a line-by-line translation; keep the three in step.
 *
 * Approximate by design: a small fraction of hashes (about 1 in 6000, see
 * tools/fastmath/model.c) come out different from the reference, so every
 * hit is re-checked on the CPU before it is submitted. A wrong hash only
 * loses that nonce.
 *
 * Why it works. Per hash, row i of the matrix step adds 64 terms to
 * product[i] (0 <= product < 2^23), and product[i] reaches the result only
 * through
 *   - the branch test TransformFactor(product) <= 0.02, i.e.
 *     (product mod 1024) <= 20.48, after every step, and
 *   - floor(product) mod 256 at the end of the row (pair sums, & 0xFF).
 * So the row sum is kept as p = product * 2^22 mod 2^32 (an unsigned 32-bit
 * integer that wraps at 1024 by itself): the test is p <= HF_THR and the
 * row's byte is p >> 22. A linear term is a host-precomputed table entry.
 *
 * The nonlinear term ForComplex(x) * v * 1234 needs the sin / cos argument
 * bit-exact (it is up to ~2^57, where one ulp changes sin completely), so the
 * input x, the factors t1 / t2, the branch and the argument a = x op (1 + t2)
 * use the reference's IEEE FP64 operations. Then:
 *   - a * 2/pi mod 4 is computed exactly in integers (a 96-bit window of the
 *     bits of 2/pi times a's 53-bit mantissa; |a| < 2^59 needs ~100 bits),
 *   - sin(a) + cos(a) = sqrt(2) sin(a + pi/4) and sin(a)^2 = (1 - cos 2a) / 2
 *     are one fixed-point polynomial on the reduced argument each,
 *   - exp(s) = 2^(s log2 e) is a fixed-point polynomial for 2^w, |w| <= 1/2,
 *   - 1 / sqrt(|a| + 1) is an fp32 rsqrt for |a| >= 2^40 (the term is then
 *     below 0.02) and the reference's FP64 formula below that (rare).
 * Errors: about 2^-33 relative on exp(sin + cos), 2^-35 absolute on sin^2,
 * 2^-22 relative on the (tiny) High terms, half a unit (2^-23) per term
 * from the fixed-point rounding.
 */
#ifndef HOOHASH_FAST_H
#define HOOHASH_FAST_H

#if defined(__CUDACC__)
#define HF_FN __device__ __forceinline__
#define HF_CONST __constant__
#define HF_ALIGN8 __align__(8)
#define HF_LDG(p) __ldg(p)
#define HF_MULHI_I32(a, b) __mulhi((int)(a), (int)(b))
#define HF_MULHI_U32(a, b) __umulhi((unsigned int)(a), (unsigned int)(b))
#define HF_RSQRTF(x) rsqrtf(x)
#define HF_RCPF(x) __frcp_rn(x)
#define HF_AS_DOUBLE(u) __longlong_as_double((long long)(u))
#define HF_AS_U64(d) ((uint64_t)__double_as_longlong(d))
#define HF_AS_FLOAT(u) __uint_as_float(u)
#else
#include <math.h>
#include <stdint.h>
#include <string.h>
#define HF_FN static inline
#define HF_CONST static const
#define HF_ALIGN8
#define HF_LDG(p) (*(p))
#define HF_MULHI_I32(a, b) ((int32_t)(((int64_t)(int32_t)(a) * (int64_t)(int32_t)(b)) >> 32))
#define HF_MULHI_U32(a, b) ((uint32_t)(((uint64_t)(uint32_t)(a) * (uint64_t)(uint32_t)(b)) >> 32))
#define HF_RSQRTF(x) (1.0f / sqrtf(x))
#define HF_RCPF(x) (1.0f / (x))
static inline double hf_as_double(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
static inline uint64_t hf_as_u64(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }
static inline float hf_as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
#define HF_AS_DOUBLE(u) hf_as_double(u)
#define HF_AS_U64(d) hf_as_u64(d)
#define HF_AS_FLOAT(u) hf_as_float(u)
#endif

/* Row sums in units of 2^-22, mod 2^32 (product mod 1024). */
#define HF_FRAC_BITS 22
/* TransformFactor(p) <= 0.02 <=> (p mod 1024) <= 1024 * 0.02 = 20.48:
 * floor(20.48 * 2^22) = 85899345. */
#define HF_THR 85899345u

/* Linear term table entry, as the host builds it: the reference's term
 * (mat * 0.0001) * v (two IEEE roundings) in units of 2^-22, rounded, mod 2^32. */
HF_FN uint32_t hf_linear_term(double mat, uint32_t v)
{
  double t = (mat * 0.0001) * (double)v;
  return (uint32_t)(uint64_t)(t * 4194304.0 + 0.5);
}

/* ---- Constants (tools/fastmath/gen_coeffs.py) ---- */

/* Bits of 2/pi after 3 zero words: word 3 + j = floor(2/pi * 2^(32(j+1))) mod 2^32. */
HF_CONST uint32_t HF_2PI_BITS[8] = {0u, 0u, 0u, 0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u};

/* sin(pi/2 t) = t P(t^2), cos(pi/2 t) = C(t^2) for |t| <= 1/2 (minimax,
 * degree 5 in t^2), pre-scaled: MED by K = sqrt(2) log2(e) (Medium),
 * INT by -1/2 (Intermediate). Coefficient 0 and 1 in Q61, 2..5 in Q31. */
#define HF_MED_S0 ((int64_t)7389910001098968064LL)
#define HF_MED_S1 ((int64_t)-3038978677915912704LL)
#define HF_MED_S2 ((int32_t)349170497)
#define HF_MED_S3 ((int32_t)-20512935)
#define HF_MED_S4 ((int32_t)702906)
#define HF_MED_S5 ((int32_t)-15569)
#define HF_MED_C0 ((int64_t)4704562822716394496LL)
#define HF_MED_C1 ((int64_t)-5804021742459899904LL)
#define HF_MED_C2 ((int32_t)1111444209)
#define HF_MED_C3 ((int32_t)-91412566)
#define HF_MED_C4 ((int32_t)4027275)
#define HF_MED_C5 ((int32_t)-108883)
#define HF_INT_S0 ((int64_t)-1811004864519230976LL)
#define HF_INT_S1 ((int64_t)744745899213588224LL)
#define HF_INT_S2 ((int32_t)-85569306)
#define HF_INT_S3 ((int32_t)5026993)
#define HF_INT_S4 ((int32_t)-172257)
#define HF_INT_S5 ((int32_t)3815)
#define HF_INT_C0 ((int64_t)-1152921504606780288LL)
#define HF_INT_C1 ((int64_t)1422359894478705920LL)
#define HF_INT_C2 ((int32_t)-272375559)
#define HF_INT_C3 ((int32_t)22401978)
#define HF_INT_C4 ((int32_t)-986942)
#define HF_INT_C5 ((int32_t)26683)
/* 2^w = 1 + w L(w), |w| <= 1/2 (minimax, degree 7): L0 in Q62, L1..L7 in Q31. */
#define HF_EXP_L0 ((int64_t)3196577161246549504LL)
#define HF_EXP_L1 ((int32_t)515882496)
#define HF_EXP_L2 ((int32_t)119194167)
#define HF_EXP_L3 ((int32_t)20654774)
#define HF_EXP_L4 ((int32_t)2863338)
#define HF_EXP_L5 ((int32_t)330795)
#define HF_EXP_L6 ((int32_t)32876)
#define HF_EXP_L7 ((int32_t)2830)

/* ---- Fixed-point helpers ---- */

/* floor(g * u / 2^32) for signed g and 0 <= u < 2^31. */
HF_FN int64_t hf_mul64u31(int64_t g, uint32_t u)
{
  int32_t gh = (int32_t)(g >> 32);
  uint32_t gl = (uint32_t)g;
  return (int64_t)gh * (int64_t)(int32_t)u + (int64_t)HF_MULHI_U32(gl, u);
}

/* floor(v * t / 2^32) for signed v and signed t. */
HF_FN int64_t hf_mul64s32(int64_t v, int32_t t)
{
  int32_t vh = (int32_t)(v >> 32);
  uint32_t vl = (uint32_t)v;
  int64_t lo = (int64_t)HF_MULHI_U32(vl, (uint32_t)t) - (t < 0 ? (int64_t)vl : 0);
  return (int64_t)vh * (int64_t)t + lo;
}

/*
 * Q = (a * 2/pi mod 4) * 2^62 mod 2^64 for the double a with bits ab, |a| < 2^57.
 * a = +-m 2^e (m the 53-bit mantissa, e = E - 1075). For integer m only the
 * bits of C = 2/pi 2^(e + 62) below 2^64 matter mod 2^64, and 32 bits below
 * the point keep the error under m 2^-32 < 2^21 units of Q (2^-41 in y):
 * Cw = floor(C 2^32) mod 2^96 is the 96 bits of 2/pi at weights 2^-(e-1) ..
 * 2^-(e+94), which start at bit E - 981 of HF_2PI_BITS (3 leading zero
 * words: |a| >= 2^-42 has E >= 981). Q = floor(m Cw / 2^32) mod 2^64; the
 * partial products above 2^96 drop out. |a| < 2^-42 (also 0, denormals):
 * Q = 0, an error of at most 2^-42 in sin and cos.
 */
HF_FN uint64_t hf_reduce(uint64_t ab)
{
  uint32_t E = (uint32_t)(ab >> 52) & 0x7FFu;
  if (E < 981u)
    return 0;
  uint64_t m = (ab & 0xFFFFFFFFFFFFFull) | (1ull << 52);
  uint32_t p = E - 981u, w = p >> 5, s = 32u - (p & 31u);
  /* HF_2PI_BITS[w .. w + 3] by selects, not a per-lane table load: the
   * arguments here have |a| < 2^57, so E <= 1079 and w <= 3. */
  uint32_t b0 = w == 3u ? HF_2PI_BITS[3] : 0u;
  uint32_t b1 = w == 3u ? HF_2PI_BITS[4] : (w == 2u ? HF_2PI_BITS[3] : 0u);
  uint32_t b2 = w == 3u ? HF_2PI_BITS[5] : (w == 2u ? HF_2PI_BITS[4] : (w == 1u ? HF_2PI_BITS[3] : 0u));
  uint32_t b3 = w == 3u ? HF_2PI_BITS[6] : (w == 2u ? HF_2PI_BITS[5] : (w == 1u ? HF_2PI_BITS[4] : HF_2PI_BITS[3]));
  uint32_t c2 = (uint32_t)((((uint64_t)b0 << 32) | b1) >> s);
  uint32_t c1 = (uint32_t)((((uint64_t)b1 << 32) | b2) >> s);
  uint32_t c0 = (uint32_t)((((uint64_t)b2 << 32) | b3) >> s);
  uint32_t m1 = (uint32_t)(m >> 32), m0 = (uint32_t)m;
  uint64_t Q = (uint64_t)HF_MULHI_U32(m0, c0) + (uint64_t)m0 * c1 + (uint64_t)m1 * c0 +
               ((uint64_t)(m0 * c2 + m1 * c1) << 32);
  return (ab >> 63) ? 0ull - Q : Q;
}

/*
 * scale * sin(pi/2 y) in Q61 for y = Q 2^-62 (mod 4), with the polynomial set
 * of `med` (scale K) or not (scale -1/2). y = q + t with q the nearest
 * quarter turn and |t| <= 1/2: sin(pi/2 y) is sin(pi/2 t), cos(pi/2 t),
 * -sin(pi/2 t) or -cos(pi/2 t) for q = 0..3. Horner in tau = t^2 (Q32):
 * coefficients 5..2 in Q31 (32-bit), then a1 + tau h and a0 + tau g in Q61.
 */
HF_FN int64_t hf_sinq(uint64_t Q, int med)
{
  uint32_t qd = (uint32_t)((Q + (1ull << 61)) >> 62);
  int64_t f = (int64_t)(Q - ((uint64_t)qd << 62)); /* t 2^62, [-2^61, 2^61) */
  int32_t t = (int32_t)(f >> 30);                  /* t 2^32 */
  uint32_t at = t < 0 ? 0u - (uint32_t)t : (uint32_t)t;
  uint32_t tau = HF_MULHI_U32(at, at); /* t^2 2^32 <= 2^30 */
  int c = (int)(qd & 1u);
  int32_t a5, a4, a3, a2;
  int64_t a1, a0;
  if (med)
  {
    a5 = c ? HF_MED_C5 : HF_MED_S5; a4 = c ? HF_MED_C4 : HF_MED_S4;
    a3 = c ? HF_MED_C3 : HF_MED_S3; a2 = c ? HF_MED_C2 : HF_MED_S2;
    a1 = c ? HF_MED_C1 : HF_MED_S1; a0 = c ? HF_MED_C0 : HF_MED_S0;
  }
  else
  {
    a5 = c ? HF_INT_C5 : HF_INT_S5; a4 = c ? HF_INT_C4 : HF_INT_S4;
    a3 = c ? HF_INT_C3 : HF_INT_S3; a2 = c ? HF_INT_C2 : HF_INT_S2;
    a1 = c ? HF_INT_C1 : HF_INT_S1; a0 = c ? HF_INT_C0 : HF_INT_S0;
  }
  int32_t h = a4 + HF_MULHI_I32(a5, tau);
  h = a3 + HF_MULHI_I32(h, tau);
  h = a2 + HF_MULHI_I32(h, tau);
  int64_t g = a1 + (((int64_t)h * (int64_t)(int32_t)tau) >> 2); /* Q31 * Q32 = Q63 -> Q61 */
  int64_t v = a0 + hf_mul64u31(g, tau);
  if (!c)
    v = hf_mul64s32(v, t);
  return (qd & 2u) ? -v : v;
}

/* exp(sin(a) + cos(a)) in Q60 (<= 4.12 * 2^60), from Q of a. */
HF_FN uint64_t hf_medium(uint64_t Q)
{
  int64_t z = hf_sinq(Q + (1ull << 61), 1); /* log2(e) (sin + cos), Q61, |z| <= 2.05 */
  int32_t n = (int32_t)((z + (1ll << 60)) >> 61);
  int64_t wq = z - ((int64_t)n << 61); /* [-2^60, 2^60) */
  int32_t w = (int32_t)(wq >> 29);     /* w 2^32 */
  int32_t h = HF_EXP_L6 + HF_MULHI_I32(HF_EXP_L7, w);
  h = HF_EXP_L5 + HF_MULHI_I32(h, w);
  h = HF_EXP_L4 + HF_MULHI_I32(h, w);
  h = HF_EXP_L3 + HF_MULHI_I32(h, w);
  h = HF_EXP_L2 + HF_MULHI_I32(h, w);
  h = HF_EXP_L1 + HF_MULHI_I32(h, w);
  int64_t L = HF_EXP_L0 + (((int64_t)h * (int64_t)w) >> 1); /* Q62 */
  uint64_t e = (uint64_t)((1ll << 62) + hf_mul64s32(L, w));  /* 2^w, Q62 */
  return e >> (uint32_t)(2 - n);
}

/* sin(a)^2 in Q60, from Q of a. */
HF_FN uint64_t hf_intermediate(uint64_t Q)
{
  int64_t v = hf_sinq((Q << 1) + (1ull << 62), 0); /* -cos(2a) / 2, Q61 */
  int64_t s = (1ll << 60) + v;
  return s > 0 ? (uint64_t)s >> 1 : 0ull;
}

/* round(F 2^-60 * M * 2^22) mod 2^32, M < 2^15. */
HF_FN uint32_t hf_term(uint64_t F, uint32_t M)
{
  uint64_t hi = (uint64_t)(uint32_t)(F >> 32) * M;
  uint64_t lo = (uint64_t)(uint32_t)F * M + (1ull << 37);
  return (uint32_t)((hi + (lo >> 32)) >> 6);
}

/*
 * ForComplex(x) * v * 1234 in units of 2^-22 (mod 2^32), for the reference's
 * input x = (mat * hashMod) * v + nonceMod (0 <= x < 2^57) and v = 1..15.
 * t1, t2 and the argument are the reference's exactly (the integer t1 / t2
 * code is the exact kernel's ComplexNonLinear, proof there).
 */
HF_FN uint32_t hf_forcomplex_term(double x, uint32_t v)
{
  double y = x * 0.000001;
  uint64_t yb = HF_AS_U64(y);
  int sh = (int)((yb >> 52) & 0x7FFull) - 1023 + 9;
  uint64_t m = (yb & 0xFFFFFFFFFFFFFull) | 0x10000000000000ull;
  uint64_t P = sh < 64 ? m << (unsigned)sh : 0ull;
  uint64_t Qt = P << 1;
  uint32_t q2 = (uint32_t)(Qt >> 62);
  uint64_t frac = Qt >> 12;
  uint64_t inc = (Qt >> 11) & ((Qt & 0x7FFull) != 0ull ? 1ull : frac) & 1ull;
  double a = HF_AS_DOUBLE(0x3FF0000000000000ull + frac + inc);
  int one33 = P < 0x547AE147AE147C00ull;
  int one66 = P < 0xA8F5C28F5C28F800ull;
  if (sh < 0)
  {
    a = 1.0 + y * 0.25;
    q2 = 0u;
    one33 = 1;
    one66 = 1;
  }
  uint32_t M = v * 1234u;
  uint64_t xb = HF_AS_U64(x);
  if (!one66 && xb >= 0x4280000000000000ull)
  {
    /* High with x >= 2^41, so |arg| >= 2^40 for every branch (a < 2): the
     * term (< 0.02) needs arg only to ~2^-22 relative, so it is computed in
     * fp32 from x and a truncated to 24 bits (x +- a is x to 2^-40). */
    float xf = HF_AS_FLOAT((uint32_t)(xb >> 29) - (896u << 23));
    float af = HF_AS_FLOAT((uint32_t)(HF_AS_U64(a) >> 29) - (896u << 23));
    float d = q2 < 2u ? xf : (q2 == 2u ? xf * af : xf * HF_RCPF(af));
    return (uint32_t)(HF_RSQRTF(d) * ((float)M * 4194304.0f) + 0.5f);
  }
  double arg;
  if (q2 < 2u)
    arg = x + HF_AS_DOUBLE(HF_AS_U64(a) | ((uint64_t)q2 << 63)); /* x + a or x - a */
  else if (q2 == 2u)
    arg = x * a;
  else
    arg = x / a;
  uint64_t ab = HF_AS_U64(arg);
  if (one66)
  {
    uint64_t Q = hf_reduce(ab);
    uint64_t F;
    if (one33)
      F = hf_medium(Q);
    else if (ab == 0x3FF921FB54442D18ull || ab == 0x4012D97C7F3321D2ull) /* PI / 2, 3 * PI / 2 */
      F = 0;
    else
      F = hf_intermediate(Q);
    return hf_term(F, M);
  }
  /* High: 1 / sqrt(|a| + 1). */
  uint64_t aa = ab & 0x7FFFFFFFFFFFFFFFull;
  if (aa >= 0x4270000000000000ull) /* |a| >= 2^40: |a| + 1 = |a| (1 + < 2^-40) */
  {
    float d = HF_AS_FLOAT((uint32_t)(aa >> 29) - (896u << 23)); /* |a| truncated to fp32 */
    return (uint32_t)(HF_RSQRTF(d) * ((float)M * 4194304.0f) + 0.5f);
  }
  double r = 1.0 / sqrt(HF_AS_DOUBLE(aa) + 1.0);
  return (uint32_t)(uint64_t)(r * (double)M * 4194304.0 + 0.5);
}

/* ---- Lean BLAKE3 for one-chunk inputs (the CUDA kernels) ----
 * The compression function on words held in registers, without the generic
 * hasher's buffers and CV stack (which cost the CUDA kernel ~190 registers and
 * a 3.6 KB stack frame). For an input of n <= 1024 bytes (one chunk, counter
 * 0) the 32-byte hash is: cv = IV; compress every 64-byte block but the last
 * (CHUNK_START on the first); compress the last, zero-padded, with its length
 * and CHUNK_END | ROOT (plus CHUNK_START if it is the only block); the hash is
 * cv in little-endian bytes. Same as Hoohash.cl's b3_compress_words. */
#define HF_B3_CHUNK_START 1u
#define HF_B3_CHUNK_END 2u
#define HF_B3_ROOT 8u
#define HF_B3_ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
#define HF_B3_G(a, b, c, d, x, y) \
  {                               \
    a = a + b + (x);              \
    d = HF_B3_ROTR(d ^ a, 16);    \
    c = c + d;                    \
    b = HF_B3_ROTR(b ^ c, 12);    \
    a = a + b + (y);              \
    d = HF_B3_ROTR(d ^ a, 8);     \
    c = c + d;                    \
    b = HF_B3_ROTR(b ^ c, 7);     \
  }

HF_FN void hf_b3_iv(uint32_t cv[8])
{
  cv[0] = 0x6A09E667u; cv[1] = 0xBB67AE85u; cv[2] = 0x3C6EF372u; cv[3] = 0xA54FF53Au;
  cv[4] = 0x510E527Fu; cv[5] = 0x9B05688Cu; cv[6] = 0x1F83D9ABu; cv[7] = 0x5BE0CD19u;
}

/* cv = the first 8 output words of compressing block m (16 little-endian
 * words) with chaining value cv, counter 0. */
HF_FN void hf_b3_compress(uint32_t cv[8], const uint32_t min[16], uint32_t block_len, uint32_t flags)
{
  uint32_t m[16];
  for (int i = 0; i < 16; i++)
    m[i] = min[i];
  uint32_t s0 = cv[0], s1 = cv[1], s2 = cv[2], s3 = cv[3];
  uint32_t s4 = cv[4], s5 = cv[5], s6 = cv[6], s7 = cv[7];
  uint32_t s8 = 0x6A09E667u, s9 = 0xBB67AE85u, s10 = 0x3C6EF372u, s11 = 0xA54FF53Au;
  uint32_t s12 = 0u, s13 = 0u, s14 = block_len, s15 = flags;
#if defined(__CUDACC__)
#pragma unroll
#endif
  for (int r = 0; r < 7; r++)
  {
    HF_B3_G(s0, s4, s8, s12, m[0], m[1]);
    HF_B3_G(s1, s5, s9, s13, m[2], m[3]);
    HF_B3_G(s2, s6, s10, s14, m[4], m[5]);
    HF_B3_G(s3, s7, s11, s15, m[6], m[7]);
    HF_B3_G(s0, s5, s10, s15, m[8], m[9]);
    HF_B3_G(s1, s6, s11, s12, m[10], m[11]);
    HF_B3_G(s2, s7, s8, s13, m[12], m[13]);
    HF_B3_G(s3, s4, s9, s14, m[14], m[15]);
    /* m'[i] = m[P[i]], P = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8} */
    uint32_t t0 = m[2], t1 = m[6], t2 = m[3], t3 = m[10];
    uint32_t t4 = m[7], t5 = m[0], t6 = m[4], t7 = m[13];
    uint32_t t8 = m[1], t9 = m[11], t10 = m[12], t11 = m[5];
    uint32_t t12 = m[9], t13 = m[14], t14 = m[15], t15 = m[8];
    m[0] = t0; m[1] = t1; m[2] = t2; m[3] = t3;
    m[4] = t4; m[5] = t5; m[6] = t6; m[7] = t7;
    m[8] = t8; m[9] = t9; m[10] = t10; m[11] = t11;
    m[12] = t12; m[13] = t13; m[14] = t14; m[15] = t15;
  }
  cv[0] = s0 ^ s8; cv[1] = s1 ^ s9; cv[2] = s2 ^ s10; cv[3] = s3 ^ s11;
  cv[4] = s4 ^ s12; cv[5] = s5 ^ s13; cv[6] = s6 ^ s14; cv[7] = s7 ^ s15;
}

HF_FN void hf_b3_out(const uint32_t cv[8], uint8_t out[32])
{
  for (int i = 0; i < 8; i++)
    for (int j = 0; j < 4; j++)
      out[4 * i + j] = (uint8_t)(cv[i] >> (8 * j));
}

/* Hoohash's first pass: BLAKE3(header (32) || timestamp (8, LE) || 32 zero
 * bytes || nonce (8, LE)), 80 bytes: two blocks. */
HF_FN void hf_b3_first_pass(const uint8_t header[32], uint64_t ts, uint64_t nonce, uint8_t out[32])
{
  uint32_t m[16], cv[8];
  for (int i = 0; i < 8; i++)
    m[i] = (uint32_t)header[4 * i] | ((uint32_t)header[4 * i + 1] << 8) |
           ((uint32_t)header[4 * i + 2] << 16) | ((uint32_t)header[4 * i + 3] << 24);
  m[8] = (uint32_t)ts;
  m[9] = (uint32_t)(ts >> 32);
  for (int i = 10; i < 16; i++)
    m[i] = 0u;
  hf_b3_iv(cv);
  hf_b3_compress(cv, m, 64u, HF_B3_CHUNK_START);
  m[0] = 0u;
  m[1] = 0u;
  m[2] = (uint32_t)nonce;
  m[3] = (uint32_t)(nonce >> 32);
  for (int i = 4; i < 16; i++)
    m[i] = 0u;
  hf_b3_compress(cv, m, 16u, HF_B3_CHUNK_END | HF_B3_ROOT);
  hf_b3_out(cv, out);
}

/* BLAKE3 of 80 bytes (PEPEPOW's block header): two blocks. */
HF_FN void hf_b3_hash80(const uint8_t in[80], uint8_t out[32])
{
  uint32_t m[16], cv[8];
  for (int i = 0; i < 16; i++)
    m[i] = (uint32_t)in[4 * i] | ((uint32_t)in[4 * i + 1] << 8) |
           ((uint32_t)in[4 * i + 2] << 16) | ((uint32_t)in[4 * i + 3] << 24);
  hf_b3_iv(cv);
  hf_b3_compress(cv, m, 64u, HF_B3_CHUNK_START);
  for (int i = 0; i < 4; i++)
    m[i] = (uint32_t)in[64 + 4 * i] | ((uint32_t)in[64 + 4 * i + 1] << 8) |
           ((uint32_t)in[64 + 4 * i + 2] << 16) | ((uint32_t)in[64 + 4 * i + 3] << 24);
  for (int i = 4; i < 16; i++)
    m[i] = 0u;
  hf_b3_compress(cv, m, 16u, HF_B3_CHUNK_END | HF_B3_ROOT);
  hf_b3_out(cv, out);
}

/* BLAKE3 of 32 bytes (one block). */
HF_FN void hf_b3_hash32(const uint8_t in[32], uint8_t out[32])
{
  uint32_t m[16], cv[8];
  for (int i = 0; i < 8; i++)
    m[i] = (uint32_t)in[4 * i] | ((uint32_t)in[4 * i + 1] << 8) |
           ((uint32_t)in[4 * i + 2] << 16) | ((uint32_t)in[4 * i + 3] << 24);
  for (int i = 8; i < 16; i++)
    m[i] = 0u;
  hf_b3_iv(cv);
  hf_b3_compress(cv, m, 32u, HF_B3_CHUNK_START | HF_B3_CHUNK_END | HF_B3_ROOT);
  hf_b3_out(cv, out);
}

/* ---- The matrix step of one hash, per thread (CUDA kernel and CPU model) ---- */

/*
 * Linear-term table entry for step k: T = (mat[k] * 0.0001) * 2^22 in Q32
 * (T < 100 * 2^22 < 2^29, so T * 2^32 < 2^61), the reference's first IEEE
 * rounding kept, truncated to 2^-32 units (an error below 2^-32 units).
 * The term for nibble v is round(T * v) mod 2^32: one 32 x 32 -> 64 multiply
 * and one multiply-add. It differs from the reference's round(fl(fl(mat *
 * 0.0001) * v) * 2^22) only when that is within ~2^-30 of a half unit.
 */
typedef struct HF_ALIGN8
{
  uint32_t lo, hi;
} hf_tab_t;

HF_FN hf_tab_t hf_tab_entry(double mat)
{
  double d = mat * 0.0001;
  uint64_t q = (uint64_t)(d * 18014398509481984.0); /* d 2^54, exact scaling, truncated */
  hf_tab_t e;
  e.lo = (uint32_t)q;
  e.hi = (uint32_t)(q >> 32);
  return e;
}

HF_FN uint32_t hf_tab_term(hf_tab_t e, uint32_t v)
{
  uint64_t r = (uint64_t)e.lo * v + 0x80000000ull;
  return e.hi * v + (uint32_t)(r >> 32);
}

/*
 * result = hashBytes ^ scaledValues (the 32 bytes before the final BLAKE3)
 * for the job matrix mat (row-major, 4096 doubles) and its table tab.
 * Each thread walks its own 4096 steps: up to `batch` linear steps at a time,
 * stopping at a nonlinear one; then the threads that stopped evaluate their
 * nonlinear step together (the expensive code runs converged), and the next
 * round starts. A nonlinear step with v = 0 adds 0, like a linear one.
 */
HF_FN void hf_matrix_step(const double *mat, const hf_tab_t *tab, const uint8_t *hashBytes,
                          uint64_t nonce, uint32_t batch, uint8_t *result)
{
  uint32_t H = 0;
  for (int i = 0; i < 8; i++)
    H ^= ((uint32_t)hashBytes[i * 4] << 24) | ((uint32_t)hashBytes[i * 4 + 1] << 16) |
         ((uint32_t)hashBytes[i * 4 + 2] << 8) | (uint32_t)hashBytes[i * 4 + 3];
  double hashMod = (double)H;
  double nonceMod = (double)(nonce & 0xFF);
  /* vector[2i] = hashBytes[i] >> 4, vector[2i + 1] = hashBytes[i] & 0xF,
   * high nibble first in 4 words. */
  uint64_t w[4];
  for (int q = 0; q < 4; q++)
  {
    uint64_t x = 0;
    for (int b = 0; b < 8; b++)
      x = (x << 8) | (uint64_t)hashBytes[q * 8 + b];
    w[q] = x;
  }
  uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0; /* scaledValues, shifted in */
  uint32_t prev = 0;                       /* even row's value */
  uint32_t acc = 0;                        /* product[k >> 6] * 2^22 mod 2^32 */
  int nl = 1;                              /* the next step is nonlinear (sw <= 0.02) */
  uint32_t k = 0;
  uint64_t cur = w[0]; /* nibbles of step k's 16-step group, next one on top */
  while (k < 4096u)
  {
    uint32_t nib = 0;
    for (uint32_t it = 0; it < batch && k < 4096u; it++)
    {
      if ((k & 15u) == 0u)
        cur = w[(k >> 4) & 3u];
      nib = (uint32_t)(cur >> 60);
      if (nl && nib != 0u)
        break;
      cur <<= 4;
      acc += hf_tab_term(tab[k], nib);
      nl = acc <= HF_THR;
      if ((k & 63u) == 63u)
      {
        uint32_t p = acc >> HF_FRAC_BITS;
        if (k & 64u)
        {
          uint64_t b = (prev + p) & 0xFFu;
          s0 = (s0 << 8) | (s1 >> 56);
          s1 = (s1 << 8) | (s2 >> 56);
          s2 = (s2 << 8) | (s3 >> 56);
          s3 = (s3 << 8) | b;
        }
        else
          prev = p;
        acc = 0;
      }
      k++;
    }
    if (k < 4096u && nl)
    {
      if ((k & 15u) == 0u)
        cur = w[(k >> 4) & 3u];
      nib = (uint32_t)(cur >> 60);
      cur <<= 4;
      double input = (HF_LDG(&mat[k]) * hashMod) * (double)nib + nonceMod;
      acc += hf_forcomplex_term(input, nib);
      nl = acc <= HF_THR;
      if ((k & 63u) == 63u)
      {
        uint32_t p = acc >> HF_FRAC_BITS;
        if (k & 64u)
        {
          uint64_t b = (prev + p) & 0xFFu;
          s0 = (s0 << 8) | (s1 >> 56);
          s1 = (s1 << 8) | (s2 >> 56);
          s2 = (s2 << 8) | (s3 >> 56);
          s3 = (s3 << 8) | b;
        }
        else
          prev = p;
        acc = 0;
      }
      k++;
    }
  }
  for (int i = 0; i < 8; i++)
  {
    result[i] = hashBytes[i] ^ (uint8_t)(s0 >> (56 - 8 * i));
    result[8 + i] = hashBytes[8 + i] ^ (uint8_t)(s1 >> (56 - 8 * i));
    result[16 + i] = hashBytes[16 + i] ^ (uint8_t)(s2 >> (56 - 8 * i));
    result[24 + i] = hashBytes[24 + i] ^ (uint8_t)(s3 >> (56 - 8 * i));
  }
}

#endif /* HOOHASH_FAST_H */
