/*
 * This file is part of the Hoohash project.
 *
 * Copyright (C) 2024 Toni Lukkaroinen
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 *
 * Author: Toni Lukkaroinen
 */

#include <stdint.h>
#include <string.h>
#include <math.h>
#include <blake3.h>
#include "hoohash_v2.h"

/* No FMA contraction allowed. GCC ignores this pragma, so the Makefile also passes -ffp-contract=off. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/* All constants are hex floats so no implementation depends on decimal parsing. */
#define HOO_TWO_PI 0x1.921fb54442d18p+2 /* 2*pi rounded to double */
#define HOO_PI 0x1.921fb54442d18p+1     /* pi rounded to double   */

/* Correctly rounded 1/n! */
#define INV_F2 0x1.0000000000000p-1
#define INV_F3 0x1.5555555555555p-3
#define INV_F4 0x1.5555555555555p-5
#define INV_F5 0x1.1111111111111p-7
#define INV_F6 0x1.6c16c16c16c17p-10
#define INV_F7 0x1.a01a01a01a01ap-13
#define INV_F8 0x1.a01a01a01a01ap-16
#define INV_F9 0x1.71de3a556c734p-19
#define INV_F10 0x1.27e4fb7789f5cp-22
#define INV_F11 0x1.ae64567f544e4p-26
#define INV_F12 0x1.1eed8eff8d898p-29
#define INV_F13 0x1.6124613a86d09p-33
#define INV_F14 0x1.93974a8c07c9dp-37
#define INV_F15 0x1.ae7f3e733b81fp-41
#define INV_F16 0x1.ae7f3e733b81fp-45
#define INV_F17 0x1.952c77030ad4ap-49
#define INV_F18 0x1.6827863b97d97p-53
#define INV_F19 0x1.2f49b46814157p-57
#define INV_F20 0x1.e542ba4020225p-62
#define INV_F21 0x1.71b8ef6dcf572p-66
#define INV_F22 0x1.0ce396db7f853p-70
#define INV_F23 0x1.761b41316381ap-75
#define INV_F24 0x1.f2cf01972f578p-80
#define INV_F25 0x1.3f3ccdd165fa9p-84

/*
 * Reduce x to u in [-pi, pi). fmod is exact (the remainder is always representable),
 * so this is deterministic. For huge |x| it is not the mathematical x mod 2pi, which
 * does not matter for a hash: HooSin/HooCos stay bounded, smooth sin/cos-like functions.
 */
static double HooReduce(double x)
{
    double t = fmod(x, HOO_TWO_PI);
    if (t < 0.0)
    {
        t = t + HOO_TWO_PI;
    }
    return t - HOO_PI;
}

/* sin(u), Taylor series to u^25, Horner form. |error| < 3e-15 on [-pi, pi]. */
static double HooSinPoly(double u)
{
    double u2 = u * u;
    double s = INV_F25;
    s = s * u2 - INV_F23;
    s = s * u2 + INV_F21;
    s = s * u2 - INV_F19;
    s = s * u2 + INV_F17;
    s = s * u2 - INV_F15;
    s = s * u2 + INV_F13;
    s = s * u2 - INV_F11;
    s = s * u2 + INV_F9;
    s = s * u2 - INV_F7;
    s = s * u2 + INV_F5;
    s = s * u2 - INV_F3;
    s = s * u2 + 1.0;
    return s * u;
}

/* cos(u), Taylor series to u^24, Horner form. |error| < 3e-14 on [-pi, pi]. */
static double HooCosPoly(double u)
{
    double u2 = u * u;
    double c = INV_F24;
    c = c * u2 - INV_F22;
    c = c * u2 + INV_F20;
    c = c * u2 - INV_F18;
    c = c * u2 + INV_F16;
    c = c * u2 - INV_F14;
    c = c * u2 + INV_F12;
    c = c * u2 - INV_F10;
    c = c * u2 + INV_F8;
    c = c * u2 - INV_F6;
    c = c * u2 + INV_F4;
    c = c * u2 - INV_F2;
    c = c * u2 + 1.0;
    return c;
}

/* sin(t) = -sin(t - pi), cos(t) = -cos(t - pi) */
double HooSin(double x) { return -HooSinPoly(HooReduce(x)); }
double HooCos(double x) { return -HooCosPoly(HooReduce(x)); }

/* exp(y), Taylor series to y^20, Horner form. Only called with |y| <= ~1.42 (sin + cos). */
double HooExp(double y)
{
    double e = INV_F20;
    e = e * y + INV_F19;
    e = e * y + INV_F18;
    e = e * y + INV_F17;
    e = e * y + INV_F16;
    e = e * y + INV_F15;
    e = e * y + INV_F14;
    e = e * y + INV_F13;
    e = e * y + INV_F12;
    e = e * y + INV_F11;
    e = e * y + INV_F10;
    e = e * y + INV_F9;
    e = e * y + INV_F8;
    e = e * y + INV_F7;
    e = e * y + INV_F6;
    e = e * y + INV_F5;
    e = e * y + INV_F4;
    e = e * y + INV_F3;
    e = e * y + INV_F2;
    e = e * y + 1.0;
    e = e * y + 1.0;
    return e;
}

/* ---- Below: identical to v1.1.0 except sin/cos/exp -> HooSin/HooCos/HooExp ---- */

static double V2MediumComplexNonLinear(double x)
{
    double r = HooReduce(x); /* shared reduction: sin and cos of the same argument */
    return HooExp(-HooSinPoly(r) - HooCosPoly(r));
}

static double V2IntermediateComplexNonLinear(double x)
{
    if (x == PI / 2 || x == 3 * PI / 2)
    {
        return 0; // Avoid singularity
    }
    double s = HooSin(x);
    return s * s;
}

static double V2HighComplexNonLinear(double x)
{
    return 1.0 / sqrt(fabs(x) + 1); /* sqrt and / are correctly rounded: deterministic */
}

#define V2_COMPLEX_TRANSFORM_MULTIPLIER 0.000001

static double V2ComplexNonLinear(double x)
{
    double transformFactorOne = (x * V2_COMPLEX_TRANSFORM_MULTIPLIER) / 8.0 - floor((x * V2_COMPLEX_TRANSFORM_MULTIPLIER) / 8.0);
    double transformFactorTwo = (x * V2_COMPLEX_TRANSFORM_MULTIPLIER) / 4.0 - floor((x * V2_COMPLEX_TRANSFORM_MULTIPLIER) / 4.0);
    double (*f)(double);
    if (transformFactorOne < 0.33)
    {
        f = V2MediumComplexNonLinear;
    }
    else if (transformFactorOne < 0.66)
    {
        f = V2IntermediateComplexNonLinear;
    }
    else
    {
        f = V2HighComplexNonLinear;
    }
    if (transformFactorTwo < 0.25)
    {
        return f(x + (1 + transformFactorTwo));
    }
    else if (transformFactorTwo < 0.5)
    {
        return f(x - (1 + transformFactorTwo));
    }
    else if (transformFactorTwo < 0.75)
    {
        return f(x * (1 + transformFactorTwo));
    }
    return f(x / (1 + transformFactorTwo));
}

static double V2ForComplex(double forComplex)
{
    double complex;
    double rounds = 1;
    complex = V2ComplexNonLinear(forComplex);
    while (isnan(complex) || isinf(complex))
    {
        forComplex = forComplex * 0.1;
        if (forComplex <= 0.0000000000001)
        {
            return 0 * (double)rounds;
        }
        rounds++;
    }
    return complex * (double)rounds;
}

static double V2TransformFactor(double x)
{
    const double granularity = 1024.0;
    return x / granularity - floor(x / granularity);
}

static uint64_t v2_rotl64(const uint64_t x, int k)
{
    return (x << k) | (x >> (64 - k));
}

void HoohashV2MatrixMultiplication(double mat[64][64], const uint8_t *hashBytes, uint8_t *output, uint64_t nonce)
{
    uint8_t scaledValues[32] = {0};
    uint8_t vector[64] = {0};
    double product[64] = {0};
    uint8_t result[32] = {0};
    uint32_t H[8] = {0};
    for (int i = 0; i < 8; i++)
    {
        H[i] = ((uint32_t)hashBytes[i * 4] << 24) | ((uint32_t)hashBytes[i * 4 + 1] << 16) |
               ((uint32_t)hashBytes[i * 4 + 2] << 8) | (uint32_t)hashBytes[i * 4 + 3];
    }
    double hashMod = (double)(H[0] ^ H[1] ^ H[2] ^ H[3] ^ H[4] ^ H[5] ^ H[6] ^ H[7]);
    double nonceMod = (nonce & 0xFF);
    double divider = 0.0001;
    double multiplier = 1234;
    double sw = 0.0;

    for (int i = 0; i < 32; i++)
    {
        vector[2 * i] = hashBytes[i] >> 4;
        vector[2 * i + 1] = hashBytes[i] & 0x0F;
    }

    for (int i = 0; i < 64; i++)
    {
        for (int j = 0; j < 64; j++)
        {
            if (sw <= 0.02)
            {
                double input = (mat[i][j] * hashMod * (double)vector[j] + nonceMod);
                double output = V2ForComplex(input) * (double)vector[j] * multiplier;
                product[i] += output;
            }
            else
            {
                double output = mat[i][j] * divider * (double)vector[j];
                product[i] += output;
            }
            sw = V2TransformFactor(product[i]);
        }
    }

    /* v2: fold all 64 IEEE-754 bits of both products into the byte (v1 used only the
     * low byte of the integer part). Any single-bit difference changes the result. */
    for (int i = 0; i < 64; i += 2)
    {
        uint64_t a, b;
        memcpy(&a, &product[i], sizeof(a));
        memcpy(&b, &product[i + 1], sizeof(b));
        uint64_t v = a ^ v2_rotl64(b, 32);
        v ^= v >> 32;
        v ^= v >> 16;
        v ^= v >> 8;
        scaledValues[i / 2] = (uint8_t)(v & 0xFF);
    }

    for (int i = 0; i < 32; i++)
    {
        result[i] = hashBytes[i] ^ scaledValues[i];
    }
    blake3_hasher hasher;
    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, result, DOMAIN_HASH_SIZE);
    blake3_hasher_finalize(&hasher, output, DOMAIN_HASH_SIZE);
}

void CalculateProofOfWorkValueV2(State *state, uint8_t *result)
{
    blake3_hasher hasher;
    uint8_t firstPass[DOMAIN_HASH_SIZE];
    uint8_t zeroes[DOMAIN_HASH_SIZE] = {0};

    blake3_hasher_init(&hasher);
    blake3_hasher_update(&hasher, state->PrevHeader, DOMAIN_HASH_SIZE);
    blake3_hasher_update(&hasher, &state->Timestamp, sizeof(state->Timestamp));
    blake3_hasher_update(&hasher, zeroes, DOMAIN_HASH_SIZE);
    blake3_hasher_update(&hasher, &state->Nonce, sizeof(state->Nonce));
    blake3_hasher_finalize(&hasher, firstPass, DOMAIN_HASH_SIZE);

    HoohashV2MatrixMultiplication(state->mat, firstPass, result, state->Nonce);
}
