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

/*
 * Hoohash v2 (proposal) - fix for the integer approximation break (HTND #149).
 *
 * Differences from v1.1.0, everything else is identical:
 *   1. sin / cos / exp are replaced by HooSin / HooCos / HooExp, built only from
 *      fmod, +, -, * (all exactly or correctly rounded by IEEE-754), so every
 *      conforming FP64 implementation produces bit-identical results.
 *   2. The final pass folds all 64 bits of every product[i] into the hash instead
 *      of only the low byte of its integer part, so any approximation that is not
 *      bit-exact FP64 produces an invalid hash.
 *
 * MUST be compiled without FMA contraction (-ffp-contract=off, nvcc --fmad=false)
 * and with SSE2 / scalar FP64 (no x87 extended precision).
 *
 * Hoominer: copied unchanged from github.com/TMKCodes/hoohash, branch HoohashV2
 * (commit 56f9e9e), except for the include path below. It is the CPU reference
 * for --algorithm hoohashv2 (CPU mining and the GPU checks); the OpenCL version
 * is HoohashV2_hash in Hoohash.cl (built with -DHOOHASH_V2=1). The build
 * compiles this file with -ffp-contract=off (GCC / Clang) or /fp:precise (MSVC).
 */

#ifndef HOOHASH_V2_H
#define HOOHASH_V2_H

#include "../algorithms/hoohash/hoohash.h"

double HooSin(double x);
double HooCos(double x);
double HooExp(double x);

void HoohashV2MatrixMultiplication(double mat[64][64], const uint8_t *hashBytes, uint8_t *output, uint64_t nonce);
void CalculateProofOfWorkValueV2(State *state, uint8_t *result);

#endif
