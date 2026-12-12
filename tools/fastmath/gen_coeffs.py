#!/usr/bin/env python3
"""
Constants for the fast (fixed-point) Hoohash v1.1.0 matrix step: the bits of
2/pi for the integer argument reduction, and minimax polynomials for
sin / cos (scaled per use) and 2^w. Prints C defines; paste them into
algorithms/GPU/hoohash_fast.h (and the OpenCL kernel).

    .venv-prof/Scripts/python tools/fastmath/gen_coeffs.py

Fits are Lawson-iterated weighted least squares on a dense grid (converges to
the minimax fit); the reported error is the fitted function's, before
fixed-point rounding (tools/fastmath/model.c measures the rest).
"""
import math
from decimal import Decimal, getcontext

import numpy as np

getcontext().prec = 80


def pi_decimal():
    # Machin: pi = 16 atan(1/5) - 4 atan(1/239)
    def atan_inv(x):
        x = Decimal(x)
        s, t, n, sign = Decimal(0), 1 / x, 1, 1
        x2 = x * x
        while True:
            term = t / n
            if term < Decimal(10) ** -78:
                break
            s += sign * term
            t /= x2
            n += 2
            sign = -sign
        return s

    return 16 * atan_inv(5) - 4 * atan_inv(239)


PI = pi_decimal()


def two_over_pi_words(n):
    v = 2 / PI
    words = []
    for _ in range(n):
        v *= 2**32
        w = int(v)
        words.append(w)
        v -= w
    return words


def lawson(f, w, lo, hi, deg, iters=400, n=20001):
    x = np.linspace(lo, hi, n)
    y = f(x)
    wt = w(x)
    lam = np.ones_like(x) / n
    V = np.vander(x, deg + 1, increasing=True)
    for _ in range(iters):
        sw = np.sqrt(lam) * wt
        c, *_ = np.linalg.lstsq(V * sw[:, None], y * sw, rcond=None)
        err = np.abs((V @ c - y) * wt)
        lam = lam * err
        lam /= lam.sum()
    err = np.abs((V @ c - y) * wt)
    return c, err.max()


HALF_PI = math.pi / 2
K_MED = math.sqrt(2.0) * math.log2(math.e)  # z = log2(exp(sqrt2 * sin)) = K * sin


def sin_p(tau):  # sin(pi/2 t) / t as a function of tau = t^2
    t = np.sqrt(tau)
    out = np.where(t > 0, np.sin(HALF_PI * t) / np.where(t > 0, t, 1), HALF_PI)
    return out


def cos_c(tau):
    return np.cos(HALF_PI * np.sqrt(tau))


def q(v, bits):
    return int(round(v * 2**bits))


def emit_poly(name, c):
    # a0, a1 in Q61 (int64), a2.. in Q31 (int32)
    out = []
    for i, v in enumerate(c):
        if i < 2:
            out.append(f"#define {name}{i} ((int64_t){q(v, 61)}LL) /* {v:.17g} */")
        else:
            iv = q(v, 31)
            assert -2**31 <= iv < 2**31, (name, i, v)
            out.append(f"#define {name}{i} ((int32_t){iv}) /* {v:.17g} */")
    return out


def main():
    lines = []
    w = two_over_pi_words(5)
    lines.append("/* 2/pi: word j = floor(2/pi * 2^(32(j+1))) mod 2^32 */")
    lines.append("#define HF_2PI_WORDS " + ", ".join(f"0x{x:08X}u" for x in w))

    deg = 5
    # Weight for sin: the error enters as t * dP, |t| = sqrt(tau).
    cs, es = lawson(sin_p, lambda x: np.sqrt(x), 0.0, 0.25, deg)
    cc, ec = lawson(cos_c, lambda x: np.ones_like(x), 0.0, 0.25, deg)
    lines.append(f"/* sin(pi/2 t) = t * P(t^2): max |err| {es:.3g}; cos(pi/2 t) = C(t^2): {ec:.3g} */")
    # Medium: z = K * sin; Intermediate: -cos(2x)/2 -> scale -1/2.
    for tag, scale in (("MED", K_MED), ("INT", -0.5)):
        lines += emit_poly(f"HF_{tag}_S", cs * scale)
        lines += emit_poly(f"HF_{tag}_C", cc * scale)

    # 2^w = 1 + w * L(w), L(w) = (2^w - 1) / w on [-0.5, 0.5]; relative error weight |w| / 2^w.
    def L(x):
        return np.where(np.abs(x) > 1e-12, np.expm1(x * math.log(2)) / np.where(np.abs(x) > 1e-12, x, 1), math.log(2))

    cl, el = lawson(L, lambda x: np.abs(x) / np.exp2(x), -0.5, 0.5, 7)
    lines.append(f"/* 2^w = 1 + w L(w), |w| <= 1/2: max relative err {el:.3g} */")
    lines.append(f"#define HF_EXP_L0 ((int64_t){q(cl[0], 62)}LL) /* {cl[0]:.17g} */")
    for i in range(1, len(cl)):
        lines.append(f"#define HF_EXP_L{i} ((int32_t){q(cl[i], 31)}) /* {cl[i]:.17g} */")
    lines.append(f"/* K = sqrt(2) * log2(e) = {K_MED:.17g} */")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
