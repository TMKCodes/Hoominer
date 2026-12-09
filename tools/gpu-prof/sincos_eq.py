# Check bitwise sin(x) == sincos(x).sin and cos(x) == sincos(x).cos on the GPU.
import numpy as np, pyopencl as cl
src = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
__kernel void t(__global const double *x, __global ulong *bad) {
  size_t i = get_global_id(0);
  double c; double s = sincos(x[i], &c);
  double s2 = sin(x[i]); double c2 = cos(x[i]);
  if (as_ulong(s) != as_ulong(s2) || as_ulong(c) != as_ulong(c2)) atom_inc(bad);
}"""
ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]]); q = cl.CommandQueue(ctx)
prg = cl.Program(ctx, "#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable\n" + src).build("-O3 -cl-std=CL1.2")
rng = np.random.default_rng(7); total = 0; badn = 0
for it in range(40):
    n = 1 << 22
    kind = it % 4
    if kind == 0: x = rng.uniform(0, 6.5e16, n)            # nonlinear inputs
    elif kind == 1: x = rng.uniform(0, 1e6, n)             # small args
    elif kind == 2: x = np.exp(rng.uniform(-5, 39, n))     # log-uniform
    else: x = rng.uniform(-1e17, 1e17, n)
    x = x.astype(np.float64)
    bx = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=x)
    bad = np.zeros(1, np.uint64); bb = cl.Buffer(ctx, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=bad)
    prg.t(q, (n,), None, bx, bb); cl.enqueue_copy(q, bad, bb); total += n; badn += int(bad[0])
print("checked", total, "mismatches", badn)
