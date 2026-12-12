# Quick timing of Hoohash_hash variants (no verification; profiling only).
# usage: ktime.py kernel.cl [build options] [--local N] [--nlb N]
# --nlb sets the NL_BATCH_WG kernel argument (default 0 = the kernel's compiled value).
import sys, time, numpy as np, pyopencl as cl
args = sys.argv[1:]
local = 256
nlb = 0
if "--local" in args:
    i = args.index("--local"); local = int(args[i+1]); del args[i:i+2]
if "--nlb" in args:
    i = args.index("--nlb"); nlb = int(args[i+1]); del args[i:i+2]
src = open(args[0]).read()
opts = "-O3 -cl-std=CL1.2 " + (args[1] if len(args) > 1 else "")
ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
prg = cl.Program(ctx, src).build(options=opts)
k = prg.Hoohash_hash
extra = [np.uint32(nlb)] if k.num_args > 8 else []  # older kernels: no NL_BATCH_WG argument
rng = np.random.default_rng(1)
mf = cl.mem_flags
mat = (rng.integers(0, 2**32, 4096).astype(np.float64) / 4294967295.0 * 1e6)
# Linear-term table, as the host builds it: tab[16k + v] = (mat[k] * 1e-4) * v.
ms = ((mat * 0.0001)[:, None] * np.arange(16)[None, :]).ravel()
ms = np.concatenate([ms, np.zeros(16)])  # host padding row (see opencl-host.h)
if "HOOHASH_FAST=1" in opts:
    # Fast kernel: the same terms in units of 2^-22, rounded, mod 2^32 (uint).
    ms = np.floor(ms * 4194304.0 + 0.5).astype(np.uint64).astype(np.uint32)
hdr = rng.integers(0, 256, 32).astype(np.uint8)
ts = np.array([1700000000000], dtype=np.int64)
tgt = np.zeros(32, np.uint8)
res = np.zeros(40, np.uint8)
B = lambda a: cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
bh, bt, bm, bg, bms = B(hdr), B(ts), B(mat), B(tgt), B(ms)
br = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=res)
G = 256 * 32 * 64
def run(start):
    k(q, (G,), (local,), np.uint64(local), np.uint64(start), bh, bt, bm, bg, br, bms, *extra)
run(0); q.finish()
t0 = time.perf_counter(); n = 0
while time.perf_counter() - t0 < 5:
    run(n * G + 12345); n += 1
    q.finish()
dt = time.perf_counter() - t0
print(f"{G*n/dt/1e6:.3f} MH/s  ({args[0].split('/')[-1]} {args[1] if len(args)>1 else ''})")
