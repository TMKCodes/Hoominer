# Quick timing of Hoohash_hash variants (no verification; profiling only).
# usage: ktime.py kernel.cl [build options] [--local N]
import sys, time, numpy as np, pyopencl as cl
args = sys.argv[1:]
local = 256
if "--local" in args:
    i = args.index("--local"); local = int(args[i+1]); del args[i:i+2]
src = open(args[0]).read()
opts = "-O3 -cl-std=CL1.2 " + (args[1] if len(args) > 1 else "")
ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
q = cl.CommandQueue(ctx, properties=cl.command_queue_properties.PROFILING_ENABLE)
prg = cl.Program(ctx, src).build(options=opts)
k = prg.Hoohash_hash
rng = np.random.default_rng(1)
mf = cl.mem_flags
mat = (rng.integers(0, 2**32, 4096).astype(np.float64) / 4294967295.0 * 1e6)
ms = mat * 0.0001
hdr = rng.integers(0, 256, 32).astype(np.uint8)
ts = np.array([1700000000000], dtype=np.int64)
tgt = np.zeros(32, np.uint8)
res = np.zeros(40, np.uint8)
B = lambda a: cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
bh, bt, bm, bg, bms = B(hdr), B(ts), B(mat), B(tgt), B(ms)
br = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=res)
G = 256 * 32 * 64
def run(start):
    k(q, (G,), (local,), np.uint64(local), np.uint64(start), bh, bt, bm, bg, br, bms)
run(0); q.finish()
t0 = time.perf_counter(); n = 0
while time.perf_counter() - t0 < 5:
    run(n * G + 12345); n += 1
    q.finish()
dt = time.perf_counter() - t0
print(f"{G*n/dt/1e6:.3f} MH/s  ({args[0].split('/')[-1]} {args[1] if len(args)>1 else ''})")
