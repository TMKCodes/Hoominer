# Phase profile of the work-group path (no verification; profiling only).
# usage: phase.py kernel.cl ["build options"] [--local N] [--nlb N] [-s SECONDS] [--keep out.cl]
#
# Builds a profiling copy of the kernel (the kernel file itself is not changed):
#  - the Pepepow_hash kernel is cut (it calls the matrix step without the extra argument);
#  - Hoohash_hash gets `__global ulong *hprof` as its LAST argument (after nl_batch_wg), and the
#    matrix-step macro passes it on to HoohashMatrixMultiplicationWG;
#  - s_memtime is read at each phase boundary of the batch loop (end of the linear phase, before
#    and after every barrier, end of the batch) and the difference is accumulated per wave,
#    plus the batch count; lane 0 of each wave atom_adds its totals into hprof once per hash;
#  - the batch-loop exit is made uniform (readfirstlane of the active-lane count, the same in
#    every lane), so the accumulators live in SGPRs: the marks cost ~2% instead of ~28%.
# Phases: linear | queue | barrier-1 wait | <stage> | barrier-2 wait | ... | apply, where the
# stages are "eval" with two barriers and "dense", "eval" with three.
# Prints clocks per batch per wave for each phase and batches per wave. Marks sit at uniform
# points between phases, but the compiler may still move work across them: compare two kernels
# with the same tool rather than reading the absolute split too literally.
import re, sys, time, argparse, numpy as np, pyopencl as cl

ap = argparse.ArgumentParser()
ap.add_argument("kernel")
ap.add_argument("opts", nargs="?", default="-DHOOHASH_RDNA=1")
ap.add_argument("--local", type=int, default=1024)
ap.add_argument("--nlb", type=int, default=0)
ap.add_argument("-s", type=float, default=5.0, help="seconds of launches (default 5)")
ap.add_argument("--keep", help="write the profiling copy here")
args = ap.parse_args()

src = open(args.kernel, newline="").read().replace("\r\n", "\n")

def sub1(pat, rep, s, what):
    s2, n = re.subn(pat, rep, s, count=1, flags=re.S)
    if n != 1:
        sys.exit(f"phase.py: anchor not found: {what}")
    return s2

# 1. Cut Pepepow_hash (to the end of the file).
i = src.find("__kernel HOOHASH_KERNEL_ATTR void Pepepow_hash")
if i < 0:
    sys.exit("phase.py: anchor not found: Pepepow_hash")
j = src.rfind("\n#if !HOOHASH_V2", 0, i)  # its #if (closed at the end of the file) and comment block
if j < 0 or i - j >= 400:
    j = src.rfind("\n//", 0, i)  # older kernels: just the comment block
src = src[: j if j > 0 and i - j < 400 else i] + "\n"

# 2. Extra argument: matrix step function, macro call, kernel signature.
src = sub1(r"(void HoohashMatrixMultiplicationWG\(.*?const uint nl_batch)\)",
           r"\1, __global ulong *hprof)", src, "WG function signature")
src = sub1(r"(\(nlb\) \? \(nlb\) : \(uint\)NL_BATCH_WG)\)", r"\1, hprof)", src, "macro call")
src = sub1(r"(void (?:Hoohash_hash|HOOHASH_KERNEL_NAME)\(.*?const uint nl_batch_wg)\)",
           r"\1, __global ulong *hprof)", src, "kernel signature")

# 3. Marks. HP_MARK(i) adds the time since the last mark to phase i.
MARK = ("#define HP_MARK(i) { ulong hp_t_ = __builtin_amdgcn_s_memtime(); "
        "hp[i] += hp_t_ - hp_last; hp_last = hp_t_; }\n")
lo = src.find("\n  uint parity = 0;\n")
hi = src.find("\n    parity ^= 1u;\n", lo)
if lo < 0 or hi < 0:
    sys.exit("phase.py: anchor not found: batch loop (parity)")
BAR = "\n    barrier(CLK_LOCAL_MEM_FENCE);\n"
parts = src[lo:hi].split(BAR)
nbar = len(parts) - 1
if nbar < 1:
    sys.exit("phase.py: anchor not found: barriers in the batch loop")
STAGES = {2: ["eval"], 3: ["dense", "eval"]}.get(nbar, [f"stage {i + 1}" for i in range(nbar - 1)])
NAMES = ["linear", "queue"]
for i in range(nbar):
    NAMES += [f"barrier-{i + 1} wait", STAGES[i] if i < nbar - 1 else "apply"]
NP = len(NAMES)  # hp[NP] counts batches
loop = parts[0]
for i, part in enumerate(parts[1:]):
    loop += f"\n    HP_MARK({2 * i + 1}){BAR}    HP_MARK({2 * i + 2})\n" + part
src = src[:lo] + loop + src[hi:]
src = sub1(r"(\n  uint parity = 0;\n)", "\\1  ulong hp[%d] = {0};\n" % (NP + 1) +
           "  ulong hp_last = __builtin_amdgcn_s_memtime();\n", src, "parity init")
src = sub1(r"(\n    __local uint \*c = q->cnt\[parity\];)", "\n    HP_MARK(0)\\1", src, "end of linear")
src = sub1(r"(\n    parity \^= 1u;\n)", "\\1    HP_MARK(%d)\n    hp[%d] += 1;\n" % (NP - 1, NP),
           src, "end of batch")
# Uniform loop exit (nA is the same in every lane), so the accumulators can live in SGPRs.
src = sub1(r"if \(nA == 0u\)", "if (__builtin_amdgcn_readfirstlane(nA) == 0u)", src, "loop exit")
src = sub1(r"(\n  ulong s0 = \(\(ulong\)w0 << 32\) \| w1)",
           "\n  if ((lid & 31u) == 0u) {\n    for (int i_ = 0; i_ <= %d; i_++)\n" % NP +
           "      atom_add(&hprof[i_], hp[i_]);\n    atom_add(&hprof[%d], 1ul);\n  }\\1" % (NP + 1),
           src, "after the batch loop")
src = "#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable\n" + MARK + src
if args.keep:
    open(args.keep, "w").write(src)

# Synthetic job, same as ktime.py.
opts = "-O3 -cl-std=CL1.2 " + args.opts
ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
q = cl.CommandQueue(ctx)
kname = "HoohashV2_hash" if re.search(r"-DHOOHASH_V2(=1)?(\s|$)", opts) else "Hoohash_hash"
k = getattr(cl.Program(ctx, src).build(options=opts), kname)
rng = np.random.default_rng(1)
mf = cl.mem_flags
mat = (rng.integers(0, 2**32, 4096).astype(np.float64) / 4294967295.0 * 1e6)
ms = ((mat * 0.0001)[:, None] * np.arange(16)[None, :]).ravel()
ms = np.concatenate([ms, np.zeros(16)])
hdr = rng.integers(0, 256, 32).astype(np.uint8)
ts = np.array([1700000000000], dtype=np.int64)
B = lambda a: cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a)
bh, bt, bm, bg, bms = B(hdr), B(ts), B(mat), B(np.zeros(32, np.uint8)), B(ms)
br = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(40, np.uint8))
prof = np.zeros(NP + 2, np.uint64)
bp = cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=prof)
G = 256 * 32 * 64
def run(start):
    k(q, (G,), (args.local,), np.uint64(args.local), np.uint64(start), bh, bt, bm, bg, br, bms,
      np.uint32(args.nlb), bp)
run(0); q.finish()
cl.enqueue_fill_buffer(q, bp, np.uint64(0), 0, 8 * (NP + 2)); q.finish()
t0 = time.perf_counter(); n = 0
while time.perf_counter() - t0 < args.s:
    run(n * G + 12345); n += 1
    q.finish()
dt = time.perf_counter() - t0
cl.enqueue_copy(q, prof, bp); q.finish()
batches = int(prof[NP])
print(f"{G * n / dt / 1e6:.3f} MH/s with marks  ({args.kernel})")
print(f"batches per wave {batches / prof[NP + 1]:.1f}")
tot = 0
for i, nm in enumerate(NAMES):
    c = prof[i] / batches
    tot += c
    print(f"  {nm:15s} {c:8.0f} clk")
print(f"  {'total':15s} {tot:8.0f} clk per batch per wave")
