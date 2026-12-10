# A/B screen of two Hoohash kernels with ktime.py (no verification; profiling only).
# usage: ab.py [-a A.cl] [-b B.cl] [-n ROUNDS] [-o "build options"] [--local N] [--nlb N]
#   A defaults to the kernel at git HEAD, B to the working-tree kernel.
#   Each round runs ktime.py on A, then on B (alternating, so drift hits both);
#   prints every round's values, both medians and B/A.
import os, re, statistics, subprocess, sys, tempfile, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KREL = "algorithms/GPU/OpenCL/Hoohash/Hoohash.cl"

ap = argparse.ArgumentParser()
ap.add_argument("-a", help="kernel A (default: git HEAD)")
ap.add_argument("-b", help="kernel B (default: working tree)")
ap.add_argument("-n", type=int, default=4, help="rounds (default 4)")
ap.add_argument("-o", default="-DHOOHASH_RDNA=1", help="build options (default -DHOOHASH_RDNA=1)")
ap.add_argument("--local", type=int, default=1024)
ap.add_argument("--nlb", type=int, default=0)
ap.add_argument("--python", default=sys.executable, help="interpreter with pyopencl")
args = ap.parse_args()

if args.a:
    a = args.a
else:
    src = subprocess.run(["git", "show", "HEAD:" + KREL], cwd=ROOT, capture_output=True,
                         check=True).stdout
    fd, a = tempfile.mkstemp(suffix="-head.cl")
    os.write(fd, src); os.close(fd)
b = args.b or os.path.join(ROOT, KREL)

def ktime(path):
    cmd = [args.python, os.path.join(HERE, "ktime.py"), path, args.o, "--local", str(args.local)]
    if args.nlb:
        cmd += ["--nlb", str(args.nlb)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    m = re.search(r"([0-9.]+) MH/s", out.stdout)
    if not m:
        sys.exit(f"ktime failed on {path}:\n{out.stdout}\n{out.stderr[-3000:]}")
    return float(m.group(1))

ra, rb = [], []
for i in range(args.n):
    ra.append(ktime(a)); rb.append(ktime(b))
    print(f"round {i + 1}: A {ra[-1]:.3f}  B {rb[-1]:.3f}  B/A {rb[-1] / ra[-1] - 1:+.2%}", flush=True)
ma, mb = statistics.median(ra), statistics.median(rb)
print(f"median: A {ma:.3f}  B {mb:.3f}  B/A {mb / ma - 1:+.2%}  "
      f"(rounds B > A: {sum(y > x for x, y in zip(ra, rb))}/{args.n})")
