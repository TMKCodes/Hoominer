# Dump the gfx ISA of an OpenCL kernel with the AMD driver's -save-temps option.
# usage: isa.py kernel.cl outdir [extra build options]
# Writes _temp_0_<gfx>.s (ISA, with NumVgprs / ScratchSize per kernel) and friends into outdir.
import os, sys, pyopencl as cl
src = open(sys.argv[1]).read()
out = os.path.abspath(sys.argv[2]); os.makedirs(out, exist_ok=True)
os.chdir(out)
ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
cl.Program(ctx, src).build(options="-O3 -cl-std=CL1.2 -save-temps " + " ".join(sys.argv[3:]))
print("\n".join(sorted(os.listdir(out))))
