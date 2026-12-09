# Compile an OpenCL kernel file and print register/scratch usage from the AMD code object.
import sys, re, pyopencl as cl
src = open(sys.argv[1]).read()
opts = sys.argv[2] if len(sys.argv) > 2 else "-O3 -cl-std=CL1.2"
ctx = cl.Context([cl.get_platforms()[0].get_devices()[0]])
prg = cl.Program(ctx, src).build(options=opts)
binary = prg.get_info(cl.program_info.BINARIES)[0]
if '--save-bin' in sys.argv: open(sys.argv[1] + '.bin', 'wb').write(binary)
k = cl.Kernel(prg, "Hoohash_hash")
d = ctx.devices[0]
print("private mem", k.get_work_group_info(cl.kernel_work_group_info.PRIVATE_MEM_SIZE, d))
print("local mem", k.get_work_group_info(cl.kernel_work_group_info.LOCAL_MEM_SIZE, d))
txt = binary.decode("latin1")
for key in ["vgpr_count", "sgpr_count", "private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count", "wavefront_size", "max_flat_workgroup_size"]:
    for m in re.finditer(r"\." + key + r".{0,3}?([\x00-\x7f]{0,6})", txt):
        pass
# msgpack metadata: search keys followed by small ints
import struct
def find(key):
    out = []
    kb = ("." + key).encode()
    i = binary.find(kb)
    while i >= 0:
        j = i + len(kb)
        b = binary[j]
        if b < 0x80: out.append(b)
        elif b == 0xcc: out.append(binary[j+1])
        elif b == 0xcd: out.append(struct.unpack(">H", binary[j+1:j+3])[0])
        elif b == 0xce: out.append(struct.unpack(">I", binary[j+1:j+5])[0])
        i = binary.find(kb, i + 1)
    return out
for key in ["vgpr_count", "sgpr_count", "private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count", "wavefront_size"]:
    print(key, find(key))
