#!/bin/bash
mkdir -p ../../../releases/hoominer/cubins
for arch in 50 52 60 61 70 75 80 86 89 90 100 120; do
    nvcc -arch=compute_$arch -code=sm_$arch  -cubin hoohash.cu -o ../../../releases/hoominer/cubins/hoohash_sm_${arch}.cubin \
         -I/usr/local/cuda/include -I/usr/include \
         -fmad=false -prec-div=true -expt-relaxed-constexpr
done

# Portable PTX fallback: the miner JIT-compiles this on GPUs that have no
# matching cubin (newer architectures). -fmad=false keeps the emitted
# mul/add as .rn instructions, so the JIT cannot fuse them and change hashes.
nvcc -arch=compute_50 -ptx hoohash.cu -o ../../../releases/hoominer/cubins/hoohash.ptx \
     -I/usr/local/cuda/include -I/usr/include \
     -fmad=false -prec-div=true -expt-relaxed-constexpr

# -ccbin=/usr/bin/g++13 