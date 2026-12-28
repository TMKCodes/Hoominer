#!/bin/bash
set -e
git pull
git submodule update --init
# Embed the OpenCL kernel BEFORE compiling so the binary ships the current kernel.
cd ./algorithms/GPU/OpenCL/Hoohash/
xxd -i Hoohash.cl > hoohash_cl_data.inc
mv hoohash_cl_data.inc ../../../../src/hoohash_cl_data.inc
cd ../../../../
make clean && make STATIC=1 -j$(nproc)
# cd ./algorithms/GPU/CUDA
# ./compile.sh
# cd ../../..
cp ./build/hoominer ./releases/hoominer/hoominer
chmod +x ./releases/hoominer/hoominer
cd ./releases/
rm -rf hoominer.tar.gz
tar -czvf hoominer.tar.gz hoominer/
cd ..
#rsync -avz --progress ./releases/hoominer/ tonto@192.168.122.1:/mnt/st3/tonto/Hoosat-Repositories/HTN/hoominer/releases/hoominer/