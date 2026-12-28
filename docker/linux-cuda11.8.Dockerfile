# Linux miner with CUDA 11.8 on Ubuntu 20.04 (glibc 2.31): NVIDIA drivers from
# 450, Kepler (sm_35) to RTX 40. Newer GPUs use the PTX fallback.
# Built by docker-build.sh.
FROM ubuntu:20.04 AS tools
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /hoominer
# Packages first, so that source changes do not reinstall them. The sources are
# not there yet, which linux-deps.sh reports; the check below is the real one.
COPY linux-deps.sh .
RUN ./linux-deps.sh --cuda=11.8 --install || true

FROM tools AS cubins
COPY Makefile .
COPY algorithms/GPU algorithms/GPU
RUN make CUDA=1 cubins

FROM tools AS build
# Libraries from the submodules, rebuilt only when those change.
COPY Makefile .
COPY algorithms/blake3 algorithms/blake3
COPY external external
RUN make CUDA=1 -j"$(nproc)" deps
COPY algorithms/hoohash algorithms/hoohash
COPY src src
RUN ./linux-deps.sh --cuda=11.8 && make CUDA=1 -j"$(nproc)" && ./linux-deps.sh --runtime

FROM scratch
COPY --from=build /hoominer/build/hoominer /hoominer
COPY --from=cubins /hoominer/releases/hoominer/cubins /cubins
