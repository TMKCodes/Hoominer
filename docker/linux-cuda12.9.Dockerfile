# Linux miner with CUDA 12.9 on manylinux2014 (CentOS 7, glibc 2.17), the oldest
# glibc these toolkits run on: NVIDIA drivers from 525, Maxwell (sm_50) and
# newer. CUDA 13.5 only compiles kernels for GPUs that 12.9 does not know.
# Built by docker-build.sh.
FROM quay.io/pypa/manylinux2014_x86_64@sha256:f81113e126974508e12937930bb5a5bcee46584068c63bad39b0c2f55b9ed302 AS tools
WORKDIR /hoominer
# CentOS 7 is archived; vault.centos.org refuses some files at times, so try the
# kernel.org and CERN mirrors first. Packages are signature-checked either way.
RUN sed -i -E 's#^baseurl=https?://vault.centos.org/centos/(.*)#baseurl=https://archive.kernel.org/centos-vault/centos/\1\n        https://linuxsoft.cern.ch/centos-vault/centos/\1\n        https://vault.centos.org/centos/\1#' /etc/yum.repos.d/*.repo
RUN yum install -y gmp-devel gmp-static ocl-icd-devel opencl-headers texinfo gettext-devel \
        perl-IPC-Cmd perl-Data-Dumper perl-Time-Piece && yum clean all \
    && ln -s /usr/lib64/libgmp.a /usr/local/lib/libgmp.a

FROM tools AS cuda
COPY docker/install-cuda.py /tmp/
RUN "$(ls -d /opt/python/cp31*/bin/python | tail -1)" /tmp/install-cuda.py 12.9.1 13.5.1

FROM tools AS openssl
# CentOS 7 only has OpenSSL versions that no longer get security fixes.
ARG OPENSSL=openssl-3.5.10
ARG OPENSSL_SHA256=809c73022dfbda5dc7c6c6908cb838d59cbbace61c02f4e6b5cbf0b3c456ca03
RUN curl -fsSL "https://github.com/openssl/openssl/releases/download/$OPENSSL/$OPENSSL.tar.gz" -o /tmp/openssl.tar.gz \
    && echo "$OPENSSL_SHA256  /tmp/openssl.tar.gz" | sha256sum -c - \
    && mkdir /tmp/openssl && tar -xf /tmp/openssl.tar.gz -C /tmp/openssl --strip-components=1 \
    && cd /tmp/openssl && ./Configure linux-x86_64 --prefix=/usr/local --libdir=lib --openssldir=/etc/ssl \
        no-shared no-module no-tests no-apps no-docs \
    && make -j"$(nproc)" && make install_dev DESTDIR=/out

FROM cuda AS cubins
COPY Makefile .
COPY algorithms/GPU algorithms/GPU
RUN make CUDA=1 cubins

FROM cuda AS build
COPY --from=openssl /out/usr/local /usr/local
# Libraries from the submodules, rebuilt only when those change.
COPY Makefile .
COPY algorithms/blake3 algorithms/blake3
COPY external external
RUN python="$(ls -d /opt/python/cp31*/bin/python | tail -1)" \
    && "$python" -m venv /tmp/meson && /tmp/meson/bin/pip install -q meson ninja \
    && PATH="/tmp/meson/bin:$PATH" && meson setup /tmp/pciaccess external/libpciaccess \
        --default-library=static --buildtype=release --prefix=/usr/local --libdir=lib \
    && meson install -C /tmp/pciaccess
RUN make CUDA=1 -j"$(nproc)" deps
COPY algorithms/hoohash algorithms/hoohash
COPY src src
RUN make CUDA=1 -j"$(nproc)" && ldd build/hoominer && build/hoominer --version

FROM scratch
COPY --from=build /hoominer/build/hoominer /hoominer
COPY --from=cubins /hoominer/releases/hoominer/cubins /cubins
