# The desktop launcher (hoosat-miner.py) as one executable, frozen with
# PyInstaller like windows-package.ps1 does. Built on glibc 2.17, so the same
# file goes into every Linux package. The Python is python-build-standalone,
# because the image's own has no Tk. Built by docker-build.sh.
FROM quay.io/pypa/manylinux2014_x86_64@sha256:f81113e126974508e12937930bb5a5bcee46584068c63bad39b0c2f55b9ed302 AS build
ARG PYTHON_RELEASE=20261215
ARG PYTHON=3.12.16
ARG PYTHON_SHA256=482ab7e324d42b0701f9ae88a8a86e9591b84a9a89d69e91d760796474609aad
RUN curl -fsSL "https://github.com/astral-sh/python-build-standalone/releases/download/$PYTHON_RELEASE/cpython-$PYTHON+$PYTHON_RELEASE-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz" -o /tmp/python.tar.gz \
    && echo "$PYTHON_SHA256  /tmp/python.tar.gz" | sha256sum -c - \
    && mkdir /opt/gui && tar -xf /tmp/python.tar.gz -C /opt/gui \
    && /opt/gui/python/bin/python3 -m pip install -q pyinstaller==6.22.3
COPY releases/hoominer/hoosat-miner.py /src/
RUN cd /src && /opt/gui/python/bin/python3 -m PyInstaller --noconfirm --clean --log-level WARN \
        --onefile --windowed --name hoominer-gui hoosat-miner.py

FROM scratch
COPY --from=build /src/dist/hoominer-gui /hoominer-gui
