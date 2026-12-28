#!/bin/bash
# Builds the Linux release binaries in Docker, both at the same time:
#   cuda11.8   Ubuntu 20.04 (glibc 2.31), older NVIDIA cards and drivers
#   cuda12.9   glibc 2.17, newer NVIDIA cards
#
#   ./docker-build.sh             build both
#   ./docker-build.sh cuda12.9    build one
#
# Output: releases/hoominer-<version>-linux-<name>.tar.gz, ready to unpack and run
# without Docker. It also holds the desktop launcher as an executable.
# Unpacked binaries are in build-docker/.
# Windows binaries are built on Windows with windows-clean-build.bat.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"

NAMES=("$@")
[[ ${#NAMES[@]} -gt 0 ]] || NAMES=(cuda11.8 cuda12.9)
for name in "${NAMES[@]}"; do
  if [[ ! -f "docker/linux-$name.Dockerfile" ]]; then
    echo "Unknown build '$name'; use cuda11.8 or cuda12.9" >&2
    exit 1
  fi
done
if [[ ! -f algorithms/hoohash/hoohash.c || ! -f algorithms/blake3/c/blake3.h ||
      ! -f external/json-c/CMakeLists.txt || ! -f external/libpciaccess/meson.build ||
      ! -f external/libmicrohttpd/configure.ac ]]; then
  git submodule update --init
fi
VERSION=$(sed -n 's/^CUSTOM_VERSION="\(.*\)".*/\1/p' releases/hoominer/h-manifest.conf)
mkdir -p build-docker

build()
{
  local name=$1 out="build-docker/$1" log="build-docker/$1.log"
  rm -rf "$out"
  if ! DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --progress=plain \
      -f "docker/linux-$name.Dockerfile" --output "type=local,dest=$out" . >"$log" 2>&1; then
    tail -30 "$log" >&2
    echo "$name: FAILED, full log in $log" >&2
    return 1
  fi
}

# The miner, its CUDA kernels, the launcher and the HiveOS/mmpOS scripts, under
# hoominer/ as HiveOS expects.
package()
{
  local name=$1 dir archive="releases/hoominer-$VERSION-linux-$1.tar.gz"
  dir=$(mktemp -d)
  mkdir "$dir/hoominer"
  cp releases/hoominer/{*.sh,*.conf} "$dir/hoominer/"
  cp -r "build-docker/$name/hoominer" "build-docker/$name/cubins" build-docker/gui/hoominer-gui "$dir/hoominer/"
  chmod -R u=rwX,go=rX "$dir/hoominer"
  tar -czf "$archive" --owner=0 --group=0 -C "$dir" hoominer
  rm -rf "$dir"
  (cd releases && sha256sum "${archive#releases/}" >"${archive#releases/}.sha256sum")
  echo "$archive"
}

echo "Building ${NAMES[*]} and the launcher (logs in build-docker/)..."
pids=()
for name in "${NAMES[@]}" gui; do
  build "$name" &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ $failed == 0 ]] || exit 1
for name in "${NAMES[@]}"; do package "$name"; done
