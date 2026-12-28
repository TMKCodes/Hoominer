#!/bin/bash
# Finds what is missing to build and run Hoominer on Linux.
#
#   ./linux-deps.sh             check only; prints the apt command for what is missing
#   ./linux-deps.sh --install   also install the missing packages (apt, uses sudo)
#   ./linux-deps.sh --cuda      also require the CUDA compilers, for NVIDIA GPUs; with
#                               --install they are added from NVIDIA's apt repository
#   ./linux-deps.sh --cuda=11.8 the same with only that toolkit (default: 11.8,12.9)
#   ./linux-deps.sh --runtime   check only what a ready-made hoominer binary needs
#
# Made for Ubuntu 20.04 (also fine on newer Ubuntu and Debian). On other
# distributions it still reports what is missing, with Ubuntu package names.
# Exit code: 0 = everything required was found, 1 = something is missing.

cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

INSTALL=0
RUNTIME=0
CUDA=0
# Both, for the widest GPU and driver support: 11.8 builds Kepler (sm_35) to
# RTX 40 (sm_89) and works with drivers from 450, 12.9 adds Blackwell.
CUDA_VERSIONS=(11.8 12.9)
for arg in "$@"; do
  case "$arg" in
    --install) INSTALL=1 ;;
    --runtime) RUNTIME=1 ;;
    --cuda) CUDA=1 ;;
    --cuda=*) CUDA=1; IFS=, read -ra CUDA_VERSIONS <<<"${arg#--cuda=}" ;;
    -h|--help) sed -n '2,14{s/^# \{0,1\}//;p}' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown option: $arg (see --help)" >&2; exit 1 ;;
  esac
done

TMP=$(mktemp -d) || exit 1
trap 'rm -rf "$TMP"' EXIT

MISSING=()   # apt packages to install
PROBLEMS=0   # required things apt cannot fix

ok()   { printf '  [ OK ] %s\n' "$1"; }
warn() { printf '  [WARN] %s\n' "$1"; }
bad()  { printf '  [MISS] %s\n' "$1"; }

need_package()
{
  local p
  for p in "${MISSING[@]}"; do [[ "$p" == "$1" ]] && return; done
  MISSING+=("$1")
}

# need_tool <command> <package>
need_tool()
{
  if command -v "$1" >/dev/null 2>&1; then ok "$1"; else bad "$1 (package $2)"; need_package "$2"; fi
}

# need_lib <name> <header> <linker flag> <package>...
# Compiles and links a small program, so header and library are both really usable.
need_lib()
{
  local name=$1 header=$2 flag=$3 p
  shift 3
  printf '#include <stddef.h>\n#include <stdio.h>\n#include <%s>\nint main(void) { return 0; }\n' "$header" >"$TMP/t.c"
  if cc -DCL_TARGET_OPENCL_VERSION=200 -I/usr/local/include "$TMP/t.c" -o "$TMP/t" -L/usr/local/lib "$flag" >/dev/null 2>&1; then
    ok "$name"
  else
    bad "$name (package $*)"
    for p in "$@"; do need_package "$p"; done
  fi
}

check_build()
{
  echo "Build tools:"
  need_tool gcc build-essential
  need_tool cc build-essential
  need_tool g++ build-essential
  need_tool make build-essential
  need_tool git git
  need_tool xxd xxd

  # Dependencies the Makefile builds from the submodules unless they are in /usr/local/lib.
  if [[ ! -f /usr/local/lib/libblake3.a || ! -f /usr/local/lib/libjson-c.a ]]; then
    need_tool cmake cmake
  fi
  if [[ ! -f /usr/local/lib/libmicrohttpd.a ]]; then
    need_tool autoconf autoconf
    need_tool automake automake
    need_tool libtoolize libtool
    need_tool autopoint autopoint
    need_tool makeinfo texinfo
  fi

  echo "Libraries:"
  if command -v cc >/dev/null 2>&1; then
    need_lib OpenSSL openssl/ssl.h -lssl libssl-dev
    need_lib GMP gmp.h -lgmp libgmp-dev
    need_lib libpciaccess pciaccess.h -lpciaccess libpciaccess-dev
    need_lib OpenCL CL/cl.h -lOpenCL ocl-icd-opencl-dev opencl-headers
  else
    bad "not checked without a C compiler; adding all of them"
    local p
    for p in libssl-dev libgmp-dev libpciaccess-dev ocl-icd-opencl-dev opencl-headers; do need_package "$p"; done
  fi

  echo "Source code:"
  local f
  for f in algorithms/hoohash/hoohash.c algorithms/blake3/c/blake3.h \
           external/json-c/CMakeLists.txt external/libmicrohttpd/configure.ac; do
    if [[ -f "$f" ]]; then
      ok "${f%%/*}/$(cut -d/ -f2 <<<"$f")"
    else
      bad "$f: run 'git submodule update --init'"
      PROBLEMS=1
    fi
  done

  echo "CUDA:"
  local version nvcc
  if [[ $CUDA == 1 ]]; then
    for version in "${CUDA_VERSIONS[@]}"; do
      if [[ "$version" == 11.8 && "$(. /etc/os-release; echo "$ID$VERSION_ID")" == ubuntu2[4-9]* ]]; then
        warn "CUDA 11.8 is not available for this Ubuntu: no Kepler GPUs, and drivers from 525"
      elif [[ -x /usr/local/cuda-$version/bin/nvcc ]]; then
        ok "CUDA $version"
      else
        bad "CUDA $version (package cuda-nvcc-${version/./-} from NVIDIA's repository)"
        need_package "cuda-nvcc-${version/./-}"
      fi
    done
  else
    nvcc=$(command -v nvcc || ls /usr/local/cuda*/bin/nvcc /opt/cuda/bin/nvcc 2>/dev/null | head -1)
    if [[ -n "$nvcc" ]]; then
      ok "$nvcc: the build includes CUDA"
    else
      warn "nvcc not found: builds for OpenCL GPUs and the CPU only (--cuda to require it)"
    fi
  fi
}

check_runtime()
{
  echo "Running the miner:"
  local bin="" b line lib
  for b in build/hoominer releases/hoominer/hoominer ./hoominer; do
    [[ -f "$b" ]] && { bin=$b; break; }
  done
  if [[ -n "$bin" ]]; then
    local out unresolved=0
    out=$(ldd "$bin" 2>&1)
    while read -r line; do
      case "$line" in
        *"version \`"*"' not found"*)
          bad "$bin was built on a newer system (${line##*: }); build it on this one"
          PROBLEMS=1; unresolved=1 ;;
        *"=> not found"*)
          lib=${line%% *}; unresolved=1
          case "$lib" in
            libOpenCL.so.1)     bad "$lib (package ocl-icd-libopencl1)"; need_package ocl-icd-libopencl1 ;;
            libgmp.so.10)       bad "$lib (package libgmp10)"; need_package libgmp10 ;;
            libpciaccess.so.0)  bad "$lib (package libpciaccess0)"; need_package libpciaccess0 ;;
            libssl.so.1.1|libcrypto.so.1.1) bad "$lib (package libssl1.1)"; need_package libssl1.1 ;;
            *) bad "$lib: not in this distribution; build the miner on this system"; PROBLEMS=1 ;;
          esac ;;
      esac
    done <<<"$out"
    [[ $unresolved == 0 ]] && ok "libraries of $bin"
  elif [[ $RUNTIME == 1 ]]; then
    bad "no hoominer binary in build/, releases/hoominer/ or this folder"
    PROBLEMS=1
  else
    warn "no hoominer binary yet; run this again after 'make' to check it"
  fi

  # The GPU driver depends on the card, so it is reported, never installed.
  if compgen -G "/etc/OpenCL/vendors/*.icd" >/dev/null; then
    ok "OpenCL driver: $(cd /etc/OpenCL/vendors && echo *.icd)"
  else
    warn "no OpenCL driver: GPUs cannot be used, CPU mining works."
    warn "  AMD: ROCm or amdgpu-install with OpenCL. NVIDIA: the proprietary driver. Intel: intel-opencl-icd."
  fi
  if [[ -e /dev/kfd && ! -w /dev/kfd ]]; then
    warn "no access to /dev/kfd: run 'sudo usermod -aG render,video \$USER' and log in again"
  fi
}

# NVIDIA's apt repository for this Ubuntu release, with its signing key.
add_cuda_repository()
{
  local id release url key=/usr/share/keyrings/nvidia-cuda.asc
  id=$(. /etc/os-release; echo "$ID")
  release=$(. /etc/os-release; echo "${VERSION_ID//./}")
  if [[ "$id" != ubuntu || "$(uname -m)" != x86_64 ]]; then
    echo "Install the CUDA toolkit yourself: https://developer.nvidia.com/cuda-downloads" >&2
    return 1
  fi
  url="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu$release/x86_64"
  ${SUDO}apt-get update && ${SUDO}apt-get install -y ca-certificates curl || return 1
  curl -fsSL "$url/3bf863cc.pub" -o "$TMP/key.asc" || return 1
  ${SUDO}install -m 644 "$TMP/key.asc" "$key" || return 1
  echo "deb [signed-by=$key] $url/ /" | ${SUDO}tee /etc/apt/sources.list.d/nvidia-cuda.list >/dev/null
}

run_checks()
{
  MISSING=()
  PROBLEMS=0
  [[ $RUNTIME == 1 ]] || check_build
  check_runtime
  echo
}

[[ -r /etc/os-release ]] && echo "System: $(. /etc/os-release; echo "$PRETTY_NAME")"
run_checks

if [[ ${#MISSING[@]} -gt 0 ]]; then
  SUDO=""
  [[ $EUID -ne 0 ]] && SUDO="sudo "
  echo "Missing packages: ${MISSING[*]}"
  if [[ $INSTALL == 0 ]]; then
    if [[ "${MISSING[*]}" == *cuda-nvcc* ]]; then
      echo "Install them with: $0 --cuda --install"
    else
      echo "Install them with:"
      echo "  ${SUDO}apt-get update && ${SUDO}apt-get install -y ${MISSING[*]}"
      echo "or run: $0 $([[ $RUNTIME == 1 ]] && echo '--runtime ')--install"
    fi
    exit 1
  fi
  if ! command -v apt-get >/dev/null 2>&1; then
    echo "--install needs apt-get (Ubuntu or Debian)." >&2
    exit 1
  fi
  if [[ "${MISSING[*]}" == *cuda-nvcc* ]]; then
    add_cuda_repository || exit 1
  fi
  ${SUDO}apt-get update && ${SUDO}apt-get install -y "${MISSING[@]}" || exit 1
  echo
  echo "Checking again:"
  run_checks
fi

if [[ ${#MISSING[@]} -gt 0 || $PROBLEMS != 0 ]]; then
  echo "Something required is still missing, see [MISS] above."
  exit 1
fi
if [[ $RUNTIME == 1 ]]; then echo "Ready to run."; else echo "Everything needed was found. Build with: make"; fi
