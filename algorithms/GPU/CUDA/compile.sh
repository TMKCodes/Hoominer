#!/bin/bash
# Writes the CUDA kernels to releases/hoominer/cubins.
#
# Each GPU architecture is compiled by the oldest installed toolkit that knows
# it, because a cubin needs a driver at least as new as its toolkit's major
# version: CUDA 11.8 has Kepler (sm_35) to sm_90 for drivers from 450, 12.9 has
# Maxwell (sm_50) to Blackwell, 13.5 adds sm_88, sm_107 and sm_110.
# Architectures that no installed toolkit supports are skipped.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
export OUT=../../../releases/hoominer/cubins
mkdir -p "$OUT"

# "<release> <path>" of every toolkit, oldest first
TOOLKITS=$(
    for nvcc in "$NVCC" "$(command -v nvcc || true)" /usr/local/cuda*/bin/nvcc /opt/cuda/bin/nvcc; do
        nvcc=$(command -v "$nvcc" 2>/dev/null) || continue
        nvcc=$(readlink -f "$nvcc")
        echo "$("$nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p') $nvcc"
    done | sort -uV
)
if [[ -z "$TOOLKITS" ]]; then
    echo "nvcc not found: install the CUDA toolkit (linux-deps.sh --cuda --install)" >&2
    exit 1
fi

# toolkit_for <arch>: prints "<release> <path>"
toolkit_for()
{
    local release nvcc
    while read -r release nvcc; do
        if grep -qw "sm_$1" <<<"$("$nvcc" --help)"; then
            echo "$release $nvcc"
            return
        fi
    done <<<"$TOOLKITS"
}

# build <release> <nvcc> <output> <nvcc options>...
# -fmad=false keeps the emitted mul/add as .rn instructions, so nothing can fuse
# them and change hashes.
build()
{
    "$2" "${@:4}" hoohash.cu -o "$OUT/$3" -I/usr/include \
        -fmad=false -prec-div=true -expt-relaxed-constexpr
    echo "$3 (CUDA $1)"
}
export -f build

# hoohash.ptx is the portable fallback: the miner JIT-compiles it on GPUs that
# have no matching cubin (newer architectures).
JOBS=""
for arch in ptx 35 37 50 52 60 61 70 75 80 86 88 89 90 100 101 103 107 110 120 121; do
    toolkit=$(toolkit_for "${arch/ptx/50}")
    if [[ -z "$toolkit" ]]; then
        echo "sm_$arch: skipped, no installed CUDA toolkit supports it" >&2
    elif [[ $arch == ptx ]]; then
        JOBS+="$toolkit hoohash.ptx -arch=compute_50 -ptx"$'\n'
    else
        JOBS+="$toolkit hoohash_sm_$arch.cubin -arch=compute_$arch -code=sm_$arch -cubin"$'\n'
    fi
done

# One compile per CPU core; xargs fails if any of them fails.
printf '%s' "$JOBS" | xargs -P "$(nproc)" -L 1 bash -c 'build "$@"' _

# -ccbin=/usr/bin/g++13
