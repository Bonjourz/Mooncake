#!/usr/bin/env bash
# Run on a compute node after building Mooncake EP.
set -euo pipefail

# The Python test supplies the default failed ranks and derives the survivors.
rank_args=()
if [[ -n ${FAILED_RANKS+x} ]]; then
    rank_args+=(--failed-ranks "$FAILED_RANKS")
fi
if [[ -n ${SURVIVOR_RANKS+x} ]]; then
    rank_args+=(--survivor-ranks "$SURVIVOR_RANKS")
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="${MOONCAKE_REPO:-$(dirname -- "$script_dir")}"
build_dir="${BUILD_DIR:-${MOONCAKE_EP_BUILD_DIR:-$repo/build}}"
nccl_lib_dir="${NCCL_LIB_DIR:-$repo/../nccl/build/lib}"
deps_dir="${DEPS_PREFIX:-$repo/../tools/mooncake-deps}"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
python="${MOONCAKE_EP_PYTHON:-python3}"

stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
cp -r "$repo/python/mooncake" "$stage/"
cp "$build_dir/mooncake-ep/src/"_ep.cpython-*.so \
   "$build_dir/mooncake-ep/src/libmooncake_ep_device.so" "$stage/mooncake/"

export PYTHONPATH="$stage${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUSERBASE="${PYTHONUSERBASE:-/home/ubuntu/.local}"
export PATH="$cuda_home/bin:$PATH"
export LD_LIBRARY_PATH="$nccl_lib_dir:$deps_dir/lib:$cuda_home/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -r "$nccl_lib_dir/libnccl.so.2" ]]; then
    export LD_PRELOAD="$nccl_lib_dir/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
fi

cd "$script_dir"
"$python" -u validate_ibgda_failover.py "${rank_args[@]}" "$@"
