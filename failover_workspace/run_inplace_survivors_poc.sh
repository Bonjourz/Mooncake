#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
set -euo pipefail

if [[ ${SLURM_NNODES:-0} != 2 || ${SLURM_NTASKS:-0} != 2 || ${SLURM_LOCALID:-0} != 0 ]]; then
    echo "Launch one task per node on two nodes with ~/command.sh run_inplace_survivors_poc.sh" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="${MOONCAKE_REPO:-$(dirname -- "$script_dir")}"
build_dir="${BUILD_DIR:-${MOONCAKE_EP_BUILD_DIR:-$repo/build}}"
deps_dir="${DEPS_PREFIX:-$repo/../packages/prenyx-ep/deps/usr}"
nccl_home="${NCCL_HOME:-$repo/../nccl/build}"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
python="${MOONCAKE_EP_PYTHON:-python3}"

ep_dir="$build_dir/mooncake-ep/src"
extensions=("$ep_dir"/_ep.cpython-*.so)
if [[ ${#extensions[@]} != 1 || ! -r "${extensions[0]}" || ! -r "$ep_dir/libmooncake_ep_device.so" ]]; then
    echo "Expected one Mooncake EP extension and libmooncake_ep_device.so in $ep_dir" >&2
    exit 1
fi

stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
cp -r "$repo/python/mooncake" "$stage/"
cp "${extensions[0]}" "$ep_dir/libmooncake_ep_device.so" "$stage/mooncake/"

export PYTHONPATH="$stage${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/opt/slurm/bin:$cuda_home/bin:$PATH"
export LD_LIBRARY_PATH="$deps_dir/lib:$deps_dir/lib/x86_64-linux-gnu:$cuda_home/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$deps_dir/include:$deps_dir/include/jsoncpp:$cuda_home/include${CPATH:+:$CPATH}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export GLOG_minloglevel="${GLOG_minloglevel:-1}"
# Scalable GIN in the reshape branch requires the built-in GDAKI backend.
export NCCL_GIN_TYPE=3
export NCCL_GIN_PLUGIN=none
export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
export MOONCAKE_EP_NCCL_GIN_CONTEXTS="${MOONCAKE_EP_NCCL_GIN_CONTEXTS:-17}"

# PyTorch's RPATH can load its bundled NCCL before LD_LIBRARY_PATH is searched.
LD_PRELOAD="$nccl_home/lib/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}" \
    "$python" -u "$script_dir/validate_inplace_survivors_poc.py" \
    --timeout-s "${TIMEOUT_S-900}" "$@"
