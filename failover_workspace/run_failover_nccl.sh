#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --cpus-per-task=32
set -euo pipefail

if [[ ${SLURM_NNODES:-0} != 2 ]]; then
    echo "Run this from its checkout with ~/command.sh run_failover_nccl.sh" >&2
    exit 2
fi
RANKS_PER_NODE="${RANKS_PER_NODE-8}"
FAILED_RANKS="${FAILED_RANKS-4,5,6,7,12,13,14,15}"
TIMEOUT_S="${TIMEOUT_S-900}"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="${MOONCAKE_REPO:-$(dirname -- "$script_dir")}"
build_dir="${BUILD_DIR:-${MOONCAKE_EP_BUILD_DIR:-$repo/build}}"
nccl_lib_dir="${NCCL_LIB_DIR:-$repo/../nccl/build/lib}"
deps_dir="${DEPS_PREFIX:-$repo/../tools/mooncake-deps}"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
python="${MOONCAKE_EP_PYTHON:-python3}"

ep_dir="$build_dir/mooncake-ep/src"
extensions=("$ep_dir"/_ep.cpython-*.so)
if [[ ${#extensions[@]} != 1 || ! -r "${extensions[0]}" || ! -r "$ep_dir/libmooncake_ep_device.so" ]]; then
    echo "Expected one Mooncake EP extension and libmooncake_ep_device.so in $ep_dir" >&2
    exit 1
fi
if [[ ! -r "$nccl_lib_dir/libnccl.so.2" ]]; then
    echo "NCCL library not found in $nccl_lib_dir; set NCCL_LIB_DIR" >&2
    exit 1
fi

stage="$(mktemp -d)"
trap 'rm -rf -- "$stage"' EXIT
cp -r "$repo/python/mooncake" "$stage/"
cp "${extensions[0]}" "$ep_dir/libmooncake_ep_device.so" "$stage/mooncake/"

export GLOG_minloglevel="${GLOG_minloglevel:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTHONPATH="$stage${PYTHONPATH:+:$PYTHONPATH}"
export PATH="/opt/slurm/bin:$cuda_home/bin:$PATH"
export LD_LIBRARY_PATH="$nccl_lib_dir:$deps_dir/lib:$cuda_home/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$deps_dir/include:$deps_dir/include/jsoncpp:$cuda_home/include${CPATH:+:$CPATH}"

if [[ ${NCCL_NET_PLUGIN:-} == none ]]; then
    # Prenyx uses NCCL's built-in GDAKI backend.
    export NCCL_GIN_TYPE="${NCCL_GIN_TYPE:-3}"
    export NCCL_GIN_PLUGIN="${NCCL_GIN_PLUGIN:-none}"
else
    export NCCL_GIN_TYPE="${NCCL_GIN_TYPE:-2}"
    plugin_dir="${GIN_PLUGIN_DIR:-/shared/toolkits/aws-ofi-nccl-master/lib}"
    if [[ -d "$plugin_dir" ]]; then
        export LD_LIBRARY_PATH="$plugin_dir:/opt/amazon/efa/lib:$LD_LIBRARY_PATH"
        export PYTHONUSERBASE="${PYTHONUSERBASE:-/home/ubuntu/.local}"
    fi
fi
# This test briefly holds the old and replacement GIN contexts at once.
export MOONCAKE_EP_NCCL_GIN_CONTEXTS="${MOONCAKE_EP_NCCL_GIN_CONTEXTS:-17}"

# Load the selected NCCL before PyTorch can load its bundled NCCL.
LD_PRELOAD="$nccl_lib_dir/libnccl.so.2${LD_PRELOAD:+:$LD_PRELOAD}" \
    "$python" -u "$script_dir/validate_nccl_failover.py" \
    --ranks-per-node "$RANKS_PER_NODE" --failed-ranks "$FAILED_RANKS" \
    --timeout-s "$TIMEOUT_S" "$@"
