#!/bin/bash
#SBATCH --job-name=smp-fit-des5yr-gpu
#SBATCH --account=desi_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/des5yr/logs/slurm-%x-%j.out
# Fit the bundles of one DES-SN 5-year field (DES5YR_FIELD) on a Perlmutter 4x A100 GPU node with per-GPU CUDA MPS.
# Without further settings only stars, blanks and fakes: supernova candidates are fitted with DES5YR_FIT_SN=1, once
# the gates have passed. Submit again to resume.
# Tunables: sbatch --export=ALL,DES5YR_FIELD=X3,DES5YR_FIT_SN=1,DES5YR_SNAPSHOT=..,CAMPARI_SNAPSHOT_NAME=..,FIT_WORKERS=..,FIT_GPU_MAX_CONCURRENT=..,USE_CUDA_MPS=0|1
module load cudatoolkit/12.4
[ -n "${CUDA_HOME:-}" ] && export CUDA_PATH="$CUDA_HOME"

DES5YR_SNAPSHOT=${DES5YR_SNAPSHOT:-${CAMPARI_SNAPSHOT_NAME:-campari-81af7232}}
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari-gpu; fi
fi
source "$REPO/decam_runs/des5yr/run_env.sh" || exit 2

# Switch Python and snapshot resolution to the GPU environment (reads pkg_snapshots via symlink).
E=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam-gpu
[ -x "/dvs_ro${E#/global}/bin/python" ] && E=/dvs_ro${E#/global}
export PATH=$E/bin:$PATH
CAMPARI_SNAPSHOT=$E/pkg_snapshots/${CAMPARI_SNAPSHOT_NAME:?set CAMPARI_SNAPSHOT_NAME}
PACKAGE_SNAPSHOT=$E/pkg_snapshots/decam_cosmology-3b92d2d91a69
export PYTHONPATH=$CAMPARI_SNAPSHOT:$PACKAGE_SNAPSHOT
PYTHON=("$E/bin/python" -s -P)

if [ "${DES5YR_FIT_SN:-0}" != 1 ]; then FIT_NAME_REGEX=${FIT_NAME_REGEX:-'^(FAKE_|BLANK_|STAR_)'}; fi
FIT_NGPUS=${FIT_NGPUS:-4}
FIT_PROCS=${FIT_PROCS:-$FIT_NGPUS}
# Auto-scale per-GPU MPS worker concurrency by field depth and A100 VRAM capacity (40 GB vs 80 GB):
# - Shallow fields (~600 epochs across griz, ~0.8 GB VRAM/target): 12 workers/GPU (10 concurrent) fits <20 GB on 40 GB A100s.
# - Deep field X3 (~3,400 epochs across griz, ~4.5 GB VRAM/target): 10 workers/GPU (8 concurrent) on 80 GB A100s,
#   or 6 workers/GPU (3 concurrent) on 40 GB A100s.
_gpu_mem_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')
if [ "$DEPTH" = deep ]; then
    if [ "${_gpu_mem_mib:-40000}" -ge 70000 ]; then
        FIT_WORKERS=${FIT_WORKERS:-10}
        FIT_GPU_MAX_CONCURRENT=${FIT_GPU_MAX_CONCURRENT:-8}
    else
        FIT_WORKERS=${FIT_WORKERS:-6}
        FIT_GPU_MAX_CONCURRENT=${FIT_GPU_MAX_CONCURRENT:-3}
    fi
else
    FIT_WORKERS=${FIT_WORKERS:-12}
    FIT_GPU_MAX_CONCURRENT=${FIT_GPU_MAX_CONCURRENT:-10}
fi
FIT_BACKEND=${FIT_BACKEND:-cupy}
USE_CUDA_MPS=${USE_CUDA_MPS:-1}

# Freeze-3 settings: freeze3.yaml, rejection, joint position fit, error model, and starting positions from
# <field>/positions_sn_freeze3.csv (config_digest is invariant to --backend).
FIT_CONFIG=${FIT_CONFIG:-$PILOT_SCRIPTS/freeze3.yaml}
POSITIONS_TABLE=${POSITIONS_TABLE:-$LISTS/positions_sn_freeze3.csv}
[ -s "$POSITIONS_TABLE" ] || { echo "no $POSITIONS_TABLE: build it first with build_positions.py" >&2; exit 2; }
FIT_EXTRA_ARGS=${FIT_EXTRA_ARGS:-"--reject --fit-position joint --error-model --positions $POSITIONS_TABLE"}
FIT_TASK=${NODE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
FIT_TASKS=${SLICE:+${SLICE#*/}}; FIT_TASKS=${FIT_TASKS:-${SLURM_ARRAY_TASK_COUNT:-1}}
source "$PILOT_SCRIPTS/fit_run_gpu.sh"
