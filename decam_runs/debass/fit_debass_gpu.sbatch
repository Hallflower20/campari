#!/bin/bash
#SBATCH --job-name=smp-fit-debass-gpu
#SBATCH --account=desi_g
#SBATCH --constraint=gpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/debass/logs/slurm-%x-%j.out
# Fit the DEBASS bundles on a Perlmutter 4x A100 GPU node with per-GPU CUDA MPS.
# Without further settings only stars, blanks and fakes: DEBASS supernovae are fitted with DEBASS_FIT_SN=1 (or
# DEBASS_FIT_ALL=1) once gates_freeze3 has passed. Submit again to resume.
# Tunables: sbatch --export=ALL,DEBASS_FIT_SN=1,DEBASS_SNAPSHOT=..,FIT_WORKERS=..,FIT_GPU_MAX_CONCURRENT=..,USE_CUDA_MPS=0|1
module load cudatoolkit/12.4
[ -n "${CUDA_HOME:-}" ] && export CUDA_PATH="$CUDA_HOME"

DEBASS_SNAPSHOT=${DEBASS_SNAPSHOT:-${CAMPARI_SNAPSHOT_NAME:-campari-81af7232}}
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/debass/run_env.sh" || exit 2

# Switch Python and snapshot resolution to the GPU environment via cached /dvs_ro mount.
E=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam-gpu
[ -x "/dvs_ro${E#/global}/bin/python" ] && E=/dvs_ro${E#/global}
export PATH=$E/bin:$PATH
CAMPARI_SNAPSHOT=$E/pkg_snapshots/${CAMPARI_SNAPSHOT_NAME:?set CAMPARI_SNAPSHOT_NAME}
PACKAGE_SNAPSHOT=$E/pkg_snapshots/decam_cosmology-3b92d2d91a69
export PYTHONPATH=$CAMPARI_SNAPSHOT:$PACKAGE_SNAPSHOT
PYTHON=("$E/bin/python" -s -P)

if [ "${DEBASS_FIT_SN:-${DEBASS_FIT_ALL:-0}}" != 1 ]; then FIT_NAME_REGEX=${FIT_NAME_REGEX:-'^(FAKE_|BLANK_|STAR_)'}; fi
FIT_NGPUS=${FIT_NGPUS:-4}
FIT_PROCS=${FIT_PROCS:-$FIT_NGPUS}
# Auto-scale per-GPU MPS worker concurrency for 45x45 DEBASS cutouts (median 16 epochs/band, 99th pct 118 epochs/band):
_gpu_mem_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ')
if [ "${_gpu_mem_mib:-40000}" -ge 70000 ]; then
    FIT_WORKERS=${FIT_WORKERS:-12}
    FIT_GPU_MAX_CONCURRENT=${FIT_GPU_MAX_CONCURRENT:-10}
else
    FIT_WORKERS=${FIT_WORKERS:-10}
    FIT_GPU_MAX_CONCURRENT=${FIT_GPU_MAX_CONCURRENT:-8}
fi
FIT_BACKEND=${FIT_BACKEND:-cupy}
USE_CUDA_MPS=${USE_CUDA_MPS:-1}

FIT_CONFIG=${FIT_CONFIG:-$DEBASS/freeze3.yaml}
FIT_EXTRA_ARGS=${FIT_EXTRA_ARGS:-"--reject --fit-position joint --error-model --min-epochs 5 --min-anchor-epochs 2"}
slice=${SLICE:-}
if [ -n "$slice" ]; then
    FIT_TASK=${slice%/*}
    FIT_TASKS=${slice#*/}
else
    FIT_TASK=${NODE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
    FIT_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
fi
source "$PILOT_SCRIPTS/fit_run_gpu.sh"
