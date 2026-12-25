#!/bin/bash
#SBATCH --job-name=smp-fit-pilot
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=06:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/logs/slurm-%x-%A_%a.out
#SBATCH --array=0-3
# Fit the pilot bundles on independent nodes. Submit all tasks again to resume.
# Measured on the login node with one worker (rejection, joint position fit, error model; all four bands): a C3 fake
# or blank (about 3,300 epochs) takes 400 to 430 s and peaks at 5.8 GiB, a C3 star 46 s and 1.8 GiB, an S1 target
# (about 770 epochs) 112 s and 2.0 GiB. On a full node fits ran 2 to 2.6 times slower. Workers: 8 x 8 = 64 per
# node, 64 x 5.8 GiB = 371 GiB of about 450 GiB free, since a whole stretch of the list is C3 targets.
# All 10,566 targets: about 2,000 core-hours (a projection, +/- 25 per cent), most of it C3.
# Without PILOT_FIT_SN=1 only stars, blanks and fakes are fitted; fit SNe only after gates pass.
# Tunables: sbatch --export=ALL,PILOT_FIT_SN=1,FIT_PROCS=..,FIT_WORKERS=..,FIT_SKIP_FAKES=1,FIT_NAME_REGEX=.. and --time.
CAMPARI_SNAPSHOT_NAME=${CAMPARI_SNAPSHOT_NAME:-campari-2a7110e0}
AREA=pilot
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/pilot_s1_c3/post_env.sh"
if [ "${PILOT_FIT_SN:-0}" != 1 ]; then FIT_NAME_REGEX=${FIT_NAME_REGEX:-'^(FAKE_|BLANK_|STAR_)'}; fi
# Under run_interactive_nodes.sh, NODE_INDEX and SLICE=i/n give this node's share; under sbatch the array does.
FIT_TASK=${NODE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
FIT_TASKS=${SLICE:+${SLICE#*/}}; FIT_TASKS=${FIT_TASKS:-${SLURM_ARRAY_TASK_COUNT:-4}}
FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-8}
# Freeze-3 settings: freeze3.yaml, rejection, joint position fit, error model, and starting positions from
# v2/positions_sn_freeze3.csv (both pre-gate and SN passes must share the same positions table digest; no fallback).
FIT_CONFIG=${FIT_CONFIG:-$PILOT/freeze3.yaml}
POSITIONS_TABLE=${POSITIONS_TABLE:-$PILOT/v2/positions_sn_freeze3.csv}
[ -s "$POSITIONS_TABLE" ] || { echo "no $POSITIONS_TABLE: build it first with build_positions.py" >&2; exit 2; }
FIT_EXTRA_ARGS=${FIT_EXTRA_ARGS:-"--reject --fit-position joint --error-model --positions $POSITIONS_TABLE"}
FITS=$BASE/${FITS_NAME:-fits_freeze3}
source "$PILOT/fit_run.sh"
